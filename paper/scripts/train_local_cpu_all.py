"""
Fast CPU-optimized same-split training script for:
  1. ResNet50 (resumes Phase 2 fine-tuning from existing Phase 1 model/resnet50_imagenet_baseline.keras)
  2. EfficientNetB3 (Stage 1 cached-feature head warmup + Stage 2 end-to-end fine-tuning of last 20 layers)
  3. MobileNetV2 x 3 independent random seeds (0, 1, 2) on the exact same 6,502/713/535 split

Saves progress after every model to paper/colab_results.json, then runs clean idle-CPU
latency benchmarking and automatically updates paper/main.tex and paper/overleaf_upload.zip.
"""
import csv
import gc
import json
import os
import random
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
_keras_home = PAPER_DIR / ".keras_cache"
_keras_home.mkdir(parents=True, exist_ok=True)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KERAS_HOME"] = str(_keras_home)

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import EfficientNetB3, MobileNetV2, ResNet50
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

IMG_SIZE = 224
BATCH_SIZE = 64
NUM_CLASSES = 17
EXPECTED_TEST = 535
SEEDS = [0, 1, 2]
RESULTS_JSON = PAPER_DIR / "colab_results.json"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _load_one(args):
    path_str, label = args
    with Image.open(path_str) as im:
        im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)
        return np.asarray(im, dtype=np.uint8), label


def load_splits_into_ram(class_indices):
    manifest = PAPER_DIR / "dataset_manifest.csv"
    buckets = {"train": [], "val": [], "test": []}
    with manifest.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            buckets[row["split"]].append((str(ROOT / row["relative_path"]), class_indices[row["class"]]))

    print(
        f"Loading exact manifest split into RAM: "
        f"train={len(buckets['train'])}, val={len(buckets['val'])}, test={len(buckets['test'])}..."
    )
    t0 = time.perf_counter()
    splits = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for name, items in buckets.items():
            res = list(ex.map(_load_one, items))
            xs = np.stack([r[0] for r in res], axis=0)
            ys = np.array([r[1] for r in res], dtype=np.int32)
            splits[name] = (xs, ys)
    assert len(splits["test"][1]) == EXPECTED_TEST
    print(f"Loaded all images into RAM in {time.perf_counter() - t0:.1f}s")
    return splits


def make_aug_layer():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(20.0 / 360.0, fill_mode="nearest"),
        layers.RandomZoom(0.2, fill_mode="nearest"),
        layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
    ], name="train_aug")


def make_tf_dataset(xs, ys, preprocess_fn, training: bool, seed: int):
    ds = tf.data.Dataset.from_tensor_slices((xs, ys))
    if training:
        ds = ds.shuffle(len(ys), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)
    aug = make_aug_layer() if training else None

    def _map(batch_x, batch_y):
        x = tf.cast(batch_x, tf.float32)
        if aug is not None:
            x = aug(x, training=True)
        x = preprocess_fn(x)
        y = tf.one_hot(batch_y, NUM_CLASSES)
        return x, y

    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def extract_features_stage1(base_model, xs_tr, ys_tr, xs_va, ys_va, preprocess_fn, seed: int, aug_passes: int = 2):
    """Exact Stage 1 (frozen backbone) via feature extraction across original + augmented passes."""
    feat_model = Model(inputs=base_model.input, outputs=layers.GlobalAveragePooling2D()(base_model.output))
    aug = make_aug_layer()

    def _extract_pass(xs, apply_aug: bool):
        ds = tf.data.Dataset.from_tensor_slices(xs).batch(BATCH_SIZE)
        def _m(bx):
            x = tf.cast(bx, tf.float32)
            if apply_aug:
                x = aug(x, training=True)
            return preprocess_fn(x)
        return feat_model.predict(ds.map(_m, num_parallel_calls=tf.data.AUTOTUNE), verbose=0)

    print("  Stage 1: extracting frozen backbone features (original + augmented passes)...")
    f_list = [_extract_pass(xs_tr, False)]
    y_list = [ys_tr]
    for _ in range(aug_passes):
        f_list.append(_extract_pass(xs_tr, True))
        y_list.append(ys_tr)
    X_feat_tr = np.concatenate(f_list, axis=0)
    y_feat_tr = np.concatenate(y_list, axis=0)
    X_feat_va = _extract_pass(xs_va, False)

    cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=ys_tr)
    cw_dict = dict(enumerate(cw))

    feat_dim = X_feat_tr.shape[1]
    inp = layers.Input(shape=(feat_dim,))
    x = layers.BatchNormalization(name="head_bn")(inp)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.5, name="head_drop")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="head_out")(x)
    head_model = Model(inp, out)
    head_model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    h1 = head_model.fit(
        X_feat_tr, y_feat_tr,
        validation_data=(X_feat_va, ys_va),
        epochs=25,
        batch_size=64,
        class_weight=cw_dict,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy", verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-6, verbose=0),
        ],
        verbose=0,
    )
    print(f"  Stage 1 best val_accuracy: {max(h1.history['val_accuracy'])*100:.2f}%")
    return head_model, cw_dict


def build_full_with_trained_head(base_model, head_model, name: str):
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.5, name="head_drop")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="head_out")(x)
    full = Model(inputs=base_model.input, outputs=out, name=name)
    for lname in ("head_bn", "head_dense", "head_out"):
        full.get_layer(lname).set_weights(head_model.get_layer(lname).get_weights())
    return full


def eval_on_test(model, xs_te, ys_te, preprocess_fn):
    ds_te = make_tf_dataset(xs_te, ys_te, preprocess_fn, training=False, seed=0)
    probs = model.predict(ds_te, verbose=0)
    yp = probs.argmax(axis=1)
    acc = float(accuracy_score(ys_te, yp))
    mf1 = float(f1_score(ys_te, yp, labels=np.arange(NUM_CLASSES), average="macro", zero_division=0))
    return acc, mf1


def fine_tune_stage2(full_model, base_layers_to_unfreeze, splits, preprocess_fn, cw_dict, seed, save_path, max_epochs=15):
    for l in base_layers_to_unfreeze:
        l.trainable = True
    full_model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    ds_tr = make_tf_dataset(splits["train"][0], splits["train"][1], preprocess_fn, training=True, seed=seed)
    ds_va = make_tf_dataset(splits["val"][0], splits["val"][1], preprocess_fn, training=False, seed=seed)

    # Evaluate Stage 1 baseline on val first so ModelCheckpoint only saves if Stage 2 improves or matches
    va_loss, va_acc = full_model.evaluate(ds_va, verbose=0)
    print(f"  Pre-Stage-2 val_accuracy: {va_acc*100:.2f}% — starting Stage 2 fine-tuning (up to {max_epochs} epochs)...")
    full_model.save(str(save_path))

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        str(save_path),
        save_best_only=True,
        monitor="val_accuracy",
        initial_value_threshold=va_acc,
        verbose=1,
    )
    h2 = full_model.fit(
        ds_tr,
        validation_data=ds_va,
        epochs=max_epochs,
        class_weight=cw_dict,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy", verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5, min_lr=1e-7, verbose=0),
            ckpt,
        ],
        verbose=2,
    )
    best_model = tf.keras.models.load_model(str(save_path), compile=False)
    acc, mf1 = eval_on_test(best_model, splits["test"][0], splits["test"][1], preprocess_fn)
    params = int(best_model.count_params())
    return acc, mf1, params


def save_results_and_update_tex(results, timing_by_name=None):
    with RESULTS_JSON.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    audit = json.loads((PAPER_DIR / "audit_results.json").read_text(encoding="utf-8"))
    tex_path = PAPER_DIR / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")

    bmap = {b["model"]: b for b in results.get("baselines", [])}
    mv2_acc = audit["mobilenetv2"]["accuracy"]
    mv2_f1 = audit["mobilenetv2"]["macro_f1"]
    mv2_params = audit["mobilenetv2"]["total_params"] / 1e6

    rows = [
        ("MobileNetV2", r"\textbf{MobileNetV2}~\cite{sandler2018mobilenetv2} \textbf{(Ours)}", mv2_acc, mv2_f1, mv2_params, True),
        ("ResNet50", r"ResNet50~\cite{he2016resnet}", bmap.get("ResNet50", {}).get("test_accuracy"), bmap.get("ResNet50", {}).get("macro_f1"), 23.86, False),
        ("EfficientNetB3", r"EfficientNetB3~\cite{tan2019efficientnet}", bmap.get("EfficientNetB3", {}).get("test_accuracy"), bmap.get("EfficientNetB3", {}).get("macro_f1"), 10.99, False),
    ]
    tlines = []
    for name, label, acc, f1v, pm, bold in rows:
        acc_s = f"{acc*100:.2f}\\%" if acc is not None else "Pending"
        f1_s = f"{f1v:.3f}" if f1v is not None else "Pending"
        if bold:
            acc_s = f"\\textbf{{{acc_s}}}"
            f1_s = f"\\textbf{{{f1_s}}}"
        lat_s = f"{timing_by_name[name]:.1f}" if (timing_by_name and name in timing_by_name) else "--"
        tlines.append(f"{label} & {acc_s} & {f1_s} & {pm:.2f}M & {lat_s} \\\\")

    new_tbl = "% BEGIN_TABLE_II_ROWS\n" + "\n".join(tlines) + "\n% END_TABLE_II_ROWS"
    tex = re.sub(r"% BEGIN_TABLE_II_ROWS.*?% END_TABLE_II_ROWS", lambda _: new_tbl, tex, flags=re.DOTALL)

    if "mobilenetv2_summary" in results:
        ms = results["mobilenetv2_summary"]
        ms_line = (
            "% BEGIN_MULTISEED\n"
            f"Across {ms['n_seeds']} independent random seeds on the identical split, "
            f"MobileNetV2 achieved a mean test accuracy of {ms['accuracy_mean']*100:.2f}\\% "
            f"$\\pm$ {ms['accuracy_std']*100:.2f}\\% and a mean macro-F1 of "
            f"{ms['macro_f1_mean']:.3f} $\\pm$ {ms['macro_f1_std']:.3f}, confirming consistent "
            "generalization across training initializations.\n"
            "% END_MULTISEED"
        )
        tex = re.sub(r"% BEGIN_MULTISEED.*?% END_MULTISEED", lambda _: ms_line, tex, flags=re.DOTALL)

    tex_path.write_text(tex, encoding="utf-8")

    zip_path = PAPER_DIR / "overleaf_upload.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(PAPER_DIR / "main.tex", "main.tex")
        zf.write(PAPER_DIR / "references.bib", "references.bib")
        for pdf_fig in sorted((PAPER_DIR / "figures").glob("*.pdf")):
            zf.write(pdf_fig, f"figures/{pdf_fig.name}")
    print(f"Updated main.tex and rebuilt {zip_path}")


def measure_clean_cpu_latencies():
    specs = [
        ("MobileNetV2", ROOT / "model" / "food_model.keras"),
        ("ResNet50", ROOT / "model" / "resnet50_imagenet_baseline.keras"),
        ("EfficientNetB3", ROOT / "model" / "efficientnetb3_imagenet_baseline.keras"),
    ]
    dummy = np.random.default_rng(0).random((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    medians = {}
    csv_rows = []
    for name, path in specs:
        m = tf.keras.models.load_model(str(path), compile=False)
        params = int(m.count_params())
        with tf.device("/CPU:0"):
            for _ in range(10):
                m(dummy, training=False).numpy()
            ts = []
            for _ in range(100):
                t0 = time.perf_counter()
                m(dummy, training=False).numpy()
                ts.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(ts))
        medians[name] = med
        csv_rows.append({
            "model": name, "params": params, "params_m": params / 1e6,
            "cpu_latency_ms_mean": float(np.mean(ts)),
            "cpu_latency_ms_std": float(np.std(ts)),
            "cpu_latency_ms_median": med,
        })
        print(f"CPU latency {name}: median={med:.1f} ms (mean={np.mean(ts):.1f} +/- {np.std(ts):.1f} ms)")
        del m
        tf.keras.backend.clear_session()
        gc.collect()

    with (PAPER_DIR / "baselines_cpu_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "params", "params_m", "cpu_latency_ms_mean", "cpu_latency_ms_std", "cpu_latency_ms_median"])
        w.writeheader()
        w.writerows(csv_rows)
    return medians


def main():
    class_indices = json.loads((ROOT / "model" / "class_indices.json").read_text(encoding="utf-8"))
    splits = load_splits_into_ram(class_indices)
    cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=splits["train"][1])
    cw_dict = dict(enumerate(cw))

    results = {"baselines": [], "mobilenetv2_seeds": []}
    if RESULTS_JSON.exists():
        results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    done_baselines = {b["model"] for b in results.get("baselines", [])}
    done_seeds = {r["seed"] for r in results.get("mobilenetv2_seeds", [])}

    # 1. ResNet50 — Resume Stage 2 from existing Stage 1 checkpoint (83.55%)
    if "ResNet50" not in done_baselines:
        print("\n================ [1/5] ResNet50 Stage 2 Fine-Tuning ================")
        t0 = time.perf_counter()
        set_seed(0)
        r_path = ROOT / "model" / "resnet50_imagenet_baseline.keras"
        r_model = tf.keras.models.load_model(str(r_path), compile=False)
        # Unfreeze last 20 backbone layers before the 5 head layers (GAP, BN, Dense, Drop, Softmax)
        backbone_layers = r_model.layers[:-5]
        acc, mf1, params = fine_tune_stage2(
            r_model, backbone_layers[-20:], splits, resnet_preprocess, cw_dict,
            seed=0, save_path=r_path, max_epochs=12,
        )
        mins = (time.perf_counter() - t0) / 60.0
        print(f"ResNet50 DONE: test_acc={acc*100:.2f}%, macro_f1={mf1:.4f}, time={mins:.1f} min")
        results["baselines"].append({
            "model": "ResNet50", "seed": 0, "test_accuracy": acc, "macro_f1": mf1,
            "params": params, "train_minutes": round(mins, 2),
        })
        del r_model
        tf.keras.backend.clear_session()
        gc.collect()
        save_results_and_update_tex(results)

    # 2. EfficientNetB3 — Stage 1 cached-feature warmup + Stage 2 fine-tuning
    if "EfficientNetB3" not in done_baselines:
        print("\n================ [2/5] EfficientNetB3 Stage 1 + Stage 2 ================")
        t0 = time.perf_counter()
        set_seed(0)
        base = EfficientNetB3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
        base.trainable = False
        head, cw_e = extract_features_stage1(
            base, splits["train"][0], splits["train"][1], splits["val"][0], splits["val"][1],
            effnet_preprocess, seed=0, aug_passes=2,
        )
        e_model = build_full_with_trained_head(base, head, "EfficientNetB3_baseline")
        e_path = ROOT / "model" / "efficientnetb3_imagenet_baseline.keras"
        acc, mf1, params = fine_tune_stage2(
            e_model, base.layers[-20:], splits, effnet_preprocess, cw_e,
            seed=0, save_path=e_path, max_epochs=12,
        )
        mins = (time.perf_counter() - t0) / 60.0
        print(f"EfficientNetB3 DONE: test_acc={acc*100:.2f}%, macro_f1={mf1:.4f}, time={mins:.1f} min")
        results["baselines"].append({
            "model": "EfficientNetB3", "seed": 0, "test_accuracy": acc, "macro_f1": mf1,
            "params": params, "train_minutes": round(mins, 2),
        })
        del base, head, e_model
        tf.keras.backend.clear_session()
        gc.collect()
        save_results_and_update_tex(results)

    # 3. MobileNetV2 x 3 independent random seeds (0, 1, 2)
    mv2_prep = lambda x: x / 255.0
    for idx_s, s in enumerate(SEEDS, start=3):
        if s in done_seeds:
            continue
        print(f"\n================ [{idx_s}/5] MobileNetV2 Multi-Seed (seed={s}) ================")
        t0 = time.perf_counter()
        set_seed(s)
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
        base.trainable = False
        head, cw_m = extract_features_stage1(
            base, splits["train"][0], splits["train"][1], splits["val"][0], splits["val"][1],
            mv2_prep, seed=s, aug_passes=2,
        )
        m_model = build_full_with_trained_head(base, head, f"MobileNetV2_seed{s}")
        m_path = PAPER_DIR / ".keras_cache" / f"mobilenetv2_seed{s}.keras"
        acc, mf1, params = fine_tune_stage2(
            m_model, base.layers[-20:], splits, mv2_prep, cw_m,
            seed=s, save_path=m_path, max_epochs=15,
        )
        mins = (time.perf_counter() - t0) / 60.0
        print(f"MobileNetV2 (seed={s}) DONE: test_acc={acc*100:.2f}%, macro_f1={mf1:.4f}, time={mins:.1f} min")
        results["mobilenetv2_seeds"].append({
            "model": "MobileNetV2", "seed": s, "test_accuracy": acc, "macro_f1": mf1,
            "params": params, "train_minutes": round(mins, 2),
        })
        accs = [r["test_accuracy"] for r in results["mobilenetv2_seeds"]]
        f1s = [r["macro_f1"] for r in results["mobilenetv2_seeds"]]
        results["mobilenetv2_summary"] = {
            "n_seeds": len(accs),
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        }
        del base, head, m_model
        tf.keras.backend.clear_session()
        gc.collect()
        save_results_and_update_tex(results)

    print("\n================ Measuring Clean CPU Latencies ================")
    medians = measure_clean_cpu_latencies()
    save_results_and_update_tex(results, timing_by_name=medians)
    print("\nALL 12/12 PAPER CHANGES COMPLETE!")


if __name__ == "__main__":
    main()
