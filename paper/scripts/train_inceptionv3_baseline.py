"""
Same-split InceptionV3 baseline on the exact 6,502 / 713 / 535 manifest split (224x224 RGB),
matching MobileNetV2, ResNet50, and EfficientNetB3 in Table II:
  - Frozen ImageNet backbone Stage 1 (cached features + augmented passes, lr=1e-3)
  - Stage 2 fine-tuning of last 20 backbone layers (full augmentation, lr=1e-5, best val_accuracy ckpt)
  - Clean single-image CPU latency benchmark on /CPU:0 (10 warmups + 100 timed runs)
"""
import csv
import gc
import json
import os
import random
import time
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
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess

IMG_SIZE = 224
BATCH_SIZE = 64
NUM_CLASSES = 17
EXPECTED_TEST = 535
SEED = 42
SAVE_PATH = ROOT / "model" / "inceptionv3_imagenet_baseline.keras"
OUT_JSON = PAPER_DIR / "inceptionv3_baseline_result.json"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _load_one(args):
    path_str, label = args
    with Image.open(path_str) as im:
        im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)
        return np.asarray(im, dtype=np.uint8), label


def load_splits(class_indices):
    manifest = PAPER_DIR / "dataset_manifest.csv"
    buckets = {"train": [], "val": [], "test": []}
    with manifest.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            buckets[row["split"]].append((str(ROOT / row["relative_path"]), class_indices[row["class"]]))

    print(
        f"Loading exact manifest split into RAM: "
        f"train={len(buckets['train'])}, val={len(buckets['val'])}, test={len(buckets['test'])}...",
        flush=True,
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
    print(f"Loaded all images into RAM in {time.perf_counter() - t0:.1f}s", flush=True)
    return splits


def make_aug_layer():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(20.0 / 360.0, fill_mode="nearest"),
        layers.RandomZoom(0.2, fill_mode="nearest"),
        layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
    ], name="train_aug")


def make_tf_dataset(xs, ys, training: bool, seed: int):
    ds = tf.data.Dataset.from_tensor_slices((xs, ys))
    if training:
        ds = ds.shuffle(len(ys), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)
    aug = make_aug_layer() if training else None

    def _map(batch_x, batch_y):
        x = tf.cast(batch_x, tf.float32)
        if aug is not None:
            x = aug(x, training=True)
        x = inception_preprocess(x)
        y = tf.one_hot(batch_y, NUM_CLASSES)
        return x, y

    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def extract_features_stage1(base_model, xs_tr, ys_tr, xs_va, ys_va, aug_passes: int = 2):
    feat_model = Model(inputs=base_model.input, outputs=layers.GlobalAveragePooling2D()(base_model.output))
    aug = make_aug_layer()

    def _extract_pass(xs, apply_aug: bool):
        ds = tf.data.Dataset.from_tensor_slices(xs).batch(BATCH_SIZE)

        def _m(bx):
            x = tf.cast(bx, tf.float32)
            if apply_aug:
                x = aug(x, training=True)
            return inception_preprocess(x)

        return feat_model.predict(ds.map(_m, num_parallel_calls=tf.data.AUTOTUNE), verbose=0)

    print("  Stage 1: extracting frozen InceptionV3 features (original + 2 augmented passes)...", flush=True)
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
    best_s1 = float(max(h1.history["val_accuracy"]))
    print(f"  Stage 1 best val_accuracy: {best_s1*100:.2f}%", flush=True)
    return head_model, cw_dict, best_s1


def build_full_with_trained_head(base_model, head_model):
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.5, name="head_drop")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="head_out")(x)
    full = Model(inputs=base_model.input, outputs=out, name="InceptionV3_baseline")
    for lname in ("head_bn", "head_dense", "head_out"):
        full.get_layer(lname).set_weights(head_model.get_layer(lname).get_weights())
    return full


def eval_on_test(model, xs_te, ys_te):
    ds_te = make_tf_dataset(xs_te, ys_te, training=False, seed=0)
    probs = model.predict(ds_te, verbose=0)
    yp = probs.argmax(axis=1)
    acc = float(accuracy_score(ys_te, yp))
    mf1 = float(f1_score(ys_te, yp, labels=np.arange(NUM_CLASSES), average="macro", zero_division=0))
    return acc, mf1


def benchmark_cpu_latency(model_path: Path, sample_img: np.ndarray):
    tf.keras.backend.clear_session()
    gc.collect()
    with tf.device("/CPU:0"):
        model = tf.keras.models.load_model(str(model_path), compile=False)
        x = inception_preprocess(sample_img.astype(np.float32))[None, ...]
        x_tf = tf.convert_to_tensor(x, dtype=tf.float32)
        for _ in range(10):
            _ = model(x_tf, training=False)
        times_ms = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model(x_tf, training=False)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def main():
    set_seed(SEED)
    class_indices = json.loads((ROOT / "model" / "class_indices.json").read_text(encoding="utf-8"))
    splits = load_splits(class_indices)

    t_start = time.perf_counter()
    base = InceptionV3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False

    head_model, cw_dict, s1_val = extract_features_stage1(
        base, splits["train"][0], splits["train"][1], splits["val"][0], splits["val"][1], aug_passes=2
    )
    full = build_full_with_trained_head(base, head_model)

    # Evaluate Stage 1 test accuracy for logging
    s1_test_acc, s1_test_f1 = eval_on_test(full, splits["test"][0], splits["test"][1])
    print(f"  Stage 1 test accuracy: {s1_test_acc*100:.2f}%, Macro-F1: {s1_test_f1:.4f}", flush=True)

    # Stage 2 fine-tuning: unfreeze last 20 backbone layers
    for l in base.layers[-20:]:
        l.trainable = True
    full.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    ds_tr = make_tf_dataset(splits["train"][0], splits["train"][1], training=True, seed=SEED)
    ds_va = make_tf_dataset(splits["val"][0], splits["val"][1], training=False, seed=SEED)

    _, pre_va_acc = full.evaluate(ds_va, verbose=0)
    print(f"  Pre-Stage-2 val_accuracy: {pre_va_acc*100:.2f}% — starting Stage 2 fine-tuning (up to 15 epochs)...", flush=True)
    full.save(str(SAVE_PATH))

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        str(SAVE_PATH),
        save_best_only=True,
        monitor="val_accuracy",
        initial_value_threshold=pre_va_acc,
        verbose=1,
    )
    h2 = full.fit(
        ds_tr,
        validation_data=ds_va,
        epochs=15,
        class_weight=cw_dict,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy", verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5, min_lr=1e-7, verbose=0),
            ckpt,
        ],
        verbose=2,
    )
    runtime_min = (time.perf_counter() - t_start) / 60.0

    best_model = tf.keras.models.load_model(str(SAVE_PATH), compile=False)
    test_acc, test_mf1 = eval_on_test(best_model, splits["test"][0], splits["test"][1])
    total_params = int(best_model.count_params())

    print("Benchmarking clean CPU latency (10 warmups + 100 timed runs)...", flush=True)
    lat = benchmark_cpu_latency(SAVE_PATH, splits["test"][0][0])

    res = {
        "model": "InceptionV3",
        "input_size": IMG_SIZE,
        "total_params": total_params,
        "stage1_best_val_accuracy": s1_val,
        "stage1_test_accuracy": s1_test_acc,
        "stage1_test_macro_f1": s1_test_f1,
        "stage2_epochs_run": len(h2.history["val_accuracy"]),
        "stage2_best_val_accuracy": float(max(h2.history["val_accuracy"])),
        "test_accuracy": test_acc,
        "macro_f1": test_mf1,
        "runtime_min": round(runtime_min, 2),
        "cpu_latency": lat,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== INCEPTIONV3 SAME-SPLIT RESULT ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
