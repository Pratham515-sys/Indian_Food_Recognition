import csv
import io
import json
import os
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
import tensorflow as tf


def compute_dhash(path_str: str) -> int:
    with Image.open(path_str) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    diff = g[:, 1:] > g[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(b)
    return bits


def load_rgb_224(path_str: str) -> np.ndarray:
    with Image.open(path_str) as im:
        arr = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    return arr


def eval_524_dedup(model, ci):
    rows = list(csv.DictReader((PAPER_DIR / "dataset_manifest.csv").open(encoding="utf-8")))
    tr_rows = [r for r in rows if r["split"] != "test"]
    te_rows = [r for r in rows if r["split"] == "test"]
    tr_shas = {r["sha256"] for r in tr_rows}

    with ThreadPoolExecutor(max_workers=8) as ex:
        tr_dh = list(ex.map(compute_dhash, [str(ROOT / r["relative_path"]) for r in tr_rows]))
        te_dh = list(ex.map(compute_dhash, [str(ROOT / r["relative_path"]) for r in te_rows]))
        te_imgs = np.stack(list(ex.map(load_rgb_224, [str(ROOT / r["relative_path"]) for r in te_rows])))

    probs = model.predict(te_imgs, batch_size=64, verbose=0)
    yt = np.array([ci[r["class"]] for r in te_rows])
    yp = probs.argmax(axis=1)

    ov = np.array([
        (r["sha256"] in tr_shas) or any((h ^ t).bit_count() <= 4 for t in tr_dh)
        for r, h in zip(te_rows, te_dh)
    ])
    n_ov = int(ov.sum())
    ov_correct = int((yt[ov] == yp[ov]).sum())
    n_clean = int((~ov).sum())
    clean_correct = int((yt[~ov] == yp[~ov]).sum())
    clean_acc = float(accuracy_score(yt[~ov], yp[~ov]))
    clean_f1 = float(f1_score(yt[~ov], yp[~ov], labels=np.arange(17), average="macro", zero_division=0))

    res = {
        "overlap_count": n_ov,
        "overlap_correct": ov_correct,
        "clean_test_count": n_clean,
        "clean_test_correct": clean_correct,
        "clean_test_accuracy": clean_acc,
        "clean_test_macro_f1": clean_f1,
    }
    print("DEDUP 524 RESULT:", json.dumps(res, indent=2))
    return res


def eval_near_ood_food101(model, ci):
    snap_dir = Path(os.environ["USERPROFILE"]) / ".cache" / "huggingface" / "hub" / "datasets--food101" / "snapshots"
    if not snap_dir.exists():
        print("No local Food-101 cache found.")
        return None

    parquets = sorted(snap_dir.rglob("validation-*.parquet"))
    if not parquets:
        print("No Food-101 validation parquet files found.")
        return None

    import pyarrow.parquet as pq
    # Standard Food-101 class IDs (alphabetical 0..100):
    # Pick 10 clearly non-Indian / unsupported food categories (20 images each = 200 near-OOD images)
    target_classes = {
        76: "pizza",
        53: "hamburger",
        40: "french_fries",
        95: "sushi",
        90: "spaghetti_bolognese",
        11: "caesar_salad",
        58: "ice_cream",
        31: "donuts",
        81: "ramen",
        96: "tacos",
    }
    per_cls_limit = 20
    collected = {k: [] for k in target_classes}

    for pf in parquets:
        try:
            tbl = pq.read_table(pf, columns=["image", "label"])
        except Exception as e:
            print("Cannot read parquet:", pf, e)
            return None
        labels_col = tbl["label"].to_pylist()
        imgs_col = tbl["image"].to_pylist()
        for img_dict, lbl in zip(imgs_col, labels_col):
            if lbl in collected and len(collected[lbl]) < per_cls_limit:
                b = img_dict["bytes"]
                with Image.open(io.BytesIO(b)) as im:
                    arr = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
                collected[lbl].append(arr)
        if all(len(v) >= per_cls_limit for v in collected.values()):
            break

    all_imgs = []
    all_names = []
    for lbl, arrs in collected.items():
        all_imgs.extend(arrs)
        all_names.extend([target_classes[lbl]] * len(arrs))

    if not all_imgs:
        return None

    X = np.stack(all_imgs)
    probs = model.predict(X, batch_size=64, verbose=0)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    other_idx = ci["other"]

    n = len(X)
    pred_other_frac = float(np.mean(pred == other_idx))
    fars = {}
    for tau in (0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        fa = int(np.sum((pred != other_idx) & (conf >= tau)))
        fars[f"{tau:.2f}"] = {"false_accepts": fa, "total": n, "far": fa / n}

    out = {
        "source": "Food-101 validation (10 unsupported Western/Asian dishes x 20 images)",
        "classes": list(target_classes.values()),
        "total_images": n,
        "pred_other_any_conf_fraction": pred_other_frac,
        "fars": fars,
    }
    print("NEAR-OOD FOOD-101 RESULT:", json.dumps(out, indent=2))
    return out


def main():
    ci = json.loads((ROOT / "model" / "class_indices.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(str(ROOT / "model" / "food_model.keras"), compile=False)
    dedup = eval_524_dedup(model, ci)
    near_ood = eval_near_ood_food101(model, ci)
    out = {"dedup_524": dedup, "near_ood_food101": near_ood}
    (PAPER_DIR / "extra_audits.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
