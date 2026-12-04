import csv
import hashlib
import json
import math
import os
import platform
import time
from collections import defaultdict
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
_keras_home = Path(__file__).resolve().parents[2] / "paper" / ".keras_cache"
_keras_home.mkdir(parents=True, exist_ok=True)
os.environ["KERAS_HOME"] = str(_keras_home)

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
PAPER_DIR.mkdir(exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VAL_SPLIT = 0.1
SEED = 0
BOOTSTRAP_N = 10000


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(b)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return center - half, center + half


def bootstrap_cis(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, n_resamples: int = BOOTSTRAP_N):
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_resamples, n))
    st = y_true[idx]
    sp = y_pred[idx]

    accs = np.mean(st == sp, axis=1)
    offsets = np.arange(n_resamples, dtype=np.int64)[:, None] * (num_classes ** 2)
    encoded = offsets + st * num_classes + sp
    mats = np.bincount(encoded.ravel(), minlength=n_resamples * num_classes ** 2).reshape(
        n_resamples, num_classes, num_classes
    )
    tp = np.diagonal(mats, axis1=1, axis2=2)
    denom = mats.sum(axis=1) + mats.sum(axis=2)
    f1s = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom != 0)
    macro_f1s = f1s.mean(axis=1)

    return {
        "accuracy_ci95": [float(x) for x in np.percentile(accs, [2.5, 97.5])],
        "macro_f1_ci95": [float(x) for x in np.percentile(macro_f1s, [2.5, 97.5])],
    }


def audit_dataset_and_manifest(class_names):
    # Reproduce Keras ImageDataGenerator validation_split=0.1 per-class split
    tr_gen = ImageDataGenerator(validation_split=VAL_SPLIT)
    tr_flow = tr_gen.flow_from_directory(
        str(ROOT / "dataset" / "train"),
        target_size=(224, 224),
        batch_size=32,
        shuffle=False,
        subset="training",
    )
    va_flow = tr_gen.flow_from_directory(
        str(ROOT / "dataset" / "train"),
        target_size=(224, 224),
        batch_size=32,
        shuffle=False,
        subset="validation",
    )
    te_gen = ImageDataGenerator()
    te_flow = te_gen.flow_from_directory(
        str(ROOT / "dataset" / "test"),
        target_size=(224, 224),
        batch_size=32,
        shuffle=False,
    )

    tr_files = {f.replace("\\", "/") for f in tr_flow.filenames}
    va_files = {f.replace("\\", "/") for f in va_flow.filenames}

    per_class = {c: {"train": 0, "val": 0, "test": 0, "total": 0} for c in class_names}
    manifest_rows = []
    sha_map = defaultdict(list)
    dhash_records = []

    for split_root, split_name in [(ROOT / "dataset" / "train", "train_pool"), (ROOT / "dataset" / "test", "test")]:
        for cls in class_names:
            cls_dir = split_root / cls
            if not cls_dir.is_dir():
                continue
            for p in sorted(cls_dir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                    continue
                rel_cls = f"{cls}/{p.name}"
                if split_name == "train_pool":
                    sub_split = "val" if rel_cls in va_files else "train"
                else:
                    sub_split = "test"
                per_class[cls][sub_split] += 1
                per_class[cls]["total"] += 1

                raw = p.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                try:
                    with Image.open(p) as im:
                        w, h = im.size
                        dh = compute_dhash(im)
                except Exception:
                    w, h, dh = 0, 0, None

                rel_path = p.relative_to(ROOT).as_posix()
                sha_map[sha].append((sub_split, cls, rel_path))
                if dh is not None:
                    dhash_records.append((sub_split, cls, rel_path, dh))

                manifest_rows.append({
                    "relative_path": rel_path,
                    "split": sub_split,
                    "class": cls,
                    "sha256": sha,
                    "width": w,
                    "height": h,
                })

    # Write manifest CSV
    manifest_path = PAPER_DIR / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["relative_path", "split", "class", "sha256", "width", "height"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Exact duplicate stats
    exact_groups = [v for v in sha_map.values() if len(v) > 1]
    exact_within_trainval = 0
    exact_within_test = 0
    exact_cross_train_test = 0
    for grp in exact_groups:
        splits = {x[0] for x in grp}
        if "test" in splits and ("train" in splits or "val" in splits):
            exact_cross_train_test += 1
        elif splits == {"test"}:
            exact_within_test += 1
        else:
            exact_within_trainval += 1

    # Exact dHash collisions (Hamming == 0) across train/val vs test
    dhash_map = defaultdict(list)
    for rec in dhash_records:
        dhash_map[rec[3]].append(rec)

    near_cross_exact_dhash = 0
    for grp in dhash_map.values():
        splits = {x[0] for x in grp}
        if "test" in splits and ("train" in splits or "val" in splits):
            near_cross_exact_dhash += 1

    # Cross-split near-duplicate check (Hamming <= 4) between test and train/val
    test_hashes = [(r[2], r[1], r[3]) for r in dhash_records if r[0] == "test"]
    trainval_hashes = [(r[2], r[1], r[3]) for r in dhash_records if r[0] != "test"]
    near_cross_hamming4 = 0
    for _, _, th in test_hashes:
        if any(hamming(th, trh) <= 4 for _, _, trh in trainval_hashes):
            near_cross_hamming4 += 1

    totals = {
        "train": sum(v["train"] for v in per_class.values()),
        "val": sum(v["val"] for v in per_class.values()),
        "test": sum(v["test"] for v in per_class.values()),
        "total": sum(v["total"] for v in per_class.values()),
    }
    return {
        "per_class": per_class,
        "totals": totals,
        "duplicates": {
            "exact_sha256_groups_total": len(exact_groups),
            "exact_sha256_within_trainval_groups": exact_within_trainval,
            "exact_sha256_within_test_groups": exact_within_test,
            "exact_sha256_cross_train_test_groups": exact_cross_train_test,
            "dhash0_cross_train_test_groups": near_cross_exact_dhash,
            "dhash_hamming_le4_test_images_matching_trainval": near_cross_hamming4,
        },
        "manifest_path": str(manifest_path),
    }


def evaluate_mobilenet(class_names, class_indices):
    model = tf.keras.models.load_model(str(ROOT / "model" / "food_model.keras"), compile=False)
    total_params = int(model.count_params())

    # Evaluate on 535 test images
    test_gen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_data = test_gen.flow_from_directory(
        str(ROOT / "dataset" / "test"),
        target_size=(224, 224),
        batch_size=32,
        shuffle=False,
    )
    assert test_data.samples == 535, f"Expected 535 test samples, got {test_data.samples}"
    probs = model.predict(test_data, steps=len(test_data), verbose=0)
    y_true = test_data.classes
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    n = len(y_true)
    correct = int(np.sum(y_true == y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=np.arange(len(class_names)), average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=np.arange(len(class_names)), average="weighted", zero_division=0))
    w_lo, w_hi = wilson_ci(correct, n)
    boot = bootstrap_cis(y_true, y_pred, len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    assert int(cm.sum()) == 535

    rep = classification_report(
        y_true, y_pred, labels=np.arange(len(class_names)),
        target_names=class_names, output_dict=True, zero_division=0,
    )

    # CPU single-image inference latency (10 warmups, 100 timed runs)
    sample = np.asarray(test_data[0][0][:1], dtype=np.float32)
    with tf.device("/CPU:0"):
        for _ in range(10):
            model(sample, training=False).numpy()
        times_ms = []
        for _ in range(100):
            t0 = time.perf_counter()
            model(sample, training=False).numpy()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    # External MS COCO non-food evaluation (300 images)
    ext_dir = ROOT / "external_nonfood"
    ext_paths = sorted(p for p in ext_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    ext_imgs = []
    for p in ext_paths:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
            ext_imgs.append(arr)
    ext_imgs = np.stack(ext_imgs)
    ext_probs = model.predict(ext_imgs, batch_size=64, verbose=0)
    ext_pred = ext_probs.argmax(axis=1)
    ext_conf = ext_probs.max(axis=1)
    other_idx = class_indices["other"]
    ext_pred_other_frac = float(np.mean(ext_pred == other_idx))

    # Threshold sweeps
    sweep = []
    for tau in np.round(np.arange(0.50, 0.951, 0.05), 2):
        cov_mask = conf >= tau
        cov = float(np.mean(cov_mask))
        sel_acc = float(np.mean(y_pred[cov_mask] == y_true[cov_mask])) if np.any(cov_mask) else float("nan")
        ext_far = float(np.mean((ext_pred != other_idx) & (ext_conf >= tau)))
        # Also test-set 'other' class false-accept rate (non-food in test set accepted as a food dish)
        test_other_mask = y_true == other_idx
        test_other_far = float(np.mean((y_pred[test_other_mask] != other_idx) & (conf[test_other_mask] >= tau)))
        sweep.append({
            "threshold": float(tau),
            "coverage": cov,
            "accepted_count": int(np.sum(cov_mask)),
            "selective_accuracy": sel_acc,
            "risk": 1.0 - sel_acc,
            "external_nonfood_far": ext_far,
            "external_nonfood_false_accepts": int(np.sum((ext_pred != other_idx) & (ext_conf >= tau))),
            "test_other_far": test_other_far,
        })

    # Fine curve for risk-coverage plot (101 points)
    fine_curve = []
    for tau in np.linspace(0.0, 1.0, 101):
        cov_mask = conf >= tau
        if np.any(cov_mask):
            cov = float(np.mean(cov_mask))
            sel_acc = float(np.mean(y_pred[cov_mask] == y_true[cov_mask]))
            fine_curve.append({"threshold": float(tau), "coverage": cov, "risk": 1.0 - sel_acc, "selective_accuracy": sel_acc})

    # Compute AURC (Area Under Risk-Coverage curve)
    pts = sorted([(p["coverage"], p["risk"]) for p in fine_curve], key=lambda x: x[0])
    cov_arr = np.array([p[0] for p in pts])
    risk_arr = np.array([p[1] for p in pts])
    aurc = float(np.trapezoid(risk_arr, cov_arr)) if hasattr(np, "trapezoid") else float(np.trapz(risk_arr, cov_arr))

    return {
        "total_params": total_params,
        "cpu_latency_ms_mean": float(np.mean(times_ms)),
        "cpu_latency_ms_std": float(np.std(times_ms)),
        "cpu_latency_ms_median": float(np.median(times_ms)),
        "test_samples": n,
        "correct": correct,
        "accuracy": acc,
        "accuracy_wilson_ci95": [float(w_lo), float(w_hi)],
        "accuracy_bootstrap_ci95": boot["accuracy_ci95"],
        "macro_f1": macro_f1,
        "macro_f1_bootstrap_ci95": boot["macro_f1_ci95"],
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm.tolist(),
        "per_class_report": {c: rep[c] for c in class_names},
        "external_nonfood_count": len(ext_paths),
        "external_pred_other_fraction": ext_pred_other_frac,
        "aurc": aurc,
        "threshold_sweep": sweep,
        "fine_risk_coverage": fine_curve,
    }


def main():
    with (ROOT / "model" / "class_indices.json").open(encoding="utf-8") as f:
        class_indices = json.load(f)
    class_names = [k for k, _ in sorted(class_indices.items(), key=lambda kv: kv[1])]

    print("Auditing dataset splits and duplicates...")
    ds_audit = audit_dataset_and_manifest(class_names)
    print("Evaluating MobileNetV2, CIs, CPU latency, and threshold sweep...")
    eval_audit = evaluate_mobilenet(class_names, class_indices)

    out = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "tf_version": tf.__version__,
        "class_names": class_names,
        "dataset": ds_audit,
        "mobilenetv2": eval_audit,
    }
    out_path = PAPER_DIR / "audit_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== SUMMARY ===")
    print("Dataset totals:", ds_audit["totals"])
    print("Duplicates:", ds_audit["duplicates"])
    print(f"MobileNetV2 params: {eval_audit['total_params']:,}")
    print(f"CPU latency: {eval_audit['cpu_latency_ms_mean']:.2f} +/- {eval_audit['cpu_latency_ms_std']:.2f} ms (median {eval_audit['cpu_latency_ms_median']:.2f} ms)")
    print(f"Test Acc: {eval_audit['accuracy']*100:.2f}% ({eval_audit['correct']}/{eval_audit['test_samples']})")
    print(f"  Wilson 95% CI:    [{eval_audit['accuracy_wilson_ci95'][0]*100:.2f}%, {eval_audit['accuracy_wilson_ci95'][1]*100:.2f}%]")
    print(f"  Bootstrap 95% CI: [{eval_audit['accuracy_bootstrap_ci95'][0]*100:.2f}%, {eval_audit['accuracy_bootstrap_ci95'][1]*100:.2f}%]")
    print(f"Macro-F1: {eval_audit['macro_f1']:.4f} (95% bootstrap CI: [{eval_audit['macro_f1_bootstrap_ci95'][0]:.4f}, {eval_audit['macro_f1_bootstrap_ci95'][1]:.4f}])")
    print(f"External non-food ({eval_audit['external_nonfood_count']} COCO): pred other = {eval_audit['external_pred_other_fraction']*100:.2f}%")
    print(f"AURC: {eval_audit['aurc']:.4f}")
    t75 = [r for r in eval_audit["threshold_sweep"] if abs(r["threshold"] - 0.75) < 1e-6][0]
    print(f"At 0.75: coverage={t75['coverage']*100:.2f}% ({t75['accepted_count']}/535), sel_acc={t75['selective_accuracy']*100:.2f}%, ext_FAR={t75['external_nonfood_far']*100:.2f}% ({t75['external_nonfood_false_accepts']}/300), test_other_FAR={t75['test_other_far']*100:.2f}%")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
