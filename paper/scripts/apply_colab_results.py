"""
Measure single-image CPU inference latency and parameter counts locally on this machine
for MobileNetV2, ResNet50, and EfficientNetB3, combine with Colab GPU accuracy/macro-F1
and multi-seed results (paper/colab_results.json), and automatically update Table II
and the multi-seed sentence in paper/main.tex.

Usage (after downloading colab_results.json + .keras weights from Google Colab):
    python paper/scripts/apply_colab_results.py
"""
import csv
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
_keras_home = PAPER_DIR / ".keras_cache"
_keras_home.mkdir(parents=True, exist_ok=True)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KERAS_HOME"] = str(_keras_home)

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import EfficientNetB3, MobileNetV2, ResNet50

IMG_SIZE = 224


def build_architecture_for_timing(ctor, name):
    base = ctor(weights=None, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(17, activation="softmax")(x)
    return Model(inputs=base.input, outputs=out, name=name)


def measure_cpu_latency_and_params(model_path: Path, fallback_ctor, model_name: str, runs: int = 100):
    if model_path.exists():
        model = tf.keras.models.load_model(str(model_path), compile=False)
        source = f"loaded {model_path.name}"
    else:
        model = build_architecture_for_timing(fallback_ctor, model_name)
        source = "architecture-only (weights not local)"

    params = int(model.count_params())
    dummy = np.random.default_rng(0).random((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)

    with tf.device("/CPU:0"):
        for _ in range(10):
            model(dummy, training=False).numpy()
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(dummy, training=False).numpy()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    del model
    tf.keras.backend.clear_session()
    return {
        "model": model_name,
        "params": params,
        "params_m": params / 1e6,
        "cpu_latency_ms_mean": float(np.mean(times_ms)),
        "cpu_latency_ms_std": float(np.std(times_ms)),
        "cpu_latency_ms_median": float(np.median(times_ms)),
        "source": source,
    }


def main():
    colab_path = PAPER_DIR / "colab_results.json"
    audit_path = PAPER_DIR / "audit_results.json"
    assert audit_path.exists(), "Run paper/scripts/run_full_audit.py first."

    with audit_path.open(encoding="utf-8") as f:
        audit = json.load(f)

    colab = None
    if colab_path.exists():
        with colab_path.open(encoding="utf-8") as f:
            colab = json.load(f)
        print(f"Loaded Colab results from {colab_path}")
    else:
        print(f"NOTE: {colab_path} not found yet — measuring local CPU latency & parameter counts only.")

    specs = [
        ("MobileNetV2", ROOT / "model" / "food_model.keras", MobileNetV2),
        ("ResNet50", ROOT / "model" / "resnet50_imagenet_baseline.keras", ResNet50),
        ("EfficientNetB3", ROOT / "model" / "efficientnetb3_imagenet_baseline.keras", EfficientNetB3),
    ]

    timing_rows = []
    for name, path, ctor in specs:
        print(f"Benchmarking {name} on CPU (10 warmup + 100 timed single-image runs)...")
        info = measure_cpu_latency_and_params(path, ctor, name)
        if name == "MobileNetV2":
            info["test_accuracy"] = audit["mobilenetv2"]["accuracy"]
            info["macro_f1"] = audit["mobilenetv2"]["macro_f1"]
        elif colab is not None:
            match = [b for b in colab.get("baselines", []) if b["model"] == name]
            if match:
                info["test_accuracy"] = match[0]["test_accuracy"]
                info["macro_f1"] = match[0]["macro_f1"]
        timing_rows.append(info)
        print(
            f"  {name}: params={info['params']:,} ({info['params_m']:.2f}M), "
            f"CPU={info['cpu_latency_ms_mean']:.1f} +/- {info['cpu_latency_ms_std']:.1f} ms "
            f"(median {info['cpu_latency_ms_median']:.1f} ms) [{info['source']}]"
        )

    csv_out = PAPER_DIR / "baselines_cpu_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model", "test_accuracy", "macro_f1", "params", "params_m",
                "cpu_latency_ms_mean", "cpu_latency_ms_std", "cpu_latency_ms_median", "source",
            ],
        )
        writer.writeheader()
        for r in timing_rows:
            writer.writerow(r)
    print(f"Wrote {csv_out}")

    # Update paper/main.tex automatically if present
    tex_path = PAPER_DIR / "main.tex"
    if not tex_path.exists():
        return

    tex = tex_path.read_text(encoding="utf-8")

    # Build Table II rows
    by_name = {r["model"]: r for r in timing_rows}
    cite_map = {
        "MobileNetV2": r"\textbf{MobileNetV2}~\cite{sandler2018mobilenetv2} \textbf{(Ours)}",
        "ResNet50": r"ResNet50~\cite{he2016resnet}",
        "EfficientNetB3": r"EfficientNetB3~\cite{tan2019efficientnet}",
    }
    table_lines = []
    for name in ("MobileNetV2", "ResNet50", "EfficientNetB3"):
        r = by_name[name]
        acc_str = f"{r['test_accuracy']*100:.2f}\\%" if "test_accuracy" in r else "Pending Colab"
        f1_str = f"{r['macro_f1']:.3f}" if "macro_f1" in r else "Pending"
        if name == "MobileNetV2":
            acc_str = f"\\textbf{{{acc_str}}}"
            f1_str = f"\\textbf{{{f1_str}}}"
        params_str = f"{r['params_m']:.2f}M"
        lat_str = f"{r['cpu_latency_ms_median']:.1f}"
        table_lines.append(f"{cite_map[name]} & {acc_str} & {f1_str} & {params_str} & {lat_str} \\\\")

    new_block = "% BEGIN_TABLE_II_ROWS\n" + "\n".join(table_lines) + "\n% END_TABLE_II_ROWS"
    tex = re.sub(
        r"% BEGIN_TABLE_II_ROWS.*?% END_TABLE_II_ROWS",
        lambda _: new_block,
        tex,
        flags=re.DOTALL,
    )

    if colab is not None and "mobilenetv2_summary" in colab:
        ms = colab["mobilenetv2_summary"]
        ms_line = (
            "% BEGIN_MULTISEED\n"
            f"Across {ms['n_seeds']} independent random seeds on the identical split, "
            f"MobileNetV2 achieved a mean test accuracy of {ms['accuracy_mean']*100:.2f}\\% "
            f"$\\pm$ {ms['accuracy_std']*100:.2f}\\% and a mean macro-F1 of "
            f"{ms['macro_f1_mean']:.3f} $\\pm$ {ms['macro_f1_std']:.3f}, confirming stable "
            "generalization across training initializations.\n"
            "% END_MULTISEED"
        )
        tex = re.sub(
            r"% BEGIN_MULTISEED.*?% END_MULTISEED",
            lambda _: ms_line,
            tex,
            flags=re.DOTALL,
        )

    tex_path.write_text(tex, encoding="utf-8")
    print(f"Updated {tex_path} with latest CPU latency, parameter counts, and Colab results.")

    # Rebuild ready-to-upload Overleaf zip
    import zipfile
    zip_path = PAPER_DIR / "overleaf_upload.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(PAPER_DIR / "main.tex", "main.tex")
        zf.write(PAPER_DIR / "references.bib", "references.bib")
        for pdf_fig in sorted((PAPER_DIR / "figures").glob("*.pdf")):
            zf.write(pdf_fig, f"figures/{pdf_fig.name}")
    print(f"Rebuilt Overleaf package: {zip_path}")


if __name__ == "__main__":
    main()
