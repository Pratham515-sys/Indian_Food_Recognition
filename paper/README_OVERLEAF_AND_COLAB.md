# Overleaf Compilation & Experiment Reproducibility Guide

All experiments reported in the paper (**Table I–V**, **Fig. 1–3**) are **already completed and logged** in this repository. All four Table II models (**MobileNetV2 85.79%**, **EfficientNetB3 85.79%**, **ResNet50 84.67%**, **InceptionV3 81.68%** at standardized `224×224` on the exact `6,502 / 713 / 535` split) and 3 auxiliary MobileNetV2 seeds were **trained and latency-benchmarked locally on a CPU-only Windows 11 workstation** (`paper/baseline_training_logs.txt`).

---

## 1. Compile the IEEE PDF on Overleaf (~1 minute)
1. Go to [https://www.overleaf.com](https://www.overleaf.com) → **New Project → Upload Project**.
2. Upload **`paper/overleaf_upload.zip`** (contains `main.tex`, `references.bib`, and vector PDFs `figures/fig1_class_distribution.pdf`, `figures/fig2_confusion_matrix.pdf`, `figures/fig3_risk_coverage.pdf`).
3. Click **Recompile** to build the 4-page `IEEEtran` two-column PDF.

To rebuild the local PDF directly with Python (ReportLab):
```powershell
python paper/scripts/build_ieee_pdf.py
```

---

## 2. Reproducing the Published CPU Baseline & Audit Runs
- **Full dataset / CI / confusion-matrix / MS COCO audit:** `python paper/scripts/run_full_audit.py`
- **Clean 524-image dedup check & Food-101 near-OOD sweep:** `python paper/scripts/eval_clean524_and_near_ood.py`
- **Same-split ResNet50, EfficientNetB3, and 3 auxiliary MobileNetV2 seeds (local CPU):** `python paper/scripts/train_local_cpu_all.py`
- **Same-split InceptionV3 at 224×224 (local CPU):** `python paper/scripts/train_inceptionv3_baseline.py`
- **Regenerate vector figures (`fig1`, `fig2`, `fig3`):** `python paper/scripts/generate_figures.py`

> **Optional GPU notebook:** `paper/colab_baselines_and_seeds.ipynb` is provided solely as an optional Google Colab T4 GPU helper if you wish to re-run baselines or run 5 full-schedule seeds faster on GPU; it was **not** used to produce the published CPU Table II numbers in `paper/baseline_training_logs.txt`.

---

## 3. Included Reproducibility Files
- `paper/main.tex` — Complete 4-page IEEEtran manuscript (148-word abstract, 5 tables, 3 figures, **24 verified references**)
- `paper/references.bib` — 24 verified BibTeX citations in strict first-appearance order
- `paper/dataset_manifest.csv` — All 7,750 images with split (`train`/`val`/`test`), class label, SHA-256 hash, and dimensions
- `paper/crawler_queries.csv` — Exact Bing Image Crawler queries
- `paper/baseline_training_logs.txt` & `paper/baselines_cpu_summary.csv` — Complete Table II training and CPU latency logs
- `paper/audit_results.json` & `paper/extra_audits.json` — Machine-readable evaluation, duplicate, MS COCO, and Food-101 audits
- `paper/nutrition_validation.csv` — 8-dish per-100g energy audit against INDB (2024 / May 2025 corrigendum)
- `paper/figures/` — High-resolution vector `.pdf` and 300-DPI `.png` figures (`fig1`, `fig2`, `fig3`)
