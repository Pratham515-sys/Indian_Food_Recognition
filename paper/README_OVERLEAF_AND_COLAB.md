# Overleaf & Google Colab Quick Guide (Step-by-Step)

Everything in `paper/` is ready for **Overleaf** (`IEEEtran` two-column conference format matching your original PDF). Only the **same-split ResNet50 / EfficientNetB3 accuracy** and **3-seed MobileNetV2 mean ± SD** wait on your ~1.5–2 hr free Google Colab GPU run.

---

## Step 1: Run the 1-Click Colab GPU Notebook (~1.5–2 hours, hands-off)
1. Zip your project's `dataset` folder (`dataset/train` and `dataset/test`) as **`dataset.zip`** and upload it to **Google Drive → My Drive** (`MyDrive/dataset.zip`).
2. Open [https://colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → select **`paper/colab_baselines_and_seeds.ipynb`**.
3. In Colab: **Runtime → Change runtime type → T4 GPU → Save**.
4. Click **Runtime → Run all** (approve Google Drive access when prompted).
5. When it finishes, open **Google Drive → `MyDrive/indian_food_colab_outputs/`** and download:
   - `colab_results.json` → place into **`paper/colab_results.json`**
   - *(Optional, for exact loaded-weight CPU timing)* `resnet50_imagenet_baseline.keras` and `efficientnetb3_imagenet_baseline.keras` → place into **`model/`**

---

## Step 2: Plug Final Numbers + Local CPU Latency into `paper/main.tex` (~2 minutes)
Run this single PowerShell command from your project folder (when no heavy training is running on CPU):

```powershell
& "C:\Users\Prath\AppData\Local\Programs\Python\Python312\python.exe" paper/scripts/apply_colab_results.py
```

This automatically benchmarks real single-image CPU latency for MobileNetV2, ResNet50, and EfficientNetB3 on your laptop and updates **Table II** and the **multi-seed summary** inside **`paper/main.tex`**.

---

## Step 3: Compile the Final IEEE PDF on Overleaf (~2 minutes)
1. Zip the following files from `paper/`:
   - `paper/main.tex`
   - `paper/references.bib`
   - `paper/figures/fig1_class_distribution.pdf`
   - `paper/figures/fig2_confusion_matrix.pdf`
   - `paper/figures/fig3_risk_coverage.pdf`
2. Go to [https://www.overleaf.com](https://www.overleaf.com) → **New Project → Upload Project** → upload that zip.
3. Click **Recompile** → Download your final IEEE two-column PDF!

---

## Included Reproducibility Files
- `paper/main.tex` — Complete revised IEEEtran manuscript (198-word abstract, zero repeated paragraphs, 5 tables, 3 figures, 28 verified references)
- `paper/references.bib` — 28 genuinely verified BibTeX citations (`[7]`–`[10]` fixed, EfficientNet, INDB 2024, IFCT 2017, MS COCO, CLIP, ICMR-INDIAB 2023, etc.)
- `paper/dataset_manifest.csv` — All 7,750 images with split (`train`/`val`/`test`), class label, SHA-256 hash, and dimensions
- `paper/audit_results.json` — Complete machine-readable audit (splits, duplicates, CIs, confusion matrix, threshold sweep, AURC)
- `paper/nutrition_validation.csv` — 8-dish validation of `nutrition.csv` against the Indian Nutrient Databank (INDB 2024)
- `paper/figures/` — High-resolution vector `.pdf` and 300-DPI `.png` figures (`fig1`, `fig2`, `fig3`)
- `paper/scripts/run_full_audit.py`, `paper/scripts/generate_figures.py`, `paper/scripts/apply_colab_results.py`
