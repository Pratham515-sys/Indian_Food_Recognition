# Legacy Exploratory Baseline Scripts (Not Used in the Paper)

The scripts and text summaries in this folder (`train_resnet50.py`, `train_efficientnet.py`, `train_inceptionv3.py`, and `results_*.txt`) are **archived early exploratory runs** from before the paper's reproducible evaluation protocol was finalized.

## Why these runs are excluded from Table II of the paper
1. **Test-set checkpointing leakage:** Each script passed `dataset/test` directly as `validation_data` to `ModelCheckpoint` and `EarlyStopping`, inflating test accuracy (ResNet50 `86.92%`, EfficientNetB3 `90.65%`, InceptionV3 `87.66%`).
2. **Non-uniform input resolutions:** The scripts used different image sizes (`224×224` for ResNet50, `300×300` for EfficientNetB3, `299×299` for InceptionV3), confounding architectural comparison with input resolution.

## Clean paper baselines (Table II)
All numbers reported in **Table II** of the paper come strictly from zero-test-leakage runs on the exact `6,502 train / 713 val / 535 test` split (`paper/dataset_manifest.csv`) at standardized `224×224` resolution:
- **MobileNetV2 (85.79%):** `model/train.py` (`10%` validation held out from `dataset/train`)
- **ResNet50 (84.67%), EfficientNetB3 (85.79%), and 3 auxiliary MobileNetV2 seeds:** `paper/scripts/train_local_cpu_all.py`
- **InceptionV3 (81.68%):** `paper/scripts/train_inceptionv3_baseline.py`
- **Archived training & latency logs:** `paper/baseline_training_logs.txt` and `paper/baselines_cpu_summary.csv`
