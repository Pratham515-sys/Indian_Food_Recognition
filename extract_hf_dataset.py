from datasets import load_dataset
import os

# Change this to the HF dataset you want
DATASET_NAME = "food101"

# Where to save the extracted data.
# Kept separate from "dataset" so it never overwrites the project's train/test split.
OUTPUT_DIR = "hf_dataset"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Downloading dataset...")
dataset = load_dataset(DATASET_NAME)

print("Saving images...")
for split in dataset:
    split_dir = os.path.join(OUTPUT_DIR, split)
    os.makedirs(split_dir, exist_ok=True)
    label_names = dataset[split].features["label"]
    for i, item in enumerate(dataset[split]):
        image = item["image"].convert("RGB")
        label = label_names.int2str(item["label"])

        label_dir = os.path.join(split_dir, label)
        os.makedirs(label_dir, exist_ok=True)

        image.save(os.path.join(label_dir, f"{i}.jpg"))

print("✅ Dataset extraction complete!")
