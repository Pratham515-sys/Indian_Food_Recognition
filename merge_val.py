import shutil, os, glob

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
val_dir = os.path.join(BASE_DIR, "dataset", "validation")
train_dir = os.path.join(BASE_DIR, "dataset", "train")

for cls in os.listdir(val_dir):
    src_folder = os.path.join(val_dir, cls)
    dst_folder = os.path.join(train_dir, cls)
    os.makedirs(dst_folder, exist_ok=True)
    files = glob.glob(os.path.join(src_folder, "*"))
    copied = 0
    for f in files:
        if os.path.isfile(f):
            shutil.copy2(f, dst_folder)
            copied += 1
    print(f"{cls}: copied {copied}, train now {len(os.listdir(dst_folder))}")

print("Done")
