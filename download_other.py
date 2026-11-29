from icrawler.builtin import BingImageCrawler
import os
import shutil

final_dir = "dataset/train/other"
os.makedirs(final_dir, exist_ok=True)

queries = [
    "mobile phone", "laptop computer", "car vehicle", "dog animal",
    "cat animal", "pizza food", "burger food", "pasta food",
    "sushi food", "fried chicken", "hot dog food", "sandwich food",
    "book object", "chair furniture", "table furniture", "shoes clothing",
    "flower nature", "tree nature", "building architecture", "football sport",
    "basketball sport", "keyboard computer", "television screen", "bicycle vehicle",
    "airplane vehicle", "train vehicle"
]

images_per_query = 50

# get current max file number in final_dir
existing = [f for f in os.listdir(final_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
counter = len(existing) + 1

for query in queries:
    temp_dir = f"tmp_other_{query.replace(' ', '_')}"
    os.makedirs(temp_dir, exist_ok=True)

    print(f"Downloading: {query}")
    crawler = BingImageCrawler(storage={"root_dir": temp_dir})
    crawler.crawl(keyword=query, max_num=images_per_query)

    # move all downloaded images to final_dir with new unique names
    for fname in os.listdir(temp_dir):
        if fname.endswith(('.jpg', '.jpeg', '.png')):
            src = os.path.join(temp_dir, fname)
            dst = os.path.join(final_dir, f"{counter:06d}.jpg")
            shutil.move(src, dst)
            counter += 1

    # remove temp folder
    shutil.rmtree(temp_dir, ignore_errors=True)
    print(f"  Done — total other images now: {counter - 1}")

print(f"\nFinished! Total other class images: {counter - 1}")
