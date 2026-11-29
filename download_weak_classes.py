from icrawler.builtin import BingImageCrawler
import os, shutil

# Classes with low image counts - target 400 each
targets = {
    "samosa": ("indian samosa snack", "samosa chutney", "samosa plate"),
    "pakode": ("pakode indian snack", "pakora indian food", "vegetable pakora"),
    "dhokla": ("dhokla gujarati food", "dhokla snack", "steamed dhokla"),
    "paani_puri": ("paani puri street food", "golgappa pani puri", "puchka indian food"),
    "masala_dosa": ("masala dosa south indian", "dosa sambar", "crispy dosa"),
    "pav_bhaji": ("pav bhaji mumbai", "pav bhaji street food", "pav bhaji plate"),
    "jalebi": ("jalebi indian sweet", "jalebi dessert", "crispy jalebi"),
}

images_per_query = 80

for cls, queries in targets.items():
    final_dir = f"dataset/train/{cls}"
    os.makedirs(final_dir, exist_ok=True)
    existing = len([f for f in os.listdir(final_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))])
    counter = existing + 1
    print(f"\n--- {cls}: currently {existing} images ---")

    for query in queries:
        temp_dir = f"tmp_{cls}_{query.replace(' ','_')}"
        os.makedirs(temp_dir, exist_ok=True)
        print(f"  Downloading: {query}")
        try:
            crawler = BingImageCrawler(storage={"root_dir": temp_dir})
            crawler.crawl(keyword=query, max_num=images_per_query)
        except Exception as e:
            print(f"  Error: {e}")

        for fname in os.listdir(temp_dir):
            if fname.lower().endswith(('.jpg','.jpeg','.png')):
                src = os.path.join(temp_dir, fname)
                dst = os.path.join(final_dir, f"{counter:06d}.jpg")
                shutil.move(src, dst)
                counter += 1
        shutil.rmtree(temp_dir, ignore_errors=True)
        print(f"  Total {cls} now: {counter - 1}")

    print(f"✅ {cls}: {existing} → {counter - 1} images")

print("\n✅ All downloads complete!")
