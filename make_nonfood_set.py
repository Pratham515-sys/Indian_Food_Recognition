import json
import random
import shutil
import sys
from pathlib import Path

ANNOTATIONS_PATH = Path('annotations/instances_val2017.json')
IMAGES_DIR = Path('val2017')
OUTPUT_DIR = Path('external_nonfood/images')
SAMPLE_SIZE = 300
EXCLUDED_SUPERCATEGORIES = {'food', 'kitchen', 'appliance'}
EXCLUDED_CATEGORY_NAMES = {'dining table'}


def main():
    missing_paths = [
        path for path in (ANNOTATIONS_PATH, IMAGES_DIR)
        if not path.exists()
    ]
    if missing_paths:
        for path in missing_paths:
            print(f'ERROR: Required path is missing: {path.as_posix()}')
        return 1

    with ANNOTATIONS_PATH.open(encoding='utf-8') as annotation_file:
        coco = json.load(annotation_file)

    excluded_category_ids = {
        category['id']
        for category in coco.get('categories', [])
        if category.get('supercategory', '').strip().lower() in EXCLUDED_SUPERCATEGORIES
        or category.get('name', '').strip().lower() in EXCLUDED_CATEGORY_NAMES
    }
    images_by_id = {image['id']: image for image in coco.get('images', [])}
    annotated_image_ids = set()
    excluded_image_ids = set()

    for annotation in coco.get('annotations', []):
        image_id = annotation.get('image_id')
        annotated_image_ids.add(image_id)
        if annotation.get('category_id') in excluded_category_ids:
            excluded_image_ids.add(image_id)

    candidate_ids = sorted(
        image_id
        for image_id in annotated_image_ids - excluded_image_ids
        if image_id in images_by_id
        and (IMAGES_DIR / images_by_id[image_id]['file_name']).is_file()
    )
    print(f'Candidate images: {len(candidate_ids)}')
    if len(candidate_ids) < SAMPLE_SIZE:
        print(
            f'ERROR: Need {SAMPLE_SIZE} candidate images to sample, '
            f'but found {len(candidate_ids)}.'
        )
        return 1

    random.seed(0)
    selected_ids = random.sample(candidate_ids, SAMPLE_SIZE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for image_id in selected_ids:
        file_name = images_by_id[image_id]['file_name']
        shutil.copy2(IMAGES_DIR / file_name, OUTPUT_DIR / file_name)
        copied += 1

    print(f'Copied {copied} images')
    return 0


if __name__ == '__main__':
    sys.exit(main())
