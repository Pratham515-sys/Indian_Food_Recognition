import csv
import json
import os
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import f1_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator

EXPECTED_TEST_IMAGES = 535
BATCH_SIZE = 64
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0
OTHER_CLASS_NAME = 'other'
THRESHOLDS = np.round(np.arange(0.50, 0.951, 0.05), 2)
FINE_THRESHOLDS = np.linspace(0.0, 1.0, 101)
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def macro_f1_score(y_true, y_pred, labels):
    return f1_score(
        y_true,
        y_pred,
        labels=labels,
        average='macro',
        zero_division=0,
    )


def bootstrap_metric_intervals(y_true, y_pred, labels):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    accuracy_samples = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    macro_f1_samples = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    indices = np.arange(len(y_true))

    samples = rng.integers(
        0, len(indices), size=(BOOTSTRAP_RESAMPLES, len(indices))
    )
    sample_true = y_true[samples]
    sample_pred = y_pred[samples]
    class_count = len(labels)
    offsets = np.arange(BOOTSTRAP_RESAMPLES, dtype=np.int64)[:, None] * class_count**2
    encoded = offsets + sample_true * class_count + sample_pred
    matrices = np.bincount(
        encoded.ravel(), minlength=BOOTSTRAP_RESAMPLES * class_count**2
    ).reshape(BOOTSTRAP_RESAMPLES, class_count, class_count)

    accuracy_samples[:] = np.mean(sample_true == sample_pred, axis=1)
    true_positives = np.diagonal(matrices, axis1=1, axis2=2)
    denominators = matrices.sum(axis=1) + matrices.sum(axis=2)
    class_f1 = np.divide(
        2.0 * true_positives,
        denominators,
        out=np.zeros_like(true_positives, dtype=np.float64),
        where=denominators != 0,
    )
    macro_f1_samples[:] = class_f1.mean(axis=1)

    accuracy_ci = np.percentile(accuracy_samples, [2.5, 97.5])
    macro_f1_ci = np.percentile(macro_f1_samples, [2.5, 97.5])
    return accuracy_ci, macro_f1_ci


def load_external_images(directory):
    root = Path(directory)
    if not root.is_dir():
        return np.empty((0, 224, 224, 3), dtype=np.float32), []

    image_paths = sorted(
        path for path in root.rglob('*')
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    images = []
    readable_paths = []
    for path in image_paths:
        try:
            with Image.open(path) as image:
                # Match the test generator's nearest-neighbor resize and 1/255 scaling.
                image = image.convert('RGB').resize(
                    (224, 224), resample=Image.Resampling.NEAREST
                )
                images.append(np.asarray(image, dtype=np.float32) / 255.0)
                readable_paths.append(path)
        except (OSError, ValueError):
            print(f"Skipping unreadable external image: {path}")

    if not images:
        return np.empty((0, 224, 224, 3), dtype=np.float32), readable_paths
    return np.stack(images), readable_paths


def evaluate_at_thresholds(conf, pred, y_true, thresholds):
    rows = []
    for tau in thresholds:
        covered = conf >= tau
        covered_count = int(np.count_nonzero(covered))
        coverage = covered_count / len(y_true)
        selective_accuracy = (
            float(np.mean(pred[covered] == y_true[covered]))
            if covered_count else np.nan
        )
        rows.append((float(tau), coverage, selective_accuracy))
    return rows


def save_risk_coverage_plot(rows, filename):
    width, height = 1600, 1200
    left, top, right, bottom = 190, 130, 90, 180
    plot_width = width - left - right
    plot_height = height - top - bottom
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype('arial.ttf', 24)
        title_font = ImageFont.truetype('arial.ttf', 34)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    draw.text((left, 35), 'Risk-Coverage Curve', fill='black', font=title_font)
    x0, y0 = left, top + plot_height
    x1, y1 = left + plot_width, top
    for tick in np.linspace(0.0, 1.0, 5):
        x = left + int(tick * plot_width)
        y = top + plot_height - int(tick * plot_height)
        draw.line((x, top, x, y0), fill='#dddddd', width=2)
        draw.line((left, y, x1, y), fill='#dddddd', width=2)
        draw.text((x - 18, y0 + 18), f'{tick:.2f}', fill='black', font=font)
        draw.text((left - 75, y - 14), f'{tick:.2f}', fill='black', font=font)
    draw.line((left, top, left, y0), fill='black', width=3)
    draw.line((left, y0, x1, y0), fill='black', width=3)
    draw.text((left + plot_width // 2 - 70, height - 70), 'Coverage', fill='black', font=font)
    y_label = Image.new('RGBA', (180, 40), (255, 255, 255, 0))
    ImageDraw.Draw(y_label).text((0, 0), 'Risk (1 - selective accuracy)', fill='black', font=font)
    y_label = y_label.rotate(90, expand=True)
    image.paste(y_label, (20, top + (plot_height - y_label.height) // 2), y_label)

    valid_points = [
        (coverage, 1.0 - selective_accuracy)
        for _, coverage, selective_accuracy in rows
        if np.isfinite(selective_accuracy)
    ]
    valid_points.sort(key=lambda point: point[0])
    pixels = [
        (
            left + int(coverage * plot_width),
            top + plot_height - int(risk * plot_height),
        )
        for coverage, risk in valid_points
    ]
    if len(pixels) > 1:
        draw.line(pixels, fill='#1769aa', width=5, joint='curve')
    for x, y in pixels:
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill='#1769aa')
    image.save(filename, dpi=(300, 300))


print('Loading model...')
model = tf.keras.models.load_model('model/food_model.keras')
with open('model/class_indices.json', encoding='utf-8') as class_file:
    class_indices = json.load(class_file)
class_names = [
    name for name, index in sorted(class_indices.items(), key=lambda item: item[1])
]
labels = np.arange(len(class_names))
other_index = class_indices[OTHER_CLASS_NAME]
print('Model loaded successfully')

print('Loading test images...')
test_data = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
    'dataset/test',
    target_size=(224, 224),
    batch_size=BATCH_SIZE,
    shuffle=False,
)
assert test_data.samples == EXPECTED_TEST_IMAGES, (
    f'Expected {EXPECTED_TEST_IMAGES} test images, found {test_data.samples}'
)
probs = model.predict(test_data, steps=len(test_data), verbose=1)
y_true = test_data.classes
assert len(y_true) == len(probs) == EXPECTED_TEST_IMAGES, (
    f'Expected {EXPECTED_TEST_IMAGES} test labels and probabilities, '
    f'got {len(y_true)} labels and {len(probs)} probabilities'
)
conf = probs.max(axis=1)
pred = probs.argmax(axis=1)

accuracy = float(np.mean(y_true == pred))
macro_f1 = macro_f1_score(y_true, pred, labels)
accuracy_ci, macro_f1_ci = bootstrap_metric_intervals(y_true, pred, labels)
print(f'Test accuracy: {accuracy:.4f} (95% bootstrap CI: {accuracy_ci[0]:.4f}, {accuracy_ci[1]:.4f})')
print(f'Macro-F1: {macro_f1:.4f} (95% bootstrap CI: {macro_f1_ci[0]:.4f}, {macro_f1_ci[1]:.4f})')

external_images, external_paths = load_external_images('external_nonfood')
external_count = len(external_paths)
print(f'External non-food images: {external_count}')
if external_count:
    external_probs = model.predict(external_images, batch_size=BATCH_SIZE, verbose=1)
    external_conf = external_probs.max(axis=1)
    external_pred = external_probs.argmax(axis=1)
    predicted_other_fraction = float(np.mean(external_pred == other_index))
    print(f'Fraction predicted as other (any confidence): {predicted_other_fraction:.6f}')
else:
    external_conf = np.empty(0, dtype=np.float32)
    external_pred = np.empty(0, dtype=np.int64)
    print('Fraction predicted as other (any confidence): N/A (no external images)')

sweep_rows = evaluate_at_thresholds(conf, pred, y_true, THRESHOLDS)
fine_rows = evaluate_at_thresholds(conf, pred, y_true, FINE_THRESHOLDS)

csv_path = 'threshold_sweep.csv'
with open(csv_path, 'w', newline='', encoding='utf-8') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(['threshold', 'coverage', 'selective_accuracy', 'false_accept_rate'])
    for tau, coverage, selective_accuracy in sweep_rows:
        if external_count:
            false_accept_rate = float(np.mean(
                (external_pred != other_index) & (external_conf >= tau)
            ))
            false_accept_text = f'{false_accept_rate:.6f}'
        else:
            false_accept_text = ''
        writer.writerow([
            f'{tau:.2f}',
            f'{coverage:.6f}',
            '' if not np.isfinite(selective_accuracy) else f'{selective_accuracy:.6f}',
            false_accept_text,
        ])

print('\nThreshold sweep:')
print('threshold,coverage,selective_accuracy,false_accept_rate')
for tau, coverage, selective_accuracy in sweep_rows:
    if external_count:
        false_accept_rate = float(np.mean(
            (external_pred != other_index) & (external_conf >= tau)
        ))
        false_accept_text = f'{false_accept_rate:.6f}'
    else:
        false_accept_text = 'N/A'
    selective_accuracy_text = (
        f'{selective_accuracy:.6f}' if np.isfinite(selective_accuracy) else 'N/A'
    )
    print(f'{tau:.2f},{coverage:.6f},{selective_accuracy_text},{false_accept_text}')

save_risk_coverage_plot(fine_rows, 'fig3_risk_coverage.png')
print(f'Wrote {csv_path}')
print('Wrote fig3_risk_coverage.png (300 dpi)')
