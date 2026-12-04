import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import json

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

EXPECTED_TEST_IMAGES = 535

print("Loading model...")
model = tf.keras.models.load_model('model/food_model.keras')
print("Model loaded successfully")

with open('model/class_indices.json') as f:
    class_indices = json.load(f)
idx_to_class = {v: k for k, v in class_indices.items()}
class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
print("Classes:", class_names)

test_gen = ImageDataGenerator(rescale=1. / 255)
test_data = test_gen.flow_from_directory(
    'dataset/test',
    target_size=(224, 224),
    batch_size=32,
    shuffle=False,
)
print("Test samples:", test_data.samples)
assert test_data.samples == EXPECTED_TEST_IMAGES, (
    f"Expected {EXPECTED_TEST_IMAGES} test images, found {test_data.samples}"
)

print("Running predictions...")
predictions = model.predict(test_data, steps=len(test_data), verbose=1)
y_pred = np.argmax(predictions, axis=1)
y_true = test_data.classes

assert len(y_true) == len(y_pred) == EXPECTED_TEST_IMAGES, (
    f"Expected {EXPECTED_TEST_IMAGES} labels and predictions, "
    f"got {len(y_true)} labels and {len(y_pred)} predictions"
)

accuracy = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
assert cm.sum() == EXPECTED_TEST_IMAGES, (
    f"Expected confusion matrix sum {EXPECTED_TEST_IMAGES}, got {cm.sum()}"
)
report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    digits=2,
    zero_division=0,
)

print(f"\nTEST ACCURACY: {accuracy * 100:.2f}%")
print(f"MACRO-F1: {macro_f1:.2f}")
print("\nCONFUSION MATRIX:")
print(cm)
print("\nCLASSIFICATION REPORT:")
print(report)

# Render the matrix directly with Pillow so plotting does not require extra packages.
cell_size = 64
left_margin = 240
top_margin = 200
right_margin = 40
bottom_margin = 240
canvas_size = (
    left_margin + len(class_names) * cell_size + right_margin,
    top_margin + len(class_names) * cell_size + bottom_margin,
)
figure = Image.new('RGB', canvas_size, 'white')
draw = ImageDraw.Draw(figure)
try:
    font = ImageFont.truetype('arial.ttf', 17)
    title_font = ImageFont.truetype('arial.ttf', 26)
except OSError:
    font = ImageFont.load_default()
    title_font = font

draw.text((left_margin, 24), 'Confusion Matrix', fill='black', font=title_font)
max_count = max(int(cm.max()), 1)
for row in range(len(class_names)):
    for col in range(len(class_names)):
        value = int(cm[row, col])
        intensity = int(255 - (value / max_count) * 190)
        color = (intensity, min(255, intensity + 20), 255)
        x0 = left_margin + col * cell_size
        y0 = top_margin + row * cell_size
        draw.rectangle((x0, y0, x0 + cell_size, y0 + cell_size), fill=color, outline='white')
        text = str(value)
        bounds = draw.textbbox((0, 0), text, font=font)
        text_x = x0 + (cell_size - (bounds[2] - bounds[0])) / 2
        text_y = y0 + (cell_size - (bounds[3] - bounds[1])) / 2
        draw.text((text_x, text_y), text, fill='black', font=font)

for row, label in enumerate(class_names):
    y = top_margin + row * cell_size + (cell_size - 18) / 2
    draw.text((8, y), label, fill='black', font=font)
for col, label in enumerate(class_names):
    label_image = Image.new('RGBA', (220, 28), (255, 255, 255, 0))
    ImageDraw.Draw(label_image).text((0, 0), label, fill='black', font=font)
    label_image = label_image.rotate(45, expand=True)
    x = left_margin + col * cell_size + (cell_size - label_image.width) // 2
    figure.paste(label_image, (x, top_margin + len(class_names) * cell_size + 8), label_image)

draw.text((left_margin + 180, canvas_size[1] - 35), 'Predicted label', fill='black', font=font)
figure.save('fig2.png', dpi=(300, 300))

os.makedirs('evaluation', exist_ok=True)
np.savetxt(
    'evaluation/confusion_matrix.csv',
    cm,
    fmt='%d',
    delimiter=',',
    header=','.join(class_names),
    comments='',
)
with open('evaluation/classification_report.txt', 'w') as f:
    f.write(f"Test accuracy: {accuracy * 100:.2f}% ({len(y_true)} images)\n")
    f.write(f"Macro-F1: {macro_f1:.2f}\n\n")
    f.write(report)
print("Saved fig2.png, evaluation/confusion_matrix.csv, and evaluation/classification_report.txt")
