import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['PYTHONHASHSEED'] = '0'

import csv
import random
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import EfficientNetB3, MobileNetV2, ResNet50
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image

SEED = 0
IMG_SIZE = 224
BATCH_SIZE = 32
VAL_SPLIT = 0.1
PHASE1_EPOCHS = 25
PHASE2_EPOCHS = 30
TEST_IMAGE_COUNT = 535
RESULTS_PATH = Path('baselines_results.csv')

# Do not let inference or training silently use an accelerator.
try:
    tf.config.set_visible_devices([], 'GPU')
except RuntimeError as error:
    raise RuntimeError('TensorFlow initialized devices before CPU-only setup') from error

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

print(f'Image size: {IMG_SIZE}x{IMG_SIZE}; batch size: {BATCH_SIZE}')
print('Validation: 10% split from dataset/train, matching model/train.py')
print('EfficientNetB3 input is set to 224x224 to match MobileNetV2 (its common default is 300x300).')


def make_generators(preprocess_function):
    train_generator = ImageDataGenerator(
        preprocessing_function=preprocess_function,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        width_shift_range=0.1,
        height_shift_range=0.1,
        fill_mode='nearest',
        validation_split=VAL_SPLIT,
    )
    validation_generator = ImageDataGenerator(
        preprocessing_function=preprocess_function,
        validation_split=VAL_SPLIT,
    )
    train_data = train_generator.flow_from_directory(
        'dataset/train',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=True,
        subset='training',
        seed=SEED,
    )
    val_data = validation_generator.flow_from_directory(
        'dataset/train',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=False,
        subset='validation',
        seed=SEED,
    )
    return train_data, val_data


def make_model(base_constructor, model_name, num_classes):
    base = base_constructor(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = False
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base.input, outputs=output, name=f'{model_name}_classifier')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return base, model


def train_baseline(model_name, base_constructor, preprocess_function, model_path):
    print(f'\n===== Training {model_name} =====')
    tf.keras.utils.set_random_seed(SEED)
    train_data, val_data = make_generators(preprocess_function)
    if train_data.num_classes != 17:
        raise AssertionError(f'Expected 17 classes, got {train_data.num_classes}')
    if train_data.class_indices != val_data.class_indices:
        raise AssertionError('Training and validation class mappings differ')

    classes = np.unique(train_data.classes)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=train_data.classes,
    )
    class_weight_dict = dict(enumerate(class_weights))
    base, model = make_model(base_constructor, model_name, train_data.num_classes)

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(model_path),
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1,
    )
    print(f'{model_name} Phase 1: training top layers for up to {PHASE1_EPOCHS} epochs')
    history1 = model.fit(
        train_data,
        validation_data=val_data,
        epochs=PHASE1_EPOCHS,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=5,
                restore_best_weights=True,
                monitor='val_accuracy',
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=3,
                factor=0.5,
                min_lr=1e-6,
                verbose=1,
            ),
            checkpoint,
        ],
        class_weight=class_weight_dict,
    )
    print(f'{model_name} best Phase 1 val_accuracy: {max(history1.history["val_accuracy"]) * 100:.2f}%')

    print(f'{model_name} Phase 2: fine-tuning last 20 base layers for up to {PHASE2_EPOCHS} epochs')
    for layer in base.layers[-20:]:
        layer.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    history2 = model.fit(
        train_data,
        validation_data=val_data,
        epochs=PHASE2_EPOCHS,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=7,
                restore_best_weights=True,
                monitor='val_accuracy',
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=4,
                factor=0.5,
                min_lr=1e-7,
                verbose=1,
            ),
            checkpoint,
        ],
        class_weight=class_weight_dict,
    )
    print(f'{model_name} best Phase 2 val_accuracy: {max(history2.history["val_accuracy"]) * 100:.2f}%')
    del train_data, val_data, base, model
    return tf.keras.models.load_model(model_path)


def evaluate_and_measure(model_name, model, preprocess_function):
    test_generator = ImageDataGenerator(preprocessing_function=preprocess_function)
    test_data = test_generator.flow_from_directory(
        'dataset/test',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    assert test_data.samples == TEST_IMAGE_COUNT, (
        f'Expected {TEST_IMAGE_COUNT} test images, found {test_data.samples}'
    )
    probabilities = model.predict(test_data, steps=len(test_data), verbose=1)
    y_true = test_data.classes
    y_pred = np.argmax(probabilities, axis=1)
    assert len(y_true) == len(y_pred) == TEST_IMAGE_COUNT, (
        f'Expected {TEST_IMAGE_COUNT} true labels and predictions; '
        f'got {len(y_true)} and {len(y_pred)}'
    )
    test_accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=np.arange(17), average='macro', zero_division=0))
    params = int(model.count_params())

    sample = test_data[0][0][:1]
    with tf.device('/CPU:0'):
        for _ in range(10):
            model(sample, training=False).numpy()
        start = time.perf_counter()
        for _ in range(100):
            model(sample, training=False).numpy()
        latency_ms = (time.perf_counter() - start) * 1000 / 100

    print(f'{model_name} test accuracy: {test_accuracy:.6f}')
    print(f'{model_name} macro-F1: {macro_f1:.6f}')
    print(f'{model_name} parameters: {params}')
    print(f'{model_name} CPU latency: {latency_ms:.4f} ms/image (10 warmups, 100 runs)')
    return {
        'model': model_name,
        'test_accuracy': test_accuracy,
        'macro_f1': macro_f1,
        'params': params,
        'cpu_latency_ms': latency_ms,
    }


required_models = [
    Path('model/resnet50_imagenet_baseline.keras'),
    Path('model/efficientnetb3_imagenet_baseline.keras'),
]
for path in required_models:
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite existing baseline model: {path}')
if RESULTS_PATH.exists():
    raise FileExistsError(f'Refusing to overwrite existing results file: {RESULTS_PATH}')

results = []

resnet_model = train_baseline(
    'ResNet50',
    ResNet50,
    resnet_preprocess,
    required_models[0],
)
results.append(evaluate_and_measure('ResNet50', resnet_model, resnet_preprocess))
del resnet_model
tf.keras.backend.clear_session()

# EfficientNet applications include their own input rescaling layer. Its
# preprocess_input is intentionally a pass-through and expects 0-255 pixels.
efficientnet_model = train_baseline(
    'EfficientNetB3',
    EfficientNetB3,
    efficientnet_preprocess,
    required_models[1],
)
results.append(evaluate_and_measure('EfficientNetB3', efficientnet_model, efficientnet_preprocess))
del efficientnet_model
tf.keras.backend.clear_session()

print('\n===== Evaluating existing MobileNetV2 =====')
mobilenet_model = tf.keras.models.load_model('model/food_model.keras')
results.append(evaluate_and_measure('MobileNetV2', mobilenet_model, lambda images: images / 255.0))
del mobilenet_model

with RESULTS_PATH.open('w', newline='', encoding='utf-8') as results_file:
    writer = csv.DictWriter(
        results_file,
        fieldnames=['model', 'test_accuracy', 'macro_f1', 'params', 'cpu_latency_ms'],
    )
    writer.writeheader()
    writer.writerows(results)
print(f'Wrote {RESULTS_PATH}')
