import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = 300  # EfficientNetB3 requires 300x300
BATCH_SIZE = 32

from tensorflow.keras.applications.efficientnet import preprocess_input

train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,
    fill_mode="nearest"
)
val_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_data = train_gen.flow_from_directory(
    "dataset/train", target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=True
)
val_data = val_gen.flow_from_directory(
    "dataset/test", target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=False
)

print(f"Train: {train_data.samples}, Val: {val_data.samples}")

class_weights = compute_class_weight("balanced", classes=np.unique(train_data.classes), y=train_data.classes)
class_weight_dict = dict(enumerate(class_weights))

base = EfficientNetB3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False

x = base.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(train_data.num_classes, activation="softmax")(x)

model = Model(inputs=base.input, outputs=output)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

# Delete old model to force fresh training
if os.path.exists("model/efficientnetb3_model.keras"):
    os.remove("model/efficientnetb3_model.keras")
    print("Deleted old model, training fresh...")

checkpoint = ModelCheckpoint("model/efficientnetb3_model.keras", save_best_only=True, monitor="val_accuracy", verbose=1)

# Phase 1
print("\nPhase 1: Training top layers...")
h1 = model.fit(
    train_data, validation_data=val_data, epochs=25,
    callbacks=[
        EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy", verbose=1),
        ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-6, verbose=1),
        checkpoint
    ],
    class_weight=class_weight_dict
)
print(f"Best Phase 1 val_accuracy: {max(h1.history['val_accuracy'])*100:.2f}%")

# Phase 2
print("\nPhase 2: Fine-tuning last 20 layers...")
for layer in base.layers[-20:]:
    layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(
    train_data, validation_data=val_data, epochs=30,
    callbacks=[
        EarlyStopping(patience=7, restore_best_weights=True, monitor="val_accuracy", verbose=1),
        ReduceLROnPlateau(patience=4, factor=0.5, min_lr=1e-7, verbose=1),
        checkpoint
    ],
    class_weight=class_weight_dict
)
print(f"Best Phase 2 val_accuracy: {max(h2.history['val_accuracy'])*100:.2f}%")

# Evaluate
test_gen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_data = test_gen.flow_from_directory("dataset/test", target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE)
loss, acc = model.evaluate(test_data)
print(f"\n✅ EfficientNetB3 Test Accuracy: {acc*100:.2f}%")

with open("results_efficientnetb3.txt", "w") as f:
    f.write(f"EfficientNetB3 Test Accuracy: {acc*100:.2f}%\n")
print("✅ Result saved to results_efficientnetb3.txt")
