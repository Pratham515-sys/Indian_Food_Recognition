import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
from sklearn.metrics import confusion_matrix, classification_report

print("Loading model...")
model = tf.keras.models.load_model('model/food_model.keras')
print("Model loaded successfully")

with open('model/class_indices.json') as f:
    class_indices = json.load(f)
idx_to_class = {v: k for k, v in class_indices.items()}
class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
print("Classes:", class_names)

test_gen = ImageDataGenerator(rescale=1./255)
test_data = test_gen.flow_from_directory('dataset/test', target_size=(224,224), batch_size=32, shuffle=False)
print("Test samples:", test_data.samples)

print("Running predictions...")
preds = model.predict(test_data, verbose=1)
pred_classes = np.argmax(preds, axis=1)
true_classes = test_data.classes

accuracy = float(np.mean(pred_classes == true_classes))
print(f"\nTEST ACCURACY: {accuracy*100:.2f}%")

cm = confusion_matrix(true_classes, pred_classes)
report = classification_report(true_classes, pred_classes, target_names=class_names, digits=4)
print("\nCONFUSION MATRIX:")
print(cm)
print("\nCLASSIFICATION REPORT:")
print(report)

# Save results so they can be reused (tables/figures) without re-running
os.makedirs('evaluation', exist_ok=True)
np.savetxt('evaluation/confusion_matrix.csv', cm, fmt='%d', delimiter=',',
           header=','.join(class_names), comments='')
with open('evaluation/classification_report.txt', 'w') as f:
    f.write(f"Test accuracy: {accuracy*100:.2f}% ({test_data.samples} images)\n\n")
    f.write(report)
print("Saved evaluation/confusion_matrix.csv and evaluation/classification_report.txt")
