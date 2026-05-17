import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import sys
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import cv2

def apply_clahe(img):
    if img.dtype != np.uint8:
        img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
    else:
        img_uint8 = img
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)
    img_rgb = cv2.cvtColor(equalized, cv2.COLOR_GRAY2RGB)
    return img_rgb.astype(np.float32)

model_path = "model/chest_xray_model.h5"
if not os.path.exists(model_path):
    print("Model not found. Please train first.")
    sys.exit(1)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Loading model...")
model = tf.keras.models.load_model(model_path)
print("Model loaded successfully.\n")

print("Loading test dataset...")
test_datagen = ImageDataGenerator(preprocessing_function=apply_clahe, rescale=1./255)
test_data = test_datagen.flow_from_directory(
    "chest_xray/test",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

print("\nEvaluating model accuracy on all test images...")
loss, accuracy = model.evaluate(test_data)

print("\n" + "=" * 50)
print(f"OVERALL TEST ACCURACY: {accuracy * 100:.2f}%")
print(f"OVERALL TEST LOSS:     {loss:.4f}")
print("=" * 50)

print("\nGenerating Detailed Medical Metrics...")
predictions = model.predict(test_data)
y_pred = (predictions > 0.5).astype(int).reshape(-1)
y_true = test_data.classes

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
print("                 Predicted Normal | Predicted Pneumonia")
print(f"Actual Normal    | {cm[0][0]:<14} | {cm[0][1]}")
print(f"Actual Pneumonia | {cm[1][0]:<14} | {cm[1][1]}")

print("\nClassification Report (Precision, Recall, F1-Score):")
print(classification_report(y_true, y_pred, target_names=['Normal', 'Pneumonia']))

try:
    auc = roc_auc_score(y_true, predictions)
    print(f"ROC-AUC Score: {auc:.4f}")

    print("\nMedical Interpretation:")
    print(f"- False Negatives (Missed Pneumonia): {cm[1][0]} cases. This is the most dangerous error in screening.")
    print(f"- False Positives (False Alarms): {cm[0][1]} cases. These cause unnecessary stress but are safer than false negatives.")
    if auc > 0.90:
        print("- ROC-AUC > 0.90 indicates excellent discriminative ability.")
    elif auc > 0.80:
        print("- ROC-AUC > 0.80 indicates good discriminative ability.")
    else:
        print("- ROC-AUC < 0.80 means the model is struggling to separate classes confidently.")
except Exception as e:
    print(f"Could not calculate ROC-AUC: {e}")
