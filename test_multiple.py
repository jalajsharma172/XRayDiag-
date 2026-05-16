import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os
import sys

model_path = "model/chest_xray_model.h5"
if not os.path.exists(model_path):
    print("Model not found. Please train first.")
    sys.exit(1)

# Suppress verbose TF logging for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Loading model...")
model = tf.keras.models.load_model(model_path)
print("Model loaded successfully.\n")

test_images = [
    r"chest_xray\test\NORMAL\IM-0001-0001.jpeg",
    r"chest_xray\test\NORMAL\NORMAL2-IM-0007-0001.jpeg",
    r"chest_xray\test\PNEUMONIA\person100_bacteria_475.jpeg",
    r"chest_xray\test\PNEUMONIA\person1_virus_11.jpeg"
]

print("-" * 65)
print(f"{'IMAGE NAME':<30} | {'PREDICTION':<10} | {'PROB (Pneumonia)':<15}")
print("-" * 65)

for img_path in test_images:
    if not os.path.exists(img_path):
        print(f"Skipping {os.path.basename(img_path)} (not found)")
        continue
    
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # verbose=0 hides the progress bar for each single prediction
    prediction = model.predict(img_array, verbose=0)
    score = prediction[0][0]
    
    label = "PNEUMONIA" if score > 0.5 else "NORMAL"
    print(f"{os.path.basename(img_path):<30} | {label:<10} | {score:.4f}")

print("-" * 65)
