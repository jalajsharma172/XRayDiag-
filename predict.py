import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import sys
import os

model_path = "model/chest_xray_model.h5"

if not os.path.exists(model_path):
    print(f"Error: Model file '{model_path}' not found. Please train the model first.")
    sys.exit(1)

model = tf.keras.models.load_model(model_path)

# Use image from arguments if provided, else look for sample.jpg
image_path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"

if not os.path.exists(image_path):
    print(f"Error: Image file '{image_path}' not found.")
    sys.exit(1)

img = image.load_img(
    image_path,
    target_size=(224, 224)
)

img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

if prediction[0][0] > 0.5:
    print(f"Prediction for {image_path}: PNEUMONIA ({prediction[0][0]:.4f})")
else:
    print(f"Prediction for {image_path}: NORMAL ({prediction[0][0]:.4f})")
