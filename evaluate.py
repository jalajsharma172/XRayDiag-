import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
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

print("Loading test dataset...")
test_datagen = ImageDataGenerator(rescale=1./255)
test_data = test_datagen.flow_from_directory(
    "chest_xray/test",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

print("\nEvaluating model accuracy on all test images...")
loss, accuracy = model.evaluate(test_data)

print("\n" + "-" * 40)
print(f"OVERALL TEST ACCURACY: {accuracy * 100:.2f}%")
print(f"OVERALL TEST LOSS:     {loss:.4f}")
print("-" * 40)
