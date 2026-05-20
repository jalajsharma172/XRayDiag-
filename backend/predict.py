import os
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import io
import uuid
from backend.gradcam import generate_gradcam

def apply_clahe(img_array):
    img_uint8 = np.clip(img_array, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)
    return cv2.cvtColor(equalized, cv2.COLOR_GRAY2RGB)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Switched back to the MobileNet model temporarily while DenseNet121 trains
MODEL_PATH = os.path.join(BASE_DIR, "model", "chest_xray_model.h5")

print(f"Loading model from {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

IMG_SIZE = 224

def predict_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_resized = image.resize((IMG_SIZE, IMG_SIZE))
    
    img_array_raw = np.array(image_resized)
    img_array_clahe = apply_clahe(img_array_raw)
    
    img_array = img_array_clahe / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        prediction = model.predict(img_array, verbose=0)[0][0]
    
    label = "PNEUMONIA" if prediction > 0.5 else "NORMAL"
    confidence = float(prediction) if prediction > 0.5 else float(1 - prediction)
    
    # Save the original image for side-by-side view
    original_filename = f"orig_{uuid.uuid4().hex}.jpg"
    original_path = os.path.join(BASE_DIR, "static", original_filename)
    image.save(original_path)
    original_url = f"http://127.0.0.1:8000/static/{original_filename}"

    heatmap_filename = f"heatmap_{uuid.uuid4().hex}.jpg"
    heatmap_path = os.path.join(BASE_DIR, "static", heatmap_filename)
    
    clahe_image = Image.fromarray(img_array_clahe)
    generate_gradcam(model, img_array, clahe_image, heatmap_path)
    
    heatmap_url = f"http://127.0.0.1:8000/static/{heatmap_filename}"
    
    conf_pct = confidence * 100
    
    # Generate Explanation Text and Priority
    if label == "PNEUMONIA":
        if conf_pct >= 90:
            priority = "High Priority"
            explanation = "High confidence of abnormal opacity detected. Immediate clinical review recommended."
        elif conf_pct >= 75:
            priority = "Medium Priority"
            explanation = "Moderate signs of pneumonia patterns detected. Clinical correlation required."
        else:
            priority = "Low Priority"
            explanation = "Low confidence prediction. Heatmap may highlight ambiguous regions. Manual review needed."
    else:
        priority = "Low Priority"
        if conf_pct >= 90:
            explanation = "No significant abnormal opacities detected. Normal lung patterns observed."
        else:
            explanation = "Predicted normal, but with lower confidence. Verify with clinical findings."
    
    return {
        "prediction": label,
        "confidence": confidence,
        "priority": priority,
        "explanation": explanation,
        "heatmap": heatmap_url,
        "original_image": original_url
    }
