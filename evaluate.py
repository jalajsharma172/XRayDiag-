import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import sys
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc
import cv2
import json
import argparse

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

def evaluate_model(model_name):
    model_path = f"model/chest_xray_{model_name}.h5"
    if not os.path.exists(model_path):
        print(f"Model {model_name} not found at {model_path}. Please train first.")
        sys.exit(1)

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    print(f"Loading model {model_name}...")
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

    print(f"\nEvaluating {model_name} accuracy on all test images...")
    loss, accuracy = model.evaluate(test_data)

    print("\n" + "=" * 50)
    print(f"OVERALL TEST ACCURACY: {accuracy * 100:.2f}%")
    print(f"OVERALL TEST LOSS:     {loss:.4f}")
    print("=" * 50)

    print("\nGenerating Detailed Medical Metrics...")
    predictions = model.predict(test_data).ravel()
    y_true = test_data.classes
    
    # Threshold Tuning Evaluation
    precisions, recalls, thresholds = precision_recall_curve(y_true, predictions)
    pr_auc = auc(recalls, precisions)
    
    # Find optimal threshold using F1 score
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    y_pred = (predictions > optimal_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    
    print(f"\nOptimal Classification Threshold: {optimal_threshold:.4f}")
    print("\nConfusion Matrix (at optimal threshold):")
    print("                 Predicted Normal | Predicted Pneumonia")
    print(f"Actual Normal    | {tn:<14} | {fp}")
    print(f"Actual Pneumonia | {fn:<14} | {tp}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Pneumonia']))

    roc_auc = roc_auc_score(y_true, predictions)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score: {pr_auc:.4f}")
    print(f"Sensitivity (Recall): {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")

    print("\nMedical Interpretation:")
    print(f"- False Negatives (Missed Pneumonia): {fn} cases. This is the most dangerous error in screening.")
    print(f"- False Positives (False Alarms): {fp} cases. These cause unnecessary stress but are safer than false negatives.")
    
    if roc_auc > 0.90:
        print("- ROC-AUC > 0.90 indicates excellent discriminative ability.")
    elif roc_auc > 0.80:
        print("- ROC-AUC > 0.80 indicates good discriminative ability.")
    else:
        print("- ROC-AUC < 0.80 means the model is struggling to separate classes confidently.")

    # Save results for comparison
    results = {
        "model": model_name,
        "accuracy": accuracy,
        "loss": loss,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "optimal_threshold": float(optimal_threshold)
    }
    
    os.makedirs("results", exist_ok=True)
    with open(f"results/{model_name}_metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"\nSaved metrics to results/{model_name}_metrics.json")
    
    # Try to load and compare with the other model
    other_model = "densenet121" if model_name == "model" else "model"
    other_path = f"results/{other_model}_metrics.json"
    if os.path.exists(other_path):
        print(f"\n--- MODEL COMPARISON ({other_model} vs {model_name}) ---")
        with open(other_path, "r") as f:
            other_results = json.load(f)
            
        print(f"{'Metric':<20} | {other_model:<15} | {model_name:<15}")
        print("-" * 55)
        for key in ["accuracy", "roc_auc", "pr_auc", "sensitivity", "specificity"]:
            print(f"{key:<20} | {other_results[key]:.4f}          | {results[key]:.4f}")
        for key in ["false_negatives", "false_positives"]:
            print(f"{key:<20} | {other_results[key]:<15} | {results[key]:<15}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate medical AI models.")
    parser.add_argument("--model", type=str, default="densenet121", help="Model name to evaluate (e.g., densenet121 or model)")
    args = parser.parse_args()
    evaluate_model(args.model)
