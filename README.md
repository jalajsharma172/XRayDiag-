# AI-Assisted Chest X-Ray Triage System

An AI-powered medical imaging system designed to assist radiology workflows by detecting pneumonia-related abnormalities in Chest X-Ray scans using deep learning.

The project leverages transfer learning with MobileNetV2 to enable fast and efficient screening, helping prioritize high-risk cases for faster clinical review.

## 🚀 Features
- **Transfer Learning**: Uses MobileNetV2 for efficient feature extraction.
- **Data Augmentation**: Incorporates dynamic rescaling, rotation, zooming, and flipping to prevent overfitting.
- **Custom Inference**: Scripts to predict single images or evaluate in bulk.
- **Windows Optimized**: Includes batch files for seamless execution without IDE path conflicts.

## 📊 Model Accuracy

![Accuracy](./public/Accuracy.png)

- **Test Accuracy:** ~85.58%
- **Training Accuracy:** ~96.15% (after 5 epochs)
- **Architecture:** MobileNetV2 (Transfer Learning)

## Clinical Motivation

Radiologists often process large volumes of chest X-rays daily, making rapid triage and prioritization critical in detecting pneumonia and other thoracic abnormalities.

This project explores how AI-assisted screening can support radiology workflows by:
- reducing manual screening time
- prioritizing high-risk scans
- improving diagnostic efficiency
- enabling faster clinical response

## System Workflow

1. Upload Chest X-Ray Image
2. Preprocess and normalize image
3. MobileNetV2 extracts image features
4. Classification layer predicts abnormality
5. Prediction confidence generated
6. Results returned for clinical review

## 🔬 Technical Deep Dive

For a detailed breakdown of the ML/AI tools and engineering decisions behind this project, see the full **[Technical Analysis](TECHNICAL_ANALYSIS.md)**, which covers:

| Topic | What You'll Learn |
|---|---|
| **MobileNetV2** | Why this architecture was chosen over VGG16/ResNet — lightweight, edge-deployable, fast inference |
| **Transfer Learning** | How pre-trained ImageNet weights are reused to achieve high accuracy with limited medical data |
| **Data Augmentation** | Techniques used (rotation, zoom, flip, normalization) to prevent overfitting on a small dataset |
| **Inference Scripts** | Why building prediction, evaluation, and batch testing scripts elevates this from a notebook experiment to a software project |
| **Model Architecture** | Full layer-by-layer breakdown of the classification pipeline |

## 📦 Installation Guide

### Prerequisites
- Python 3.10+
- Git

### 1. Clone the Repository
```bash
git clone <your-repo-link>
cd medical-ai
```

### 2. Install Dependencies
Install the required libraries (TensorFlow, OpenCV, Matplotlib, etc.):
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset
The dataset is too large to host on GitHub.

📂 **Dataset:** [Chest X-Ray Images (Pneumonia) — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

![Dataset Overview](./public/database.png)

1. Visit the [Kaggle dataset page](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) and download the ZIP file.
2. Extract the contents so that your folder structure looks like this:
   ```text
   medical-ai/
   └── chest_xray/
       ├── train/    (5,216 images)
       ├── val/      (16 images)
       └── test/     (624 images)
   ```

## ⚙️ Usage

### Training the Model
To train the model from scratch, run the training script. This will automatically save the trained weights into the `model/` directory.
- **Windows Helper:** Double-click `run_training.bat` OR run:
  ```bash
  python train.py
  ```

### Running Predictions
To test the model on a specific X-Ray image:
- **Windows Helper:** Run `run_predict.bat <path_to_image>` OR run:
  ```bash
  python predict.py chest_xray/test/PNEUMONIA/person100_bacteria_475.jpeg
  ```

To be scientifically accurate: no AI model can guarantee zero incorrect predictions. Even expert radiologists occasionally disagree on difficult X-rays. However, the major systemic issue in the earlier version of the model—where it became biased toward predicting “PNEUMONIA” for most inputs—has now been structurally and mathematically addressed.

### 1. Addressing Dataset Imbalance with Class Weights

The original dataset was highly imbalanced, with significantly more Pneumonia samples than Normal samples. In this situation, neural networks can minimize loss by overpredicting the dominant class.

To correct this, class weighting was introduced during training. Misclassifying a Normal image now produces a much larger penalty in the loss function, forcing the optimizer to pay greater attention to minority-class features rather than relying on majority-class bias.

This does not eliminate false positives entirely, but it significantly reduces the tendency toward “lazy” dominant-class prediction behavior.

### 2. Preventing Feature Destruction During Fine-Tuning

MobileNetV2 was pretrained on large-scale image datasets and already contains strong low-level visual feature detectors such as edge, texture, and contrast extraction layers.

In the earlier training pipeline, updating the entire network too aggressively caused unstable gradients to overwrite useful pretrained representations — a common issue known as catastrophic forgetting.

The revised training strategy freezes most pretrained layers during initial adaptation and only later fine-tunes selected deeper layers with a very small learning rate. This stabilizes training and preserves robust visual feature extraction while allowing the model to adapt to chest X-ray patterns.

### 3. Reducing Shortcut Learning and Scanner Bias

Medical imaging models can unintentionally learn shortcuts unrelated to pathology, such as:

* scanner brightness differences
* contrast variation
* acquisition artifacts
* hospital-specific image styles

To reduce this risk, CLAHE (Contrast Limited Adaptive Histogram Equalization) was introduced during preprocessing. This standardizes local contrast and reduces the model’s ability to rely on superficial brightness differences instead of anatomical structures.

As a result, the model is more likely to focus on meaningful pulmonary features rather than non-clinical artifacts.

### 4. Improving Explainability with Grad-CAM

Grad-CAM visualization was integrated to verify whether the model attends to clinically relevant lung regions during prediction.

Instead of treating the network as a black box, Grad-CAM allows visual inspection of the regions contributing most strongly to the prediction. This makes debugging easier and helps identify situations where the model may still be relying on irrelevant patterns.

### Summary

The updated pipeline does not guarantee perfect predictions, but it significantly improves:

* class balance handling
* training stability
* feature preservation
* robustness against visual shortcuts
* interpretability of predictions

The model is now substantially less likely to produce the earlier failure mode where healthy scans triggered widespread false-positive attention maps and overconfident pneumonia predictions.


### Evaluating Model Accuracy
To evaluate the model's accuracy across the entire test dataset (600+ images):
- **Windows Helper:** Double-click `run_evaluate.bat` OR run:
  ```bash
  python evaluate.py
  ```

### Batch Testing
To see detailed predictions on a predefined set of mixed sample images:
- **Windows Helper:** Double-click `run_test_multiple.bat` OR run:
  ```bash
  python test_multiple.py
  ```
