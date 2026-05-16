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
