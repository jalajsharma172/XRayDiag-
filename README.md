# Medical AI: Chest X-Ray Pneumonia Classifier

An AI-powered image classification model built with TensorFlow and Keras that detects Pneumonia from Chest X-Ray images. This project utilizes Transfer Learning via MobileNetV2 to achieve rapid, high-accuracy detection.

## 🚀 Features
- **Transfer Learning**: Uses MobileNetV2 for efficient feature extraction.
- **Data Augmentation**: Incorporates dynamic rescaling, rotation, zooming, and flipping to prevent overfitting.
- **Custom Inference**: Scripts to predict single images or evaluate in bulk.
- **Windows Optimized**: Includes batch files for seamless execution without IDE path conflicts.

## 📊 Model Accuracy

![Accuracy](Accuracy.png)

- **Test Accuracy:** ~85.58%
- **Training Accuracy:** ~96.15% (after 5 epochs)
- **Architecture:** MobileNetV2 (Transfer Learning)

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
1. Go to Kaggle and search for **Chest X-Ray Images (Pneumonia)**.
2. Download the ZIP file.
3. Extract the contents so that your folder structure looks like this:
   ```text
   medical-ai/
   └── chest_xray/
       ├── train/
       ├── val/
       └── test/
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
