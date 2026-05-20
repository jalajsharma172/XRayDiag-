import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
import os
import cv2
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = 224
BATCH_SIZE = 32

# 1. Preprocessing Function
def apply_clahe(img):
    """
    Standardize contrast across images to prevent scanner/lighting bias.
    Must be applied EXACTLY the same way in training, val, test, and inference.
    """
    if img.dtype != np.uint8:
        img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
    else:
        img_uint8 = img
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)
    # Convert back to RGB because DenseNet121 expects 3 channels
    img_rgb = cv2.cvtColor(equalized, cv2.COLOR_GRAY2RGB)
    return img_rgb.astype(np.float32)

# 2. Dataset Generation
# REMOVED: horizontal_flip=True. Medical images (like hearts) have strict Left/Right orientations.
train_datagen = ImageDataGenerator(
    preprocessing_function=apply_clahe,
    rescale=1./255,
    rotation_range=5,      # Small rotations are okay
    zoom_range=0.1,        # Simulates different distances from the X-ray machine
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    preprocessing_function=apply_clahe,
    rescale=1./255
)

# Load data
train_data = train_datagen.flow_from_directory(
    "chest_xray/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_data = val_datagen.flow_from_directory(
    "chest_xray/val", 
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# 3. Model Architecture
base_model = tf.keras.applications.DenseNet121(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# PHASE 1: Freeze the entire base model to preserve ImageNet features
base_model.trainable = False

# Production-grade classification head
model = tf.keras.Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(), # Stabilizes outputs from the base model
    Dense(256, activation='relu', kernel_regularizer=l2(0.01)), # L2 regularization prevents extreme weights (DenseNet works well with slightly wider head)
    BatchNormalization(),
    Dropout(0.6), # Increased dropout to further prevent shortcut learning on Normal images
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

os.makedirs("model", exist_ok=True)

# 4. Handle Class Imbalance
weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weights = dict(enumerate(weights))
print(f"Computed Class Weights to handle imbalance: {class_weights}")

# 5. Callbacks for Stability
# We save this as densenet to preserve the previous model for comparison
checkpoint = ModelCheckpoint(
    "model/chest_xray_densenet121.h5", 
    monitor='val_accuracy', 
    save_best_only=True, 
    mode='max', 
    verbose=1
)
early_stop = EarlyStopping(
    monitor='val_loss', 
    patience=5, # Wait 5 epochs for improvement before stopping
    restore_best_weights=True, 
    verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.5, # Cut LR in half if learning stagnates
    patience=3, 
    min_lr=1e-6, 
    verbose=1
)

print("\n--- PHASE 1: Training top dense layers (Base model frozen) ---")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    callbacks=[checkpoint, early_stop],
    class_weight=class_weights
)

# PHASE 2: Unfreeze top layers for fine-tuning
# DenseNet121 is deep (400+ layers), so unfreezing top 50 is safe and effective
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

# Recompile with a very low learning rate for gentle fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n--- PHASE 2: Fine-tuning top 50 layers of base model ---")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    callbacks=[checkpoint, early_stop, reduce_lr],
    class_weight=class_weights
)

print("\nTraining Complete! Run evaluate.py to see comprehensive metrics.")
