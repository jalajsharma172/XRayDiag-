import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import os
import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = 224
BATCH_SIZE = 32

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

train_datagen = ImageDataGenerator(
    preprocessing_function=apply_clahe,
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1
)

val_datagen = ImageDataGenerator(
    preprocessing_function=apply_clahe,
    rescale=1./255
)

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

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights='imagenet'
)

# PHASE 1: Freeze the entire base model
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), # Higher LR for training new dense layers
    loss='binary_crossentropy',
    metrics=['accuracy']
)

os.makedirs("model", exist_ok=True)

# Calculate class weights to handle the imbalance between NORMAL and PNEUMONIA
weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weights = dict(enumerate(weights))
print(f"Computed Class Weights: {class_weights}")

# Setup callbacks
checkpoint = ModelCheckpoint(
    "model/chest_xray_model.h5", 
    monitor='val_accuracy', 
    save_best_only=True, 
    mode='max', 
    verbose=1
)
early_stop = EarlyStopping(
    monitor='val_loss', 
    patience=4, 
    restore_best_weights=True, 
    verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.2, 
    patience=2, 
    min_lr=1e-6, 
    verbose=1
)

print("\n--- PHASE 1: Training top dense layers (Base model frozen) ---")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=5,
    class_weight=class_weights
)

# PHASE 2: Unfreeze top 20 layers of base model for fine-tuning
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Recompile with a very low learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n--- PHASE 2: Fine-tuning top 20 layers of base model ---")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    callbacks=[checkpoint, early_stop, reduce_lr],
    class_weight=class_weights
)

# Evaluate
test_data = val_datagen.flow_from_directory(
    "chest_xray/test",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

loss, accuracy = model.evaluate(test_data)

print("Accuracy:", accuracy)

print("\nGenerating Confusion Matrix...")
predictions = model.predict(test_data)
y_pred = (predictions > 0.5).astype(int).reshape(-1)
y_true = test_data.classes

cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=list(test_data.class_indices.keys())))
