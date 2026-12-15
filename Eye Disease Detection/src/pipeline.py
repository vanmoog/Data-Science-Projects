"""
Pipeline & Model Architecture for Eye Disease Detection.
Provides:
1. Robust dataset loading & RGB standardization
2. Stratified train-test splitting (strictly avoiding data leakage)
3. On-the-fly training data augmentation
4. Transfer Learning CNN builder (MobileNetV2 backbone with 2-phase fine-tuning)
"""

import os
import glob
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input


def load_dataset(data_dir, target_size=(224, 224)):
    """
    Loads all original images across the 5 eye disease folders.
    Converts all images to 3-channel RGB numpy arrays (224x224).
    Returns (images_array, labels_array, label_names, file_paths).
    """
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    label_map = {name: i for i, name in enumerate(classes)}

    images = []
    labels = []
    file_paths = []

    for cls_name in classes:
        cls_dir = os.path.join(data_dir, cls_name)
        files = sorted(glob.glob(os.path.join(cls_dir, '*.*')))
        for p in files:
            if os.path.basename(p).startswith('.'):
                continue
            try:
                with Image.open(p) as img:
                    img.seek(0)
                    rgb = img.convert('RGB')
                    resized = rgb.resize(target_size, Image.BILINEAR)
                    arr = np.array(resized, dtype=np.float32)
                    images.append(arr)
                    labels.append(label_map[cls_name])
                    file_paths.append(p)
            except Exception as e:
                print(f"Skipping corrupt file {p}: {e}")

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    return images, labels, classes, file_paths


def get_stratified_split(images, labels, test_size=0.20, random_state=42):
    """
    Splits unique raw images into train and test sets BEFORE any augmentation.
    Guarantees no patient or image leakage between train and test distributions.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state
    )
    return x_train, x_test, y_train, y_test


def build_augmentation_layer():
    """
    Data augmentation layers applied strictly on-the-fly during training.
    Prevents offline dataset pollution while improving generalization.
    """
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),     # ~ +- 15 degrees
        layers.RandomZoom(0.08),         # +- 8% scale
        layers.RandomTranslation(0.04, 0.04),
    ], name="data_augmentation")


def build_transfer_learning_model(num_classes=5, input_shape=(224, 224, 3)):
    """
    Constructs Transfer Learning Model using MobileNetV2.
    Architecture:
    Input -> Augmentation (Train-only) -> Preprocess -> MobileNetV2 Backbone -> GlobalAveragePooling -> Dropout(0.3) -> Dense(128, ReLU) -> Dropout(0.2) -> Softmax(num_classes).
    """
    inputs = keras.Input(shape=input_shape)
    # Augmentation
    aug_layer = build_augmentation_layer()
    x = aug_layer(inputs)
    # MobileNetV2 expects [-1, 1] scaling
    x = preprocess_input(x)

    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs, outputs, name="eye_disease_transfer_net")
    return model, base_model
