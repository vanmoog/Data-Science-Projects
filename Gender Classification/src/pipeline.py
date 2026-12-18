"""
Data loading and pipeline definitions for Gender Image Classification.

Provides:
- Image loading & pre-processing utilities (224x224 RGB, [-1, 1] normalization)
- Pre-trained Deep CNN Feature Extractor (MobileNetV2 backbone)
- End-to-end Keras Transfer Learning model with Data Augmentation
"""

import os
import sys
import io
import glob
import numpy as np
from PIL import Image

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import tensorflow as tf

from tensorflow import keras
from keras import layers
from keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input


def load_image_dataset(split_dir: str, target_size: tuple = (224, 224)):
    """
    Loads all images and binary labels from a directory with 'men' and 'women' subfolders.
    Returns:
        images: np.ndarray of shape (N, 224, 224, 3), dtype float32 in range [0, 255]
        labels: np.ndarray of shape (N,), binary (0 = Men, 1 = Women)
        filepaths: list of str filepaths
    """
    class_map = {'men': 0, 'women': 1}
    images = []
    labels = []
    filepaths = []

    for class_name, class_id in class_map.items():
        folder = os.path.join(split_dir, class_name)
        if not os.path.exists(folder):
            continue
        files = glob.glob(os.path.join(folder, "*.*"))
        for f in files:
            try:
                with Image.open(f) as im:
                    im_rgb = im.convert('RGB').resize(target_size, Image.Resampling.LANCZOS)
                    arr = np.array(im_rgb, dtype=np.float32)
                    images.append(arr)
                    labels.append(class_id)
                    filepaths.append(f)
            except Exception as e:
                print(f"Warning: Failed to load {f}: {e}")

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32), filepaths


def build_feature_extractor(input_shape: tuple = (224, 224, 3)) -> keras.Model:
    """
    Builds a pre-trained MobileNetV2 feature extractor.
    Freezes all convolutional layers and outputs a 1,280-dimensional global embedding vector.
    """
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        pooling='avg',
        input_shape=input_shape
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = preprocess_input(inputs)
    embeddings = base_model(x, training=False)

    model = keras.Model(inputs, embeddings, name="mobilenetv2_feature_extractor")
    return model


def build_end_to_end_model(input_shape: tuple = (224, 224, 3)) -> keras.Model:
    """
    Constructs an end-to-end Computer Vision model:
    Data Augmentation -> Preprocessing -> Frozen MobileNetV2 -> Dense Classification Head.
    """
    # 1. Data Augmentation Layers
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.05),
    ], name="data_augmentation")

    # 2. Base Backbone
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        pooling='avg',
        input_shape=input_shape
    )
    base_model.trainable = False

    # 3. Model Architecture
    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation='sigmoid', name="gender_output")(x)

    model = keras.Model(inputs, outputs, name="gender_classifier_end_to_end")
    return model
