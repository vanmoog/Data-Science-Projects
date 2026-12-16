"""
Facial Biometric Pipeline containing three recognition paradigms:
1. LBPHFaceRecognizer (OpenCV Contrib Local Binary Patterns Histograms)
2. EigenfacesRecognizer (PCA Dimensionality Reduction + SVM)
3. DeepMetricRecognizer (MobileNetV2 Deep Embeddings + Cosine Distance / Open-Set Thresholding)
"""

import os
import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics.pairwise import cosine_similarity
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input


class LBPHFaceRecognizerWrapper:
    """
    Wrapper for OpenCV's cv2.face.LBPHFaceRecognizer.
    Features: 8-neighbor circular LBP with 8x8 spatial histogram grid.
    Metric: Chi-square histogram distance (lower distance = closer match).
    """
    def __init__(self, radius=1, neighbors=8, grid_x=8, grid_y=8):
        self.radius = radius
        self.neighbors = neighbors
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.model = cv2.face.LBPHFaceRecognizer_create(
            radius=self.radius,
            neighbors=self.neighbors,
            grid_x=self.grid_x,
            grid_y=self.grid_y
        )
        self.label_map = {}
        self.inv_label_map = {}

    def fit(self, crops_gray, labels_str):
        unique_labels = sorted(list(set(labels_str)))
        self.label_map = {name: i for i, name in enumerate(unique_labels)}
        self.inv_label_map = {i: name for name, i in self.label_map.items()}

        x_train = [np.ascontiguousarray(img, dtype=np.uint8) for img in crops_gray]
        y_train = np.array([self.label_map[lbl] for lbl in labels_str], dtype=np.int32)

        self.model.train(x_train, y_train)
        return self

    def predict_one(self, crop_gray):
        img_uint8 = np.ascontiguousarray(crop_gray, dtype=np.uint8)
        label_id, distance = self.model.predict(img_uint8)
        pred_label = self.inv_label_map.get(label_id, "Unknown")
        # In LBPH, distance typically ranges 30 - 100 for faces; calibrate confidence
        confidence = max(0.0, min(100.0, 100.0 - distance))
        return {
            "label": pred_label,
            "label_id": int(label_id),
            "distance": float(distance),
            "confidence": float(confidence)
        }

    def predict(self, crops_gray):
        return [self.predict_one(c) for c in crops_gray]


class EigenfacesRecognizerWrapper:
    """
    Turk & Pentland (1991) Eigenfaces model.
    Applies PCA dimensionality reduction to flattened normalized face vectors,
    followed by a Support Vector Classifier (RBF kernel with probability calibration).
    """
    def __init__(self, n_components=12, target_size=(100, 100), random_state=42):
        self.n_components = n_components
        self.target_size = target_size
        self.random_state = random_state
        self.pca = None
        self.clf = SVC(kernel='rbf', C=10.0, gamma='scale', probability=True, random_state=random_state)
        self.label_map = {}
        self.inv_label_map = {}

    def _preprocess(self, crops_gray):
        processed = []
        for c in crops_gray:
            resized = cv2.resize(c, self.target_size)
            # Histogram equalization for lighting invariance
            eq = cv2.equalizeHist(resized)
            processed.append(eq.flatten().astype(np.float32) / 255.0)
        return np.array(processed)

    def fit(self, crops_gray, labels_str):
        unique_labels = sorted(list(set(labels_str)))
        self.label_map = {name: i for i, name in enumerate(unique_labels)}
        self.inv_label_map = {i: name for name, i in self.label_map.items()}

        x_vecs = self._preprocess(crops_gray)
        y_train = np.array([self.label_map[lbl] for lbl in labels_str], dtype=np.int32)

        actual_components = min(self.n_components, len(crops_gray) - len(unique_labels))
        actual_components = max(2, actual_components)
        self.pca = PCA(n_components=actual_components, whiten=True, random_state=self.random_state)
        x_pca = self.pca.fit_transform(x_vecs)

        self.clf.fit(x_pca, y_train)
        return self

    def predict_one(self, crop_gray):
        x_vec = self._preprocess([crop_gray])
        x_pca = self.pca.transform(x_vec)
        pred_id = int(self.clf.predict(x_pca)[0])
        probs = self.clf.predict_proba(x_pca)[0]
        confidence = float(np.max(probs) * 100.0)
        pred_label = self.inv_label_map.get(pred_id, "Unknown")
        return {
            "label": pred_label,
            "label_id": pred_id,
            "confidence": confidence
        }

    def predict(self, crops_gray):
        return [self.predict_one(c) for c in crops_gray]


class DeepMetricRecognizer:
    """
    Deep Metric Learning & Embeddings via MobileNetV2 feature extractor.
    Extracts 1,280-D L2-normalized semantic embeddings from RGB face crops.
    Computes Cosine Similarity against enrolled identity gallery centroids.
    Supports Open-Set verification via similarity thresholding (rejecting impostors).
    """
    def __init__(self, target_size=(128, 128), verification_threshold=0.60):
        self.target_size = target_size
        self.verification_threshold = verification_threshold
        # Build frozen MobileNetV2 backbone
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(target_size[0], target_size[1], 3),
            pooling='avg'
        )
        base_model.trainable = False
        self.model = base_model
        self.centroids = {}
        self.gallery_embeddings = []
        self.gallery_labels = []

    def extract_embeddings(self, crops_bgr_or_gray):
        """Extracts L2-normalized 1,280-D feature vectors."""
        rgb_batches = []
        for c in crops_bgr_or_gray:
            if len(c.shape) == 2:
                rgb = cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, self.target_size)
            rgb_batches.append(resized.astype(np.float32))

        batch_arr = np.array(rgb_batches)
        preprocessed = preprocess_input(batch_arr)
        raw_embs = self.model.predict(preprocessed, verbose=0)
        # L2-normalization: unit hypersphere projection
        norms = np.linalg.norm(raw_embs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        norm_embs = raw_embs / norms
        return norm_embs

    def fit(self, crops, labels_str):
        """Enrolls identity gallery and calculates class mean centroids."""
        embs = self.extract_embeddings(crops)
        self.gallery_embeddings = embs
        self.gallery_labels = list(labels_str)

        unique_labels = sorted(list(set(labels_str)))
        self.centroids = {}
        for lbl in unique_labels:
            indices = [i for i, l in enumerate(labels_str) if l == lbl]
            class_embs = embs[indices]
            mean_vec = np.mean(class_embs, axis=0)
            norm_mean = mean_vec / (np.linalg.norm(mean_vec) + 1e-10)
            self.centroids[lbl] = norm_mean
        return self

    def predict_one(self, crop):
        emb = self.extract_embeddings([crop])[0]
        best_label = "Unknown"
        best_similarity = -1.0

        for lbl, centroid in self.centroids.items():
            sim = float(np.dot(emb, centroid))
            if sim > best_similarity:
                best_similarity = sim
                best_label = lbl

        is_verified = (best_similarity >= self.verification_threshold)
        final_label = best_label if is_verified else "Unknown"

        return {
            "label": final_label,
            "raw_candidate": best_label,
            "cosine_similarity": best_similarity,
            "cosine_distance": float(1.0 - best_similarity),
            "confidence": float(best_similarity * 100.0),
            "is_verified": is_verified
        }

    def predict(self, crops):
        return [self.predict_one(c) for c in crops]
