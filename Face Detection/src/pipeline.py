"""
Face Detection pipelines: OpenCV Haar Cascade vs Deep Learning MTCNN.

Provides:
- HaarCascadeDetector: Classical Viola-Jones detection using integral images & AdaBoost cascade.
- MTCNNDetector: 3-stage deep neural cascade (P-Net -> R-Net -> O-Net) with 5-point facial landmarks.
"""

import os
import sys
import io
import time
import cv2
import numpy as np

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


from mtcnn import MTCNN


class HaarCascadeDetector:
    """Classical Viola-Jones Face Detector using Haar-like features and AdaBoost."""
    def __init__(self, cascade_path: str = "haarcascade_frontalface_default.xml"):
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"Haar Cascade file not found at {cascade_path}")
        self.cascade = cv2.CascadeClassifier(cascade_path)

    def detect(self, img_rgb: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5):
        t0 = time.perf_counter()
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        detections = []
        for (x, y, w, h) in faces:
            detections.append({
                'box': [int(x), int(y), int(w), int(h)],
                'confidence': 1.0,  # Classical cascade outputs binary threshold
                'landmarks': None
            })
        return detections, latency_ms


class MTCNNDetector:
    """Deep Multi-Task Cascaded Convolutional Network for Face & Landmark Detection."""
    def __init__(self):
        self.detector = MTCNN()

    def detect(self, img_rgb: np.ndarray):
        t0 = time.perf_counter()
        results = self.detector.detect_faces(img_rgb)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        detections = []
        for r in results:
            detections.append({
                'box': [int(v) for v in r['box']],
                'confidence': float(r['confidence']),
                'landmarks': r.get('keypoints')
            })
        return detections, latency_ms
