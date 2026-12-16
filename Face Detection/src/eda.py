"""
Exploratory Data Analysis (EDA) for Computer Vision: Face Detection.

Analyzes:
1. Image resolutions, aspect ratios, color channels, and file formats across the face dataset.
2. Pixel intensity distributions.
3. Theoretical & algorithmic comparison of Face Detection paradigms:
   - Haar Cascade Classifier (Classical Viola-Jones: Integral Image, AdaBoost, Cascaded Rejection).
   - MTCNN (Deep Multi-Task Cascaded CNN: Proposal Net, Refine Net, Output Net + 5 Facial Landmarks).
"""

import os
import sys
import io
import glob
import numpy as np
from PIL import Image
import pandas as pd

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def run_eda(data_dir: str = "data/faces"):
    print("=" * 70)
    print("PHASE 1: EXPLORATORY DATA ANALYSIS - FACE DETECTION")
    print("=" * 70)

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    img_paths = glob.glob(os.path.join(data_dir, "*.*"))
    print(f"Total Benchmark Images Downloaded: {len(img_paths)}")

    records = []
    for p in img_paths:
        try:
            with Image.open(p) as im:
                w, h = im.size
                mode = im.mode
                arr = np.array(im, dtype=np.float32) / 255.0
                records.append({
                    'path': p,
                    'width': w,
                    'height': h,
                    'aspect_ratio': round(w / h, 3),
                    'mode': mode,
                    'mean_brightness': arr.mean()
                })
        except Exception as e:
            print(f"  [WARNING] Corrupted image: {p} ({e})")

    df = pd.DataFrame(records)

    # 1. Image Properties & Resolutions
    print("\n1. RESOLUTION & ASPECT RATIO AUDIT")
    print("-" * 50)
    print(f"  Width  - Min: {df['width'].min()}px, Median: {df['width'].median()}px, Max: {df['width'].max()}px")
    print(f"  Height - Min: {df['height'].min()}px, Median: {df['height'].median()}px, Max: {df['height'].max()}px")
    print(f"  Aspect Ratio - Median: {df['aspect_ratio'].median():.3f} (Range: [{df['aspect_ratio'].min()}, {df['aspect_ratio'].max()}])")
    print(f"  Color Modes: {df['mode'].value_counts().to_dict()}")

    # 2. Brightness & Lighting Variations
    print("\n2. LIGHTING & BRIGHTNESS VARIATIONS")
    print("-" * 50)
    print(f"  Mean Brightness: {df['mean_brightness'].mean():.3f} (±{df['mean_brightness'].std():.3f})")
    print(f"  Darkest Image:   {df['mean_brightness'].min():.3f}")
    print(f"  Brightest Image: {df['mean_brightness'].max():.3f}")

    # 3. Methodological Comparison
    print("\n3. METHODOLOGICAL COMPARISON: HAAR CASCADE vs. MTCNN")
    print("-" * 50)
    print("  [HAAR CASCADE (Viola-Jones, 2001)]")
    print("    - Principle: Handcrafted rectangle features (edges, lines) calculated via Integral Images.")
    print("    - Training: AdaBoost selects weak classifiers into a cascade of rejection stages.")
    print("    - Speed: Ultra-fast (~2-10ms on CPU).")
    print("    - Limitations: Brittle against non-frontal poses, head rotations, and complex shadows.")
    print("\n  [MTCNN (Zhang et al., 2016)]")
    print("    - Principle: 3-stage deep neural cascade (P-Net -> R-Net -> O-Net).")
    print("    - Capabilities: Bounding box regression + 5 facial landmarks (eyes, nose, mouth corners).")
    print("    - Speed: Moderate (~50-150ms on CPU).")
    print("    - Advantage: Highly robust to side angles, occlusion, and lighting variations.")
    print("=" * 70)


if __name__ == "__main__":
    run_eda()
