"""
Exploratory Data Analysis (EDA) & Feature Representation for Face Recognition.
Audits image resolutions, extracts normalized face crops, and visualizes:
1. Raw identity face samples
2. Local Binary Patterns (LBP) texture maps
3. Mean Face & Top Eigenfaces (PCA basis vectors)
"""

import os
import sys
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'images')
CASCADE_PATH = os.path.join(BASE_DIR, 'cascades', 'haarcascade_frontalface_alt2.xml')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)


def compute_lbp(gray_img):
    """
    Computes standard 8-neighbor Local Binary Pattern (LBP) image.
    For each pixel, compares 8 neighbors to center value and builds 8-bit integer.
    """
    h, w = gray_img.shape
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    center = gray_img[1:-1, 1:-1]
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for i, (dy, dx) in enumerate(shifts):
        neighbor = gray_img[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        lbp += ((neighbor >= center).astype(np.uint8) << i)
    return lbp


def extract_face_crop(img_bgr, face_cascade, target_size=(128, 128)):
    """Extracts first detected face crop or center crops fallback."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
    if len(faces) > 0:
        # Choose largest face
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        crop = gray[y : y + h, x : x + w]
    else:
        # Fallback: center crop
        h, w = gray.shape
        size = min(h, w)
        crop = gray[(h - size) // 2 : (h + size) // 2, (w - size) // 2 : (w + size) // 2]
    return cv2.resize(crop, target_size)


def run_eda():
    print("=" * 70)
    print("EDA & FEATURE REPRESENTATION AUDIT: FACE RECOGNITION")
    print("=" * 70)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    identities = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)) and d != 'impostors'])

    print(f"\nIdentified {len(identities)} target identities:")
    all_face_crops = []
    identity_samples = {}
    class_labels = []

    for id_name in identities:
        id_dir = os.path.join(DATA_DIR, id_name)
        img_files = sorted(glob.glob(os.path.join(id_dir, '*.*')))
        valid_files = [f for f in img_files if any(f.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png'])]
        print(f"  - {id_name:25s}: {len(valid_files)} images")

        crops = []
        for p in valid_files:
            bgr = cv2.imread(p)
            if bgr is not None:
                crop = extract_face_crop(bgr, face_cascade, target_size=(128, 128))
                crops.append(crop)
                all_face_crops.append(crop)
                class_labels.append(id_name)
        identity_samples[id_name] = crops

    print(f"\nTotal face crops extracted: {len(all_face_crops)}")

    # 1. Compute PCA Eigenfaces on normalized flattened crops
    flat_faces = np.array([f.flatten() for f in all_face_crops], dtype=np.float32)
    mean_face = np.mean(flat_faces, axis=0)
    flat_centered = flat_faces - mean_face

    n_comp = min(6, len(all_face_crops) - 1)
    pca = PCA(n_components=n_comp, whiten=True)
    pca.fit(flat_centered)
    eigenfaces = pca.components_
    explained_var = np.sum(pca.explained_variance_ratio_) * 100
    print(f"Computed PCA: {n_comp} Eigenfaces explain {explained_var:.1f}% of facial variance.")

    # 2. Build multi-panel EDA visualization
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 5, hspace=0.35, wspace=0.25)

    # Row 1: Sample raw face crops per identity
    for idx, id_name in enumerate(identities[:5]):
        ax = fig.add_subplot(gs[0, idx])
        sample_crop = identity_samples[id_name][0]
        ax.imshow(sample_crop, cmap='gray')
        ax.set_title(f"{id_name}\n(Raw Crop 128x128)", fontsize=9, color='#00d4ff', fontweight='bold')
        ax.axis('off')

    # Row 2: Local Binary Patterns (LBP) texture maps
    for idx, id_name in enumerate(identities[:5]):
        ax = fig.add_subplot(gs[1, idx])
        sample_crop = identity_samples[id_name][0]
        lbp_map = compute_lbp(sample_crop)
        im = ax.imshow(lbp_map, cmap='magma')
        ax.set_title(f"{id_name}\n(LBP Texture Map)", fontsize=9, color='#ffaa00', fontweight='bold')
        ax.axis('off')

    # Row 3: Mean Face + Top 4 Eigenfaces (PCA basis vectors)
    ax_mean = fig.add_subplot(gs[2, 0])
    ax_mean.imshow(mean_face.reshape(128, 128), cmap='bone')
    ax_mean.set_title("Mean Face\n(Baseline Average)", fontsize=9, color='#00ff88', fontweight='bold')
    ax_mean.axis('off')

    for e_idx in range(min(4, len(eigenfaces))):
        ax_ef = fig.add_subplot(gs[2, e_idx + 1])
        ef_img = eigenfaces[e_idx].reshape(128, 128)
        var_pct = pca.explained_variance_ratio_[e_idx] * 100
        ax_ef.imshow(ef_img, cmap='seismic')
        ax_ef.set_title(f"Eigenface #{e_idx+1}\n(Var: {var_pct:.1f}%)", fontsize=9, color='#ff77aa', fontweight='bold')
        ax_ef.axis('off')

    fig.suptitle("Face Recognition Feature Engineering: Raw Crops, LBP Texture Maps & Eigenfaces",
                 fontsize=14, fontweight='bold', color='white', y=0.98)

    save_path = os.path.join(FIGURES_DIR, 'eda_patterns.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n[OK] EDA Feature Patterns saved to: {save_path}")


if __name__ == '__main__':
    run_eda()
