"""
Exploratory Data Analysis (EDA) for Computer Vision: Gender Classification.

Analyzes:
1. Dataset structure & class distribution (Train / Test, Men / Women).
2. Image integrity, file formats, and color mode verification.
3. Pixel intensity statistics (Channel-wise Mean & Std for R, G, B across classes).
4. Potential Computer Vision pitfalls (hair length shortcuts, lighting bias, ImageNet normalization).
"""

import os
import glob
import numpy as np
from PIL import Image
import pandas as pd


def run_eda(data_dir: str = "data"):
    print("=" * 70)
    print("PHASE 1: EXPLORATORY DATA ANALYSIS - GENDER IMAGE CLASSIFICATION")
    print("=" * 70)

    splits = {
        'Train Men': os.path.join(data_dir, 'train', 'men'),
        'Train Women': os.path.join(data_dir, 'train', 'women'),
        'Test Men': os.path.join(data_dir, 'test', 'men'),
        'Test Women': os.path.join(data_dir, 'test', 'women')
    }

    records = []
    r_means, g_means, b_means = [], [], []

    print("\n1. DATASET COMPOSITION & INTEGRITY CHECK")
    print("-" * 50)
    
    for split_name, folder_path in splits.items():
        if not os.path.exists(folder_path):
            print(f"  [ERROR] Directory not found: {folder_path}")
            continue

        img_files = glob.glob(os.path.join(folder_path, "*.*"))
        gender = 'men' if 'Men' in split_name else 'women'
        split = 'train' if 'Train' in split_name else 'test'

        corrupted = 0
        for f in img_files:
            try:
                with Image.open(f) as im:
                    w, h = im.size
                    mode = im.mode
                    arr = np.array(im, dtype=np.float32) / 255.0
                    
                    records.append({
                        'filepath': f,
                        'split': split,
                        'gender': gender,
                        'width': w,
                        'height': h,
                        'mode': mode,
                        'r_mean': arr[:, :, 0].mean(),
                        'g_mean': arr[:, :, 1].mean(),
                        'b_mean': arr[:, :, 2].mean()
                    })
            except Exception as e:
                corrupted += 1

        print(f"  - {split_name:<14}: {len(img_files):>3} images (Corrupted: {corrupted})")

    df = pd.DataFrame(records)
    print(f"\nTotal Valid Images: {len(df):,}")

    # 2. Resolution & Channel Consistency
    print("\n2. RESOLUTION & COLOR SPACE AUDIT")
    print("-" * 50)
    res_counts = df.groupby(['width', 'height', 'mode']).size()
    for (w, h, mode), count in res_counts.items():
        print(f"  - Resolution: {w}x{h} | Mode: {mode} | Count: {count} ({count/len(df)*100:.1f}%)")

    # 3. Channel Intensity Statistics (RGB)
    print("\n3. CHANNEL INTENSITY STATISTICS (PIXEL RANGE: [0.0, 1.0])")
    print("-" * 50)
    for gender in ['men', 'women']:
        sub = df[df['gender'] == gender]
        print(f"  [{gender.upper():<5}] R Mean: {sub['r_mean'].mean():.3f} (±{sub['r_mean'].std():.3f}) | "
              f"G Mean: {sub['g_mean'].mean():.3f} (±{sub['g_mean'].std():.3f}) | "
              f"B Mean: {sub['b_mean'].mean():.3f} (±{sub['b_mean'].std():.3f})")

    print("\n[KEY INSIGHT] ImageNet Pretrained Norm Comparison:")
    print("  - Dataset Overall: R={:.3f}, G={:.3f}, B={:.3f}".format(
        df['r_mean'].mean(), df['g_mean'].mean(), df['b_mean'].mean()))
    print("  - ImageNet Default: R=0.485, G=0.456, B=0.406")
    print("=" * 70)


if __name__ == "__main__":
    run_eda()
