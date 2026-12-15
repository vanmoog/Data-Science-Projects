"""
Exploratory Data Analysis (EDA) for Eye Disease Detection.
Audits image formats, dimensions, color profiles, and visualizes:
1. Clinical sample gallery (2 representative eyes per disease category)
2. Class distribution, aspect ratio variance, and RGB channel color signatures
"""

import os
import sys
import glob
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'original')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

CLASS_METADATA = {
    'bulging_eyes': {
        'display': 'Bulging Eyes (Exophthalmus)',
        'description': 'Eyeball protrusion / Scleral show',
        'color': '#ff0077'
    },
    'cataracts': {
        'display': 'Cataracts (Katarakt)',
        'description': 'Opacification / Cloudy lens behind pupil',
        'color': '#00d4ff'
    },
    'crossed_eyes': {
        'display': 'Crossed Eyes (Strabismus)',
        'description': 'Ocular misalignment / Asymmetric gaze',
        'color': '#ffaa00'
    },
    'glaucoma': {
        'display': 'Glaucoma (Glaukom)',
        'description': 'Optic disc excavation / Vascular congestion',
        'color': '#00ff88'
    },
    'uveitis': {
        'display': 'Uveitis (Uvea-Entzündung)',
        'description': 'Ciliary flush / Red perimeter around iris',
        'color': '#ff4444'
    }
}


def load_rgb_image(path):
    """Loads any image format (including animated GIF) and converts to 3-channel RGB."""
    with Image.open(path) as img:
        # If animated GIF, seek to first frame
        img.seek(0)
        rgb = img.convert('RGB')
        return rgb


def run_eda():
    print("=" * 70)
    print("EXPLORATORY DATA ANALYSIS: OCULAR DISEASE CLASSIFICATION")
    print("=" * 70)

    classes = sorted(list(CLASS_METADATA.keys()))
    class_stats = {}
    sample_images = {}

    total_images = 0
    all_widths, all_heights = [], []
    all_formats = {}

    for cls in classes:
        cls_dir = os.path.join(DATA_DIR, cls)
        files = sorted(glob.glob(os.path.join(cls_dir, '*.*')))
        valid_files = [f for f in files if not os.path.basename(f).startswith('.')]
        class_stats[cls] = {
            'count': len(valid_files),
            'files': valid_files,
            'r_means': [], 'g_means': [], 'b_means': []
        }
        total_images += len(valid_files)

        samples = []
        for f in valid_files:
            ext = os.path.splitext(f)[1].lower()
            all_formats[ext] = all_formats.get(ext, 0) + 1
            try:
                pil_img = load_rgb_image(f)
                w, h = pil_img.size
                all_widths.append(w)
                all_heights.append(h)

                arr = np.array(pil_img, dtype=np.float32) / 255.0
                class_stats[cls]['r_means'].append(np.mean(arr[:, :, 0]))
                class_stats[cls]['g_means'].append(np.mean(arr[:, :, 1]))
                class_stats[cls]['b_means'].append(np.mean(arr[:, :, 2]))

                if len(samples) < 2:
                    samples.append(pil_img.copy())
            except Exception as e:
                print(f"Warning: Corrupt or unreadable image {f}: {e}")

        sample_images[cls] = samples
        print(f"  - {CLASS_METADATA[cls]['display']:30s}: {len(valid_files)} images")

    print(f"\nTotal Valid Images: {total_images}")
    print(f"File Formats Found: {all_formats}")
    print(f"Resolution Range  : Widths [{min(all_widths)}px .. {max(all_widths)}px], Heights [{min(all_heights)}px .. {max(all_heights)}px]")

    # Build Visualization Dashboard
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.2, 1.2, 1.0], hspace=0.45, wspace=0.25)

    # Row 1 & 2: Clinical Sample Gallery (2 samples per class across 5 columns)
    for col_idx, cls in enumerate(classes):
        meta = CLASS_METADATA[cls]
        for row_idx in range(2):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            if row_idx < len(sample_images[cls]):
                img = sample_images[cls][row_idx]
                ax.imshow(img)
                # Colored border matching disease
                for spine in ax.spines.values():
                    spine.set_edgecolor(meta['color'])
                    spine.set_linewidth(2.5)

                if row_idx == 0:
                    ax.set_title(f"{meta['display']}\n{meta['description']}",
                                 fontsize=9, fontweight='bold', color=meta['color'], pad=8)
                else:
                    w, h = img.size
                    ax.set_title(f"Sample #2 ({w}x{h} px)", fontsize=8, color='#cbd5e1')
            ax.axis('off')

    # Row 3, Column 0 & 1: Class Distribution
    ax_dist = fig.add_subplot(gs[2, 0:2])
    counts = [class_stats[c]['count'] for c in classes]
    bar_labels = [CLASS_METADATA[c]['display'].split(' (')[0] for c in classes]
    bar_colors = [CLASS_METADATA[c]['color'] for c in classes]
    bars = ax_dist.bar(bar_labels, counts, color=bar_colors, alpha=0.85, edgecolor='white')
    for b in bars:
        ax_dist.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{int(b.get_height())}",
                     ha='center', va='bottom', fontsize=10, fontweight='bold', color='white')
    ax_dist.set_title("Ocular Disease Class Distribution (N = 246 Original Images)",
                      fontsize=11, fontweight='bold', color='white')
    ax_dist.set_ylabel("Patient Images", fontsize=10, color='white')
    ax_dist.set_ylim(0, 70)
    ax_dist.tick_params(colors='white', labelsize=8.5)
    ax_dist.grid(True, linestyle=':', alpha=0.3, axis='y')

    # Row 3, Column 2 & 3: Mean RGB Color Profile (Ocular signatures)
    ax_rgb = fig.add_subplot(gs[2, 2:4])
    x_indices = np.arange(len(classes))
    bar_w = 0.25
    r_vals = [np.mean(class_stats[c]['r_means']) for c in classes]
    g_vals = [np.mean(class_stats[c]['g_means']) for c in classes]
    b_vals = [np.mean(class_stats[c]['b_means']) for c in classes]

    ax_rgb.bar(x_indices - bar_w, r_vals, width=bar_w, color='#ff4444', label='Red Channel', alpha=0.85)
    ax_rgb.bar(x_indices, g_vals, width=bar_w, color='#00ff88', label='Green Channel', alpha=0.85)
    ax_rgb.bar(x_indices + bar_w, b_vals, width=bar_w, color='#00d4ff', label='Blue Channel', alpha=0.85)
    ax_rgb.set_xticks(x_indices)
    ax_rgb.set_xticklabels(bar_labels, fontsize=8.5, color='white')
    ax_rgb.set_title("Color Channel Signatures (Reflecting Ciliary Flush & Cloudiness)",
                     fontsize=11, fontweight='bold', color='white')
    ax_rgb.set_ylabel("Normalized Mean Intensity (0..1)", fontsize=10, color='white')
    ax_rgb.legend(loc='upper right', framealpha=0.3, fontsize=8.5)
    ax_rgb.tick_params(colors='white')
    ax_rgb.grid(True, linestyle=':', alpha=0.3, axis='y')

    # Row 3, Column 4: Aspect Ratio Distribution
    ax_ar = fig.add_subplot(gs[2, 4])
    aspect_ratios = [w / h for w, h in zip(all_widths, all_heights)]
    ax_ar.hist(aspect_ratios, bins=15, color='#a855f7', edgecolor='white', alpha=0.8)
    ax_ar.axvline(1.0, color='#00d4ff', linestyle='--', linewidth=1.5, label='Square (1:1)')
    ax_ar.set_title("Image Aspect Ratios (W/H)", fontsize=11, fontweight='bold', color='white')
    ax_ar.set_xlabel("Ratio", fontsize=9, color='white')
    ax_ar.legend(loc='upper right', framealpha=0.3, fontsize=8)
    ax_ar.tick_params(colors='white', labelsize=8.5)
    ax_ar.grid(True, linestyle=':', alpha=0.3)

    fig.suptitle("Clinical Exploratory Analysis: 5 Ocular Disease Categories & Visual Phenotypes",
                 fontsize=14, fontweight='bold', color='white', y=0.98)

    save_path = os.path.join(FIGURES_DIR, 'eda_eye_diseases.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n[OK] EDA Figure successfully saved to: {save_path}")


if __name__ == '__main__':
    run_eda()
