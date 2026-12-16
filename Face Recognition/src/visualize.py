"""
Visualization Script: Generates 4-panel publication-ready diagnostic dashboard:
figures/face_recognition_dashboard.png
"""

import os
import sys
import json
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'images')
BENCHMARK_PATH = os.path.join(BASE_DIR, 'data', 'face_recognition_benchmark.json')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
CASCADE_PATH = os.path.join(BASE_DIR, 'cascades', 'haarcascade_frontalface_alt2.xml')
os.makedirs(FIGURES_DIR, exist_ok=True)

from pipeline import DeepMetricRecognizer


def generate_dashboard():
    print("=" * 70)
    print("GENERATING DIAGNOSTIC DASHBOARD: FACE RECOGNITION")
    print("=" * 70)

    with open(BENCHMARK_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    classes = data['classes']
    models = data['models']
    verif = data['verification']
    cm = np.array(data['confusion_matrix_deep'])

    plt.style.use('dark_background')
    fig, axs = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(hspace=0.32, wspace=0.25)

    # -------------------------------------------------------------
    # PANEL 1: Confusion Matrix (Deep Metric Embeddings - 83.9% Acc)
    # -------------------------------------------------------------
    ax1 = axs[0, 0]
    display_names = [c.replace('-', '\n') for c in classes]
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', cbar=False,
                xticklabels=display_names, yticklabels=display_names,
                ax=ax1, linewidths=1.5, linecolor='#1f2937', annot_kws={'size': 13, 'weight': 'bold'})
    ax1.set_title(f"Panel 1: Closed-Set Confusion Matrix (Deep Metric)\n5-Fold CV Accuracy: {models['deep_metric']['accuracy_pct']:.1f}% | Macro F1: {models['deep_metric']['macro_f1_pct']:.1f}%",
                  fontsize=12, fontweight='bold', color='#00d4ff', pad=12)
    ax1.set_xlabel("Predicted Identity", fontsize=11, fontweight='bold', color='white')
    ax1.set_ylabel("Actual Identity", fontsize=11, fontweight='bold', color='white')
    ax1.tick_params(colors='white', labelsize=10)

    # -------------------------------------------------------------
    # PANEL 2: Biometric Verification Distance Distributions
    # -------------------------------------------------------------
    ax2 = axs[0, 1]
    gen_dists = verif['genuine_distances']
    imp_dists = verif['impostor_distances']

    bins = np.linspace(0.0, 0.9, 30)
    ax2.hist(gen_dists, bins=bins, alpha=0.6, color='#00ff88', label=f"Genuine Pairs (N={len(gen_dists)})", density=True)
    ax2.hist(imp_dists, bins=bins, alpha=0.5, color='#ff0055', label=f"Impostor Pairs (N={len(imp_dists)})", density=True)

    ax2.axvline(verif['mean_genuine_distance'], color='#00ff88', linestyle='--', linewidth=2,
                label=f"Mean Genuine ({verif['mean_genuine_distance']:.3f})")
    ax2.axvline(verif['mean_impostor_distance'], color='#ff0055', linestyle='--', linewidth=2,
                label=f"Mean Impostor ({verif['mean_impostor_distance']:.3f})")

    ax2.set_title(f"Panel 2: Biometric Verification (Cosine Distance Distribution)\nSeparation Margin: {verif['separation_margin']:.4f} | ROC-AUC: {verif['roc_auc_pct']:.1f}%",
                  fontsize=12, fontweight='bold', color='#00ff88', pad=12)
    ax2.set_xlabel("Cosine Distance = 1 - Cosine Similarity", fontsize=11, fontweight='bold', color='white')
    ax2.set_ylabel("Probability Density", fontsize=11, fontweight='bold', color='white')
    ax2.legend(loc='upper left', framealpha=0.3, fontsize=9)
    ax2.grid(True, linestyle=':', alpha=0.3)

    # -------------------------------------------------------------
    # PANEL 3: Comparative Paradigm Benchmark (Accuracy vs Latency)
    # -------------------------------------------------------------
    ax3 = axs[1, 0]
    model_keys = ['lbph', 'eigenfaces', 'deep_metric']
    model_labels = ['LBPH\n(Texture)', 'Eigenfaces\n(PCA+SVM)', 'Deep Metric\n(MobileNetV2)']
    accuracies = [models[k]['accuracy_pct'] for k in model_keys]
    latencies = [models[k]['avg_latency_ms'] for k in model_keys]

    x_indices = np.arange(len(model_keys))
    bar_width = 0.45

    bars = ax3.bar(x_indices, accuracies, width=bar_width, color=['#ffaa00', '#00d4ff', '#00ff88'], alpha=0.85, edgecolor='white')
    for bar, acc, lat in zip(bars, accuracies, latencies):
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{acc:.1f}%\n({lat:.2f} ms)",
                 ha='center', va='bottom', fontsize=10, fontweight='bold', color='white')

    ax3.set_ylim(0, 105)
    ax3.set_xticks(x_indices)
    ax3.set_xticklabels(model_labels, fontsize=10, fontweight='bold', color='white')
    ax3.set_title("Panel 3: Paradigm Comparison (5-Fold CV Accuracy & Match Latency)\nDeep Features outperform Classical Baselines by +19.4% to +22.6%",
                  fontsize=12, fontweight='bold', color='#ffaa00', pad=12)
    ax3.set_ylabel("Top-1 Accuracy (%)", fontsize=11, fontweight='bold', color='white')
    ax3.grid(True, linestyle=':', alpha=0.3, axis='y')

    # -------------------------------------------------------------
    # PANEL 4: Qualitative Identification Visualizer (Gallery Probes)
    # -------------------------------------------------------------
    ax4 = axs[1, 1]
    ax4.axis('off')
    ax4.set_title("Panel 4: Sample Verification Probes (Query Faces & Top Predictions)",
                  fontsize=12, fontweight='bold', color='#ff77aa', pad=12)

    # Select 6 diverse test images
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    deep_rec = DeepMetricRecognizer()

    # Enroll gallery on first 3 images of each class
    enroll_crops, enroll_labels = [], []
    test_probes = []
    for cls in classes:
        cls_dir = os.path.join(DATA_DIR, cls)
        imgs = sorted(glob.glob(os.path.join(cls_dir, '*.*')))
        for idx, p in enumerate(imgs):
            bgr = cv2.imread(p)
            if bgr is not None:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                    c = bgr[y:y+h, x:x+w]
                else:
                    c = bgr
                crop_bgr = cv2.resize(c, (128, 128))
                if idx < 3:
                    enroll_crops.append(crop_bgr)
                    enroll_labels.append(cls)
                else:
                    test_probes.append((crop_bgr, cls))

    deep_rec.fit(enroll_crops, enroll_labels)

    # Sub-gridspec inside Panel 4 for 6 images (2 rows x 3 cols)
    sub_gs = ax4.get_subplotspec().subgridspec(2, 3, wspace=0.25, hspace=0.45)
    for p_idx, (p_crop, true_lbl) in enumerate(test_probes[:6]):
        sub_ax = fig.add_subplot(sub_gs[p_idx // 3, p_idx % 3])
        pred = deep_rec.predict_one(p_crop)
        pred_lbl = pred['raw_candidate']
        conf = pred['confidence']
        is_correct = (pred_lbl == true_lbl)

        rgb_disp = cv2.cvtColor(p_crop, cv2.COLOR_BGR2RGB)
        sub_ax.imshow(rgb_disp)
        border_color = '#00ff88' if is_correct else '#ff0055'
        for spine in sub_ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

        title_color = '#00ff88' if is_correct else '#ff5577'
        clean_pred = pred_lbl.split('-')[0].capitalize()
        clean_true = true_lbl.split('-')[0].capitalize()
        sub_ax.set_title(f"True: {clean_true}\nPred: {clean_pred} ({conf:.0f}%)",
                         fontsize=8, fontweight='bold', color=title_color)
        sub_ax.set_xticks([])
        sub_ax.set_yticks([])

    fig.suptitle("Face Recognition System Benchmark: Local Texture vs Subspace vs Deep Metric Embeddings",
                 fontsize=15, fontweight='bold', color='white', y=0.98)

    save_path = os.path.join(FIGURES_DIR, 'face_recognition_dashboard.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n[OK] Dashboard successfully created at: {save_path}")


if __name__ == '__main__':
    generate_dashboard()
