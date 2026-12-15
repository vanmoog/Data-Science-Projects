"""
Visualization Script: Generates 4-panel diagnostic dashboard for Eye Disease Detection:
figures/eye_disease_dashboard.png
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_PATH = os.path.join(BASE_DIR, 'data', 'eye_disease_benchmark.json')
CACHE_DIR = os.path.join(BASE_DIR, 'data', 'test_cache')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

CLASS_COLORS = {
    'bulging_eyes': '#ff0077',
    'cataracts': '#00d4ff',
    'crossed_eyes': '#ffaa00',
    'glaucoma': '#00ff88',
    'uveitis': '#ff4444'
}

DISPLAY_NAMES = {
    'bulging_eyes': 'Bulging Eyes\n(Exophthalmus)',
    'cataracts': 'Cataracts\n(Katarakt)',
    'crossed_eyes': 'Crossed Eyes\n(Strabismus)',
    'glaucoma': 'Glaucoma\n(Glaukom)',
    'uveitis': 'Uveitis\n(Entzündung)'
}


def generate_dashboard():
    print("=" * 70)
    print("GENERATING DIAGNOSTIC DASHBOARD: EYE DISEASE DETECTION")
    print("=" * 70)

    with open(BENCHMARK_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    classes = data['classes']
    y_true = np.array(data['y_true'])
    base_model_info = data['models']['baseline_embeddings']
    cnn_model_info = data['models']['fine_tuned_cnn']
    base_preds = np.array(base_model_info['predictions'])
    base_probs = np.array(base_model_info['probabilities'])
    curves = data['training_curves']

    x_test = np.load(os.path.join(CACHE_DIR, 'x_test.npy'))

    plt.style.use('dark_background')
    fig, axs = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(hspace=0.32, wspace=0.26)

    # -------------------------------------------------------------
    # PANEL 1: Confusion Matrix (Top Performer: Embeddings + LogReg - 86% Acc)
    # -------------------------------------------------------------
    ax1 = axs[0, 0]
    cm = confusion_matrix(y_true, base_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    labels_display = [DISPLAY_NAMES[c] for c in classes]

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='magma', cbar=False,
                xticklabels=labels_display, yticklabels=labels_display,
                ax=ax1, linewidths=1.5, linecolor='#1f2937', annot_kws={'size': 11, 'weight': 'bold'})
    ax1.set_title(f"Panel 1: Normalized Confusion Matrix (Test N = 50)\nTop Performer: {base_model_info['accuracy_pct']:.1f}% Accuracy | {base_model_info['macro_f1_pct']:.1f}% Macro F1",
                  fontsize=12, fontweight='bold', color='#00d4ff', pad=12)
    ax1.set_xlabel("Predicted Medical Diagnosis", fontsize=11, fontweight='bold', color='white')
    ax1.set_ylabel("True Pathological Diagnosis", fontsize=11, fontweight='bold', color='white')
    ax1.tick_params(colors='white', labelsize=9)

    # -------------------------------------------------------------
    # PANEL 2: Multi-Class One-vs-Rest ROC Curves
    # -------------------------------------------------------------
    ax2 = axs[0, 1]
    y_bin = label_binarize(y_true, classes=list(range(len(classes))))

    for i, cls_name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], base_probs[:, i])
        roc_auc = auc(fpr, tpr)
        clean_name = DISPLAY_NAMES[cls_name].split('\n')[0]
        ax2.plot(fpr, tpr, color=CLASS_COLORS[cls_name], linewidth=2.5,
                 label=f"{clean_name} (AUC = {roc_auc:.3f})")

    ax2.plot([0, 1], [0, 1], color='#64748b', linestyle='--', linewidth=1.5, label='Random Chance (AUC = 0.500)')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight='bold', color='white')
    ax2.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight='bold', color='white')
    ax2.set_title(f"Panel 2: One-vs-Rest ROC Curves Across Diseases\nMacro-Average ROC-AUC: {base_model_info['roc_auc_pct']:.1f}%",
                  fontsize=12, fontweight='bold', color='#00ff88', pad=12)
    ax2.legend(loc='lower right', framealpha=0.35, fontsize=8.5)
    ax2.grid(True, linestyle=':', alpha=0.3)
    ax2.tick_params(colors='white')

    # -------------------------------------------------------------
    # PANEL 3: Training Convergence & Overfitting Diagnostics
    # -------------------------------------------------------------
    ax3 = axs[1, 0]
    epochs = curves['epochs']
    t_loss = curves['train_loss']
    v_loss = curves['val_loss']
    t_acc = [a * 100.0 for a in curves['train_accuracy']]
    v_acc = [a * 100.0 for a in curves['val_accuracy']]

    color_loss = '#ff5577'
    color_acc = '#00d4ff'

    ax3_acc = ax3.twinx()

    p1, = ax3.plot(epochs, t_loss, color=color_loss, linestyle='-', linewidth=2.2, label='Train Loss')
    p2, = ax3.plot(epochs, v_loss, color=color_loss, linestyle='--', linewidth=2.2, label='Val Loss')

    p3, = ax3_acc.plot(epochs, t_acc, color=color_acc, linestyle='-', linewidth=2.2, label='Train Acc (%)')
    p4, = ax3_acc.plot(epochs, v_acc, color=color_acc, linestyle='--', linewidth=2.2, label='Val Acc (%)')

    # Mark transition between Phase 1 (Warmup) and Phase 2 (Fine-Tuning)
    ax3.axvline(15, color='#ffaa00', linestyle=':', linewidth=2, label='Phase 2: Fine-Tuning Start')

    ax3.set_xlabel("Epochs", fontsize=11, fontweight='bold', color='white')
    ax3.set_ylabel("Sparse Categorical Crossentropy Loss", fontsize=11, fontweight='bold', color=color_loss)
    ax3_acc.set_ylabel("Accuracy (%)", fontsize=11, fontweight='bold', color=color_acc)
    ax3.tick_params(colors='white')
    ax3_acc.tick_params(colors='white')

    lines = [p1, p2, p3, p4]
    ax3.legend(lines, [l.get_label() for l in lines], loc='center right', framealpha=0.35, fontsize=8.5)
    ax3.set_title("Panel 3: Transfer Learning Curves (Warmup vs Domain Fine-Tuning)\nShows Small-Sample Overfitting Trade-Off (N = 196 Train Images)",
                  fontsize=12, fontweight='bold', color='#ffaa00', pad=12)
    ax3.grid(True, linestyle=':', alpha=0.25)

    # -------------------------------------------------------------
    # PANEL 4: Qualitative Clinical Test Cases
    # -------------------------------------------------------------
    ax4 = axs[1, 1]
    ax4.axis('off')
    ax4.set_title("Panel 4: Clinical Test Probes (Sample Inferences on Unseen Patients)",
                  fontsize=12, fontweight='bold', color='#ff77aa', pad=12)

    # Select 6 diverse test samples
    sample_indices = [0, 1, 2, 7, 13, 20]
    sub_gs = ax4.get_subplotspec().subgridspec(2, 3, wspace=0.22, hspace=0.42)

    for p_idx, s_idx in enumerate(sample_indices):
        sub_ax = fig.add_subplot(sub_gs[p_idx // 3, p_idx % 3])
        test_img = (x_test[s_idx]).astype(np.uint8)
        true_cls_idx = y_true[s_idx]
        pred_cls_idx = base_preds[s_idx]
        conf_pct = base_probs[s_idx, pred_cls_idx] * 100.0

        is_correct = (true_cls_idx == pred_cls_idx)
        border_color = '#00ff88' if is_correct else '#ff0055'

        sub_ax.imshow(test_img)
        for spine in sub_ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

        true_lbl = DISPLAY_NAMES[classes[true_cls_idx]].split('\n')[0]
        pred_lbl = DISPLAY_NAMES[classes[pred_cls_idx]].split('\n')[0]
        title_color = '#00ff88' if is_correct else '#ff5577'
        sub_ax.set_title(f"True: {true_lbl}\nPred: {pred_lbl} ({conf_pct:.0f}%)",
                         fontsize=8, fontweight='bold', color=title_color)
        sub_ax.set_xticks([])
        sub_ax.set_yticks([])

    fig.suptitle("Clinical Eye Disease Detection System: 5-Class Transfer Learning Diagnostic Dashboard",
                 fontsize=15, fontweight='bold', color='white', y=0.98)

    save_path = os.path.join(FIGURES_DIR, 'eye_disease_dashboard.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n[OK] Dashboard successfully created at: {save_path}")


if __name__ == '__main__':
    generate_dashboard()
