"""
Diagnostic Visualization Dashboard for Gender Image Classification.

Generates a publication-quality 4-panel figure (figures/gender_classification_dashboard.png):
1. Normalized Confusion Matrix (2x2) with counts and percentages.
2. ROC Curve & Precision-Recall Curve with AUC scores.
3. Training & Validation Curves (Loss and Accuracy across epochs).
4. Qualitative Test Predictions Gallery with confidence scores and edge-case auditing.
"""

import os
import sys
import io
import json

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc, average_precision_score


def generate_dashboard(
    eval_json_path: str = "data/eval_results.json",
    output_path: str = "figures/gender_classification_dashboard.png"
):
    print("=" * 70)
    print("PHASE 3: GENERATING COMPUTER VISION DIAGNOSTIC DASHBOARD")
    print("=" * 70)

    if not os.path.exists(eval_json_path):
        raise FileNotFoundError(f"Evaluation results not found at {eval_json_path}")

    with open(eval_json_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    y_test = np.array(res['y_test'])
    y_pred = np.array(res['y_pred'])
    y_probs = np.array(res['y_probs'])
    test_paths = res['test_paths']
    classes = ['Men', 'Women']

    # Visual Theme
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams['font.sans-serif'] = 'Segoe UI, DejaVu Sans, Arial, Helvetica'

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

    # -------------------------------------------------------------
    # Panel 1: Normalized Confusion Matrix
    # -------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    annot = np.empty_like(cm, dtype=object)
    for i in range(len(classes)):
        for j in range(len(classes)):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    sns.heatmap(
        cm_norm, annot=annot, fmt='', cmap="Blues", cbar=True,
        xticklabels=classes, yticklabels=classes,
        ax=ax1, linewidths=1.5, linecolor='white'
    )
    ax1.set_title(f"Panel 1: Normalized Confusion Matrix\n(Held-out Test Set, N={len(y_test)})",
                  fontsize=14, fontweight='bold', pad=12)
    ax1.set_xlabel("Predicted Label", fontsize=12, labelpad=8)
    ax1.set_ylabel("True Label", fontsize=12, labelpad=8)

    # -------------------------------------------------------------
    # Panel 2: ROC & PR Curves
    # -------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)

    ax2.plot(fpr, tpr, color='#0275d8', lw=2.8, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    ax2.plot(recall, precision, color='#5cb85c', lw=2.8, ls='-.', label=f'PR Curve (AP = {pr_auc:.3f})')
    ax2.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Random Guess (AUC = 0.500)')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("False Positive Rate / Recall", fontsize=12, labelpad=8)
    ax2.set_ylabel("True Positive Rate / Precision", fontsize=12, labelpad=8)
    ax2.set_title(f"Panel 2: ROC & Precision-Recall Curves\n(Model: {res['best_model_name']})",
                  fontsize=14, fontweight='bold', pad=12)
    ax2.legend(loc="lower right", frameon=True, facecolor='white', framealpha=0.9)

    # -------------------------------------------------------------
    # Panel 3: Training & Validation Learning Curves
    # -------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    epochs = np.arange(1, len(res['train_acc_history']) + 1)

    ax3.plot(epochs, res['train_acc_history'], 'o-', color='#0275d8', lw=2.2, label='Train Accuracy')
    ax3.plot(epochs, res['val_acc_history'], 's--', color='#5cb85c', lw=2.2, label='Val Accuracy')
    ax3.plot(epochs, res['train_loss_history'], '^:', color='#d9534f', lw=1.8, label='Train Loss')
    ax3.plot(epochs, res['val_loss_history'], 'v-', color='#f0ad4e', lw=1.8, label='Val Loss')

    ax3.set_xlabel("Epoch", fontsize=12, labelpad=8)
    ax3.set_ylabel("Metric Value", fontsize=12, labelpad=8)
    ax3.set_title("Panel 3: Transfer Learning Curves (15 Epochs)\n(Data Augmentation & Frozen MobileNetV2 Backbone)",
                  fontsize=14, fontweight='bold', pad=12)
    ax3.legend(loc="center right", frameon=True, facecolor='white', framealpha=0.9)
    ax3.set_xticks(epochs)

    # -------------------------------------------------------------
    # Panel 4: Test Sample Predictions Gallery
    # -------------------------------------------------------------
    # Embedded 2x4 sub-grid inside panel 4
    sub_gs = gs[1, 1].subgridspec(2, 4, wspace=0.15, hspace=0.35)
    
    # Select 8 representative images (4 Men, 4 Women)
    sample_indices = []
    men_indices = np.where(y_test == 0)[0][:4]
    women_indices = np.where(y_test == 1)[0][:4]
    sample_indices.extend(men_indices)
    sample_indices.extend(women_indices)

    for idx, sample_i in enumerate(sample_indices):
        sub_ax = fig.add_subplot(sub_gs[idx // 4, idx % 4])
        img_p = test_paths[sample_i]
        true_lbl = classes[y_test[sample_i]]
        pred_lbl = classes[y_pred[sample_i]]
        conf = y_probs[sample_i] if pred_lbl == 'Women' else (1.0 - y_probs[sample_i])

        is_correct = (true_lbl == pred_lbl)
        border_color = '#5cb85c' if is_correct else '#d9534f'

        try:
            with Image.open(img_p) as im:
                sub_ax.imshow(im)
        except Exception:
            sub_ax.text(0.5, 0.5, "Image", ha='center', va='center')

        sub_ax.set_xticks([])
        sub_ax.set_yticks([])
        for spine in sub_ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3.0)

        status_txt = "OK" if is_correct else "ERR"
        sub_ax.set_title(f"Pred: {pred_lbl}\n({conf*100:.0f}%) [{status_txt}]",
                         fontsize=9.5, fontweight='bold', color=border_color, pad=4)

    fig.text(0.75, 0.485, "Panel 4: Sample Test Inferences (Green=Correct, Red=Error)",
             fontsize=13, fontweight='bold', ha='center')

    plt.suptitle("Gender Face Classification - Diagnostic Dashboard (MobileNetV2)",
                 fontsize=18, fontweight='bold', y=0.98)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Dashboard saved successfully to: {output_path}")


if __name__ == "__main__":
    generate_dashboard()
