"""
Visualization Script: Generates 4-panel publication-grade diagnostic dashboard:
figures/alzheimer_dashboard.png
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'adni_data.xlsx')
BENCHMARK_PATH = os.path.join(BASE_DIR, 'data', 'alzheimer_benchmark.json')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

from pipeline import load_and_preprocess_adni


def generate_dashboard():
    print("=" * 70)
    print("GENERATING DIAGNOSTIC DASHBOARD: ALZHEIMER DETECTION")
    print("=" * 70)

    with open(BENCHMARK_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    classes = data['classes']
    exp_a = data['experiment_a_leakage']
    exp_b = data['experiment_b_biological']
    cm = np.array(exp_b['confusion_matrix'])
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Load raw data for anatomical scatter plot
    _, X_bio, y, _ = load_and_preprocess_adni(DATA_PATH)

    plt.style.use('dark_background')
    fig, axs = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(hspace=0.32, wspace=0.25)

    display_classes = ['CN\n(Normal)', 'LMCI\n(Mild Impairment)', 'AD\n(Alzheimer)']

    # -------------------------------------------------------------
    # PANEL 1: Normalized Confusion Matrix (Biological Model)
    # -------------------------------------------------------------
    ax1 = axs[0, 0]
    best_m = exp_b['models'][exp_b['best_model_key']]
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', cbar=False,
                xticklabels=display_classes, yticklabels=display_classes,
                ax=ax1, linewidths=1.5, linecolor='#1f2937', annot_kws={'size': 13, 'weight': 'bold'})
    ax1.set_title(f"Panel 1: Biological MRI Confusion Matrix (N = {data['n_samples']} Patients)\nTop Model: {best_m['name']} | Accuracy: {best_m['accuracy_pct']:.1f}% | ROC-AUC: {best_m['roc_auc_pct']:.1f}%",
                  fontsize=12, fontweight='bold', color='#00d4ff', pad=12)
    ax1.set_xlabel("Predicted Clinical Stage", fontsize=11, fontweight='bold', color='white')
    ax1.set_ylabel("True Pathological Stage", fontsize=11, fontweight='bold', color='white')
    ax1.tick_params(colors='white', labelsize=10)

    # -------------------------------------------------------------
    # PANEL 2: Top 10 Objective Neuroimaging Biomarkers
    # -------------------------------------------------------------
    ax2 = axs[0, 1]
    top_feats = list(exp_b['top_biomarkers'].items())[:10]
    # Clean display names
    clean_names = []
    for k, v in top_feats:
        name = k.replace('Cortical Thickness Average of ', 'Thickness: ')
        name = name.replace('Volume (WM Parcellation) of ', 'Volume: ')
        clean_names.append(name)

    importances = [v * 100 for k, v in top_feats]
    y_pos = np.arange(len(clean_names))

    bars2 = ax2.barh(y_pos, importances[::-1], color='#00ff88', alpha=0.85, edgecolor='white')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(clean_names[::-1], fontsize=9.5, color='white')
    ax2.set_xlabel("Feature Importance (%)", fontsize=11, fontweight='bold', color='white')
    ax2.set_title("Panel 2: Top 10 Objective Brain Biomarkers (Random Forest)\nEntorhinal Cortex & Hippocampus Identified as Primary Pathological Drivers",
                  fontsize=12, fontweight='bold', color='#00ff88', pad=12)
    ax2.grid(True, linestyle=':', alpha=0.3, axis='x')
    ax2.tick_params(colors='white')

    # -------------------------------------------------------------
    # PANEL 3: Target Leakage vs. Biological Reality
    # -------------------------------------------------------------
    ax3 = axs[1, 0]
    comparisons = [
        ("Target Leakage\n(with CDRSB)", exp_a['accuracy_pct'], '#ff0055', 'Tautology: Uses doctor\'s score to predict doctor\'s diagnosis'),
        ("Biological MRI AI\n(Gradient Boosting)", exp_b['models']['gradient_boosting']['accuracy_pct'], '#00ff88', 'Real AI: Predicts disease solely from 3D brain scans'),
        ("Biological MRI AI\n(Random Forest)", exp_b['models']['random_forest']['accuracy_pct'], '#00d4ff', 'Real AI: 360 morphometric regions & ApoE4'),
        ("Random Chance\n(3-Class Baseline)", 33.33, '#64748b', 'Random guess expectation')
    ]

    x_idx = np.arange(len(comparisons))
    acc_values = [c[1] for c in comparisons]
    bar_colors = [c[2] for c in comparisons]

    bars3 = ax3.bar(x_idx, acc_values, width=0.55, color=bar_colors, alpha=0.85, edgecolor='white')
    for b in bars3:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%",
                 ha='center', va='bottom', fontsize=11, fontweight='bold', color='white')

    ax3.set_ylim(0, 105)
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels([c[0] for c in comparisons], fontsize=9.5, fontweight='bold', color='white')
    ax3.set_ylabel("5-Fold CV Accuracy (%)", fontsize=11, fontweight='bold', color='white')
    ax3.set_title("Panel 3: Scientific Audit (Target Leakage vs. Real Biological AI)\nExposing the 86.4% Tautology vs 62.4% Genuine Neuroimaging Prediction (ROC-AUC 79.1%)",
                  fontsize=12, fontweight='bold', color='#ffaa00', pad=12)
    ax3.grid(True, linestyle=':', alpha=0.3, axis='y')
    ax3.tick_params(colors='white')

    # -------------------------------------------------------------
    # PANEL 4: Anatomical Atrophy Trajectory (Hippocampus vs Entorhinal)
    # -------------------------------------------------------------
    ax4 = axs[1, 1]
    stage_colors = {0: '#00ff88', 1: '#ffaa00', 2: '#ff0055'}
    stage_labels = {0: 'Cognitive Normal (CN)', 1: 'Mild Impairment (LMCI)', 2: 'Alzheimer (AD)'}

    for s_idx in [0, 1, 2]:
        mask = (y == s_idx)
        ax4.scatter(X_bio.loc[mask, 'Hippocampus'], X_bio.loc[mask, 'Entorhinal'],
                    c=stage_colors[s_idx], label=stage_labels[s_idx],
                    alpha=0.6, edgecolors='none', s=35)

    ax4.set_xlabel("Hippocampus Volume (mm³)", fontsize=11, fontweight='bold', color='white')
    ax4.set_ylabel("Entorhinal Cortex Volume (mm³)", fontsize=11, fontweight='bold', color='white')
    ax4.set_title("Panel 4: Pathological Atrophy Trajectory (3D-MRI Morphometry)\nShows Continuous Biological Gradient from Healthy Controls to Dementia",
                  fontsize=12, fontweight='bold', color='#ff77aa', pad=12)
    ax4.legend(loc='lower right', framealpha=0.35, fontsize=9.5)
    ax4.grid(True, linestyle=':', alpha=0.3)
    ax4.tick_params(colors='white')

    fig.suptitle("ADNI Neuroimaging Benchmark: Clinical Machine Learning & Target Leakage Audit",
                 fontsize=15, fontweight='bold', color='white', y=0.98)

    save_path = os.path.join(FIGURES_DIR, 'alzheimer_dashboard.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n[OK] Dashboard successfully created at: {save_path}")


if __name__ == '__main__':
    generate_dashboard()
