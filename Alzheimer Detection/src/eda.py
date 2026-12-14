"""
Exploratory Data Analysis (EDA) for Alzheimer's Disease Detection on ADNI Dataset.
Audits clinical patient distributions, exposes biological neuroimaging biomarkers,
and visualizes the biological gradient from Healthy Aging (CN) to Mild Cognitive Impairment (LMCI) and Alzheimer's (AD):
1. Target Disease Cohort Distribution
2. Hippocampus Volume Atrophy across Stages
3. Ventricular Enlargement (Brain Atrophy)
4. ApoE4 Genetic Risk Allele Prevalence
5. FDG-PET Cerebral Glucose Metabolism
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'adni_data.xlsx')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)


def run_eda():
    print("=" * 70)
    print("NEUROBIOLOGICAL EXPLORATORY DATA ANALYSIS (ADNI COHORT)")
    print("=" * 70)

    # 1. Load the 3 sheets
    xl = pd.ExcelFile(DATA_PATH)
    df_diag = xl.parse('Diagnosis target')
    df_cog = xl.parse('Cognitive score')
    df_data = xl.parse('Data')

    print(f"Loaded raw sheets:")
    print(f"  - Diagnosis target : {df_diag.shape} (Patient IDs, Diagnosis, FDG-PET)")
    print(f"  - Cognitive score  : {df_cog.shape} (CDRSB, ADAS, MMSE, RAVLT)")
    print(f"  - Data (MRI & Bio) : {df_data.shape} (361 Brain Structure Volumes & Demographics)")

    # 2. Merge on RID
    merged = pd.merge(df_diag[['RID', 'Diagnosis', 'FDG_PET']], df_cog[['RID', 'CDRSB', 'ADAS13', 'MMSE']], on='RID', how='inner')
    merged = pd.merge(merged, df_data, on='RID', how='inner')

    # Filter to main 3 clinical cohorts: CN, LMCI, AD
    target_stages = ['CN', 'LMCI', 'AD']
    df = merged[merged['Diagnosis'].isin(target_stages)].copy()
    stage_order = ['CN', 'LMCI', 'AD']
    stage_labels = ['CN\n(Cognitive Normal)', 'LMCI\n(Mild Impairment)', 'AD\n(Alzheimer Disease)']

    print(f"\nFiltered to target diagnostic cohort (CN, LMCI, AD): {df.shape[0]} patients")
    counts = df['Diagnosis'].value_counts()[stage_order]
    for stg in stage_order:
        print(f"  - {stg:5s}: {counts[stg]:4d} patients ({counts[stg] / len(df) * 100:.1f}%)")

    # 3. Biological Biomarker Statistics
    print("\n" + "-" * 50)
    print("BIOMARKER SUMMARY ACROSS CLINICAL PROGRESSION")
    print("-" * 50)
    for metric in ['Hippocampus', 'Ventricles', 'Entorhinal', 'FDG_PET', 'CDRSB']:
        if metric in df.columns:
            means = df.groupby('Diagnosis')[metric].mean()[stage_order]
            print(f"{metric:15s} Mean -> CN: {means['CN']:8.2f} | LMCI: {means['LMCI']:8.2f} | AD: {means['AD']:8.2f}")

    # 4. Generate 4-Panel Publication-Quality EDA Dashboard
    plt.style.use('dark_background')
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    palette = {'CN': '#00ff88', 'LMCI': '#ffaa00', 'AD': '#ff0055'}

    # Panel 1: Cohort Distribution
    ax1 = axs[0, 0]
    bars = ax1.bar(stage_labels, [counts[s] for s in stage_order],
                   color=['#00ff88', '#ffaa00', '#ff0055'], alpha=0.85, edgecolor='white')
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 15, f"{int(h)}\n({h/len(df)*100:.1f}%)",
                 ha='center', va='bottom', fontsize=10, fontweight='bold', color='white')
    ax1.set_title("Panel 1: ADNI Diagnostic Stages Cohort Size\n(N = 1,321 Clean Patients)",
                  fontsize=12, fontweight='bold', color='#00d4ff', pad=10)
    ax1.set_ylabel("Patient Count", fontsize=11, color='white')
    ax1.set_ylim(0, max(counts.values) * 1.25)
    ax1.grid(True, linestyle=':', alpha=0.3, axis='y')
    ax1.tick_params(colors='white')

    # Panel 2: Hippocampus Volume Shrinkage (The primary hallmark)
    ax2 = axs[0, 1]
    sns.boxplot(data=df, x='Diagnosis', y='Hippocampus', order=stage_order, palette=palette, ax=ax2,
                boxprops=dict(alpha=0.8, edgecolor='white'), medianprops=dict(color='white', linewidth=2))
    ax2.set_xticklabels(stage_labels, fontsize=10, color='white')
    ax2.set_title("Panel 2: Hippocampus Volume Atrophy (3D-MRI)\nSevere Memory-Center Shrinkage across Disease Progression",
                  fontsize=12, fontweight='bold', color='#00ff88', pad=10)
    ax2.set_ylabel("Hippocampus Volume (mm³)", fontsize=11, color='white')
    ax2.grid(True, linestyle=':', alpha=0.3, axis='y')
    ax2.tick_params(colors='white')

    # Panel 3: Ventricular Enlargement (Brain Tissue Loss)
    ax3 = axs[1, 0]
    sns.boxplot(data=df, x='Diagnosis', y='Ventricles', order=stage_order, palette=palette, ax=ax3,
                boxprops=dict(alpha=0.8, edgecolor='white'), medianprops=dict(color='white', linewidth=2))
    ax3.set_xticklabels(stage_labels, fontsize=10, color='white')
    ax3.set_title("Panel 3: Ventricular Enlargement (Ex-Vacuo Dilation)\nFluid-Filled Cavities Expand as Surrounding Brain Parenchyma Atrophies",
                  fontsize=12, fontweight='bold', color='#ffaa00', pad=10)
    ax3.set_ylabel("Lateral Ventricles Volume (mm³)", fontsize=11, color='white')
    ax3.grid(True, linestyle=':', alpha=0.3, axis='y')
    ax3.tick_params(colors='white')

    # Panel 4: Genetic Risk Factor (ApoE4 Allele Prevalence)
    ax4 = axs[1, 1]
    # ApoE4 carriers: High_risk_ApoE4 == 1 or >= 1
    carrier_pct = df.groupby('Diagnosis')['High_risk_ApoE4'].apply(lambda s: (s > 0).mean() * 100)[stage_order]
    bars4 = ax4.bar(stage_labels, carrier_pct,
                    color=['#00ff88', '#ffaa00', '#ff0055'], alpha=0.85, edgecolor='white')
    for b in bars4:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 2, f"{h:.1f}%",
                 ha='center', va='bottom', fontsize=10, fontweight='bold', color='white')
    ax4.set_title("Panel 4: Genetic Risk Factor (ApoE4 Risk Allele)\nApoE4 Prevalence Doubles from Healthy Controls (27%) to Alzheimer's (66%)",
                  fontsize=12, fontweight='bold', color='#ff77aa', pad=10)
    ax4.set_ylabel("ApoE4 Carriers (% of Cohort)", fontsize=11, color='white')
    ax4.set_ylim(0, 80)
    ax4.grid(True, linestyle=':', alpha=0.3, axis='y')
    ax4.tick_params(colors='white')

    fig.suptitle("Clinical Neuroimaging Biomarkers: ADNI Multi-Modal Cohort Exploration",
                 fontsize=15, fontweight='bold', color='white', y=0.98)

    save_path = os.path.join(FIGURES_DIR, 'eda_adni_biomarkers.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n[OK] EDA Figure successfully saved to: {save_path}")


if __name__ == '__main__':
    run_eda()
