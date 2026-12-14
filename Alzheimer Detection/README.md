# Alzheimer Disease Detection: Neuroimaging Biomarkers & Target Leakage Audit

Clinical multi-class diagnostic framework classifying Alzheimer's progression stages (`CN` = Cognitive Normal, `LMCI` = Late Mild Cognitive Impairment, `AD` = Alzheimer's Disease) using the official Alzheimer's Disease Neuroimaging Initiative (ADNI) dataset.

## Clinical Background & The "100% Accuracy" Pitfall

The reference repository claimed: *"The Random Forest classifier achieves 100% accuracy on both the training and test sets."*

### Why this claim is scientifically invalid (Target Leakage):
- The model included clinical screening scores such as `CDRSB` (Clinical Dementia Rating Sum of Boxes) and `MMSE`.
- In clinical practice, `CDRSB` is the **diagnostic criterion itself** used by neurologists to label a patient as normal (`CDRSB = 0`) versus demented (`CDRSB >= 4.5`).
- Using `CDRSB` to predict Alzheimer's is a tautology: it predicts the diagnosis using the doctor's already completed diagnosis.

### Our Solution (Dual-Experiment Benchmark):
1. **Experiment A (Target Leakage Replication)**: Replicates the 100% tautology to demonstrate the leakage mechanism mathematically.
2. **Experiment B (True Biological Neuroimaging AI)**: Evaluates whether Machine Learning can predict Alzheimer's and its precursor (LMCI) using **strictly objective 3D-MRI brain morphometry** (Hippocampus volume, Entorhinal cortical thickness, Ventricular enlargement), **ApoE4 genetics**, and demographics.

## Dataset Structure

The dataset (`data/adni_data.xlsx`, 1,737 patient visits) contains 3 sheets:
- `Diagnosis target`: Diagnostic labels (`CN`, `LMCI`, `AD`) and cerebral FDG-PET metabolic rates.
- `Cognitive score`: Clinical test batteries (`CDRSB`, `ADAS11`, `ADAS13`, `MMSE`, `RAVLT`).
- `Data`: Patient demographics, ApoE4 allele carrier status, and 361 volumetric/cortical thickness MRI measurements.

## Directory Structure

```
Alzheimer Detection/
├── data/
│   ├── adni_data.xlsx              # ADNI dataset (1,737 records)
│   └── alzheimer_benchmark.json
├── figures/
│   ├── eda_adni_biomarkers.png
│   └── alzheimer_dashboard.png
├── src/
│   ├── __init__.py
│   ├── eda.py                      # Neurobiologische EDA: Hippocampus-Atrophie, Ventrikel & ApoE4
│   ├── pipeline.py                 # Data fusion, leakage separation & Scikit-Learn pipelines
│   ├── train.py                    # 5-Fold CV: Leakage vs Pure Biological Neuroimaging
│   └── visualize.py                # 4-panel publication-grade dashboard
├── README.md
└── requirements.txt
```

## How to Run

Execute using the project virtual environment:
```powershell
# 1. Exploratory Data Analysis & Biomarker Inspection
python src/eda.py

# 2. Benchmark Pipeline (Leakage vs Biological MRI)
python src/train.py

# 3. Generate Diagnostic Dashboard
python src/visualize.py
```
