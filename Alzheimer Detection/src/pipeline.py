"""
Pipeline & Feature Engineering for Alzheimer's Disease Detection (ADNI Cohort).
Implements:
1. Multi-sheet data fusion on Patient ID (RID)
2. Robust numerical coercion for all 360+ neuroimaging morphometric brain columns
3. Automated removal of completely unobserved (100% NaN) MRI columns
4. Separation into two feature paradigms:
   - Experiment A (Target Leakage): Includes CDRSB, ADAS, MMSE (reproducing the 100% tautology)
   - Experiment B (True Biological AI): Strictly objective 3D-MRI brain volumes, cortical thickness, ApoE4 genetics & demographics
5. Scikit-Learn Preprocessing Pipelines (Median Imputation + Scaling + One-Hot Encoding)
"""

import os
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def load_and_preprocess_adni(excel_path):
    """
    Loads and merges the 3 ADNI sheets.
    Filters to the 3 progression cohorts: CN, LMCI, AD.
    Coerces all 360+ brain morphometric columns into float64, converting strings/blanks to NaN.
    Drops columns that are 100% unobserved NaN.
    Returns clean DataFrames for Experiment A (with cognitive scores)
    and Experiment B (pure neuroimaging MRI + genetics).
    """
    xl = pd.ExcelFile(excel_path)
    df_diag = xl.parse('Diagnosis target')
    df_cog = xl.parse('Cognitive score')
    df_data = xl.parse('Data')

    # Merge on patient RID
    merged = pd.merge(df_diag, df_cog, on='RID', how='inner', suffixes=('', '_cog'))
    merged = pd.merge(merged, df_data, on='RID', how='inner', suffixes=('', '_data'))

    # Filter to main 3 diagnostic groups
    target_stages = ['CN', 'LMCI', 'AD']
    df = merged[merged['Diagnosis'].isin(target_stages)].copy()

    # Drop duplicated or uninformative identifier columns
    drop_cols = [c for c in df.columns if 'RID' in c or 'Test_data' in c]
    df = df.drop(columns=drop_cols)

    # Coerce numerical columns (handling string artifacts in FreeSurfer MRI columns)
    true_cat_cols = ['Gender', 'Ethnicity', 'Race', 'Marital_status']
    for col in df.columns:
        if col not in true_cat_cols and col != 'Diagnosis':
            df[col] = pd.to_numeric(df[col], errors='coerce')
        elif col in true_cat_cols:
            df[col] = df[col].astype(str)

    # Drop columns that are entirely NaN
    df = df.dropna(axis=1, how='all')

    # Encode Target
    stage_mapping = {'CN': 0, 'LMCI': 1, 'AD': 2}
    y = df['Diagnosis'].map(stage_mapping).values
    class_names = ['Cognitive Normal (CN)', 'Mild Impairment (LMCI)', 'Alzheimer Disease (AD)']

    # Identify cognitive screening scores (the source of target leakage)
    cognitive_cols = ['CDRSB', 'ADAS11', 'ADAS13', 'MMSE', 'RAVLT_immediate',
                      'RAVLT_learning', 'RAVLT_forgetting', 'RAVLT_perc_forgetting']

    # Experiment A features (ALL features including cognitive scores)
    X_leakage = df.drop(columns=['Diagnosis'])

    # Experiment B features (PURE BIOLOGICAL: Exclude all diagnostic cognitive test scores)
    X_biological = df.drop(columns=['Diagnosis'] + [c for c in cognitive_cols if c in df.columns])

    return X_leakage, X_biological, y, class_names


def build_preprocessor(df_features):
    """
    Constructs a ColumnTransformer for numerical & categorical columns.
    Numerical (350+ MRI/Bio features): Median Imputation + StandardScaler
    Categorical (Demographics): Frequent Imputation + OneHotEncoder
    """
    num_cols = df_features.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = [c for c in ['Gender', 'Ethnicity', 'Race', 'Marital_status'] if c in df_features.columns]

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipe, num_cols),
            ('cat', cat_pipe, cat_cols)
        ],
        remainder='drop'
    )
    return preprocessor, num_cols, cat_cols
