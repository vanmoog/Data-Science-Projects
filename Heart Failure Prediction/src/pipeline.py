"""
Scikit-Learn Pipeline Modul fuer Heart Failure Prediction.
Kapselt Feature-Engineering, Normalisierung und Klassifikatoren.
Ermoeglicht den strikten Ausschluss von Target Leakage ('time').
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


class HeartFailureFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Erstellt klinisch fundierte Risikomarker fuer Kardiologie-Patienten:
    1. Low_EF_Risk: Ejection Fraction < 35% (schwere linksventrikulaere Dysfunktion)
    2. High_Creatinine_Risk: Serum-Kreatinin >= 1.4 mg/dL (Nierenfunktionsstoerung)
    3. Cardio_Renal_Syndrome: Kombination aus Herz- und Nierenversagen (akute Todesgefahr)
    """
    def __init__(self, ef_threshold: float = 35.0, creatinine_threshold: float = 1.4):
        self.ef_threshold = ef_threshold
        self.creatinine_threshold = creatinine_threshold

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        low_ef = (X["ejection_fraction"] < self.ef_threshold).astype(float)
        high_creat = (X["serum_creatinine"] >= self.creatinine_threshold).astype(float)
        
        X["Low_EF_Risk"] = low_ef
        X["High_Creatinine_Risk"] = high_creat
        X["Cardio_Renal_Syndrome"] = (low_ef * high_creat).astype(float)
        return X


def build_preprocessor(include_time: bool = False) -> ColumnTransformer:
    """
    Baut den ColumnTransformer:
    - Kontinuierliche Laborwerte werden mit StandardScaler z-standardisiert
    - Vorerkrankungen und abgeleitete Risikoflags werden direkt durchgereicht (passthrough)
    - Wenn include_time=False, wird das Leaked Feature 'time' strikt verworfen
    """
    num_features = [
        "age",
        "creatinine_phosphokinase",
        "ejection_fraction",
        "platelets",
        "serum_creatinine",
        "serum_sodium"
    ]
    
    if include_time:
        num_features.append("time")

    bin_features = [
        "anaemia",
        "diabetes",
        "high_blood_pressure",
        "sex",
        "smoking",
        "Low_EF_Risk",
        "High_Creatinine_Risk",
        "Cardio_Renal_Syndrome"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("bin", "passthrough", bin_features)
        ],
        remainder="drop"
    )
    return preprocessor


def build_heart_failure_pipeline(classifier=None, include_time: bool = False) -> Pipeline:
    """
    Erstellt die vollstaendige Machine-Learning-Pipeline.
    Standardmaessig OHNE 'time', um ein echtes Notaufnahme-Triage-Modell zu gewaehrleisten.
    """
    if classifier is None:
        classifier = LogisticRegression(class_weight="balanced", random_state=42)

    pipeline = Pipeline(steps=[
        ("engineer", HeartFailureFeatureEngineer()),
        ("preprocessor", build_preprocessor(include_time=include_time)),
        ("classifier", classifier)
    ])
    return pipeline


def get_feature_names(include_time: bool = False) -> list:
    """Gibt die Feature-Namen nach dem Preprocessing zurueck."""
    names = [
        "age",
        "creatinine_phosphokinase",
        "ejection_fraction",
        "platelets",
        "serum_creatinine",
        "serum_sodium"
    ]
    if include_time:
        names.append("time")
    names.extend([
        "anaemia",
        "diabetes",
        "high_blood_pressure",
        "sex",
        "smoking",
        "Low_EF_Risk",
        "High_Creatinine_Risk",
        "Cardio_Renal_Syndrome"
    ])
    return names
