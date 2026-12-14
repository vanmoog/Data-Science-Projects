"""
Scikit-Learn Pipeline Modul fuer Customer Churn.
Definiert Feature Engineering, ColumnTransformer und Gesamt-Pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Erstellt domain-spezifische Features fuer B2B SaaS Churn-Praediktion:
    1. Num_Sites_Risk: Flag fuer >= 11 Sites (stark erhoehter Churn-Schwellenwert)
    2. Sites_per_Year: Website-Expansionsrate im Verhaeltnis zur Kundenbeziehung
    3. Purchase_per_Site: Ausgabenintensitaet pro Website
    """
    def __init__(self, high_site_threshold: float = 11.0):
        self.high_site_threshold = high_site_threshold

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        
        # 1. Schwellenwert-Indikator fuer kritische Komplexitaet
        X["Num_Sites_Risk"] = (X["Num_Sites"] >= self.high_site_threshold).astype(float)
        
        # 2. Ratio-Features (mit Epsilon gegen Division durch 0)
        eps = 1e-5
        X["Sites_per_Year"] = X["Num_Sites"] / (X["Years"] + eps)
        X["Purchase_per_Site"] = X["Total_Purchase"] / (X["Num_Sites"] + eps)
        
        return X


def build_preprocessor() -> ColumnTransformer:
    """
    Erstellt den ColumnTransformer:
    - Numerische Features werden mit StandardScaler normalisiert (z-Score Standardisierung)
    - Binaere Features (Account_Manager, Num_Sites_Risk) werden direkt durchgereicht
    - Identifikatoren und Metadaten (Names, Company, Location, Onboard_date) werden verworfen
    """
    num_features = ["Age", "Total_Purchase", "Years", "Num_Sites", "Sites_per_Year", "Purchase_per_Site"]
    bin_features = ["Account_Manager", "Num_Sites_Risk"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("bin", "passthrough", bin_features)
        ],
        remainder="drop"  # Ignoriert Names, Company, Location, Onboard_date, Churn etc.
    )
    return preprocessor


def build_churn_pipeline(classifier=None) -> Pipeline:
    """
    Kombiniert Feature-Engineering, Skalierung und Klassifikator in einer Pipeline.
    Verhindert strikt jegliches Data Leakage bei Cross-Validation und Inferenz.
    """
    if classifier is None:
        classifier = LogisticRegression(class_weight="balanced", random_state=42)

    pipeline = Pipeline(steps=[
        ("engineer", ChurnFeatureEngineer()),
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier)
    ])
    return pipeline


def get_feature_names() -> list:
    """Gibt die finalen Feature-Namen nach dem Preprocessing zurueck."""
    return ["Age", "Total_Purchase", "Years", "Num_Sites", "Sites_per_Year", "Purchase_per_Site", "Account_Manager", "Num_Sites_Risk"]
