"""
Custom Scikit-Learn Transformers fuer Feature Engineering und Imputation.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Erstellt abgeleitete Features und fuehrt gruppenspezifische Imputation durch.
    
    Verhindert Data Leakage, indem statistische Kennwerte (z.B. Median-Alter pro Titel)
    ausschliesslich in fit() gelernt und in transform() nur noch angewendet werden.
    """
    
    RARE_TITLES = [
        "Lady", "Countess", "Capt", "Col", "Don", "Dr", 
        "Major", "Rev", "Sir", "Jonkheer", "Dona"
    ]
    TITLE_MAPPING = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}

    def __init__(self):
        self.title_age_medians_ = {}
        self.global_age_median_ = 28.0
        self.fare_median_ = 14.45

    def _extract_and_clean_title(self, names: pd.Series) -> pd.Series:
        """Extrahiert Titel aus Passagiernamen und gruppiert seltene Titel."""
        titles = names.str.extract(r" ([A-Za-z]+)\.", expand=False)
        titles = titles.replace(self.RARE_TITLES, "Rare")
        titles = titles.replace(self.TITLE_MAPPING)
        return titles.fillna("Unknown")

    def fit(self, X: pd.DataFrame, y=None):
        """
        Lern-Phase: Berechnet Mediane ausschliesslich auf den Trainingsdaten.
        """
        # 1. Titel fuer Trainingsdaten extrahieren
        titles = self._extract_and_clean_title(X["Name"])
        
        # 2. Alters-Mediane pro Titel berechnen und speichern
        temp_df = pd.DataFrame({"Title": titles, "Age": X["Age"]})
        self.title_age_medians_ = temp_df.groupby("Title")["Age"].median().to_dict()
        self.global_age_median_ = float(X["Age"].median())
        
        # 3. Fare-Median speichern (fuer moegliche Missing Fares in Testdaten)
        self.fare_median_ = float(X["Fare"].median())
        
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Anwendungs-Phase: Wendet die in fit() gelernten Werte auf beliebige Daten an.
        """
        X_out = X.copy()
        
        # 1. Titel extrahieren und bereinigen
        titles = self._extract_and_clean_title(X_out["Name"])
        X_out["Title"] = titles
        
        # 2. Alters-Imputation basierend auf gelernten Titel-Medianen
        def impute_age(row):
            if pd.isna(row["Age"]):
                return self.title_age_medians_.get(row["Title"], self.global_age_median_)
            return row["Age"]
            
        X_out["Age"] = X_out.apply(impute_age, axis=1)
        # Fallback falls irgendwo noch NaN vorhanden sein sollte
        X_out["Age"] = X_out["Age"].fillna(self.global_age_median_)

        # 3. Fare-Imputation
        X_out["Fare"] = X_out["Fare"].fillna(self.fare_median_)

        # 4. Feature Engineering: HasCabin
        X_out["HasCabin"] = X_out["Cabin"].notna().astype(int)

        # 5. Feature Engineering: FamilySize & IsAlone
        X_out["FamilySize"] = X_out["SibSp"] + X_out["Parch"] + 1
        X_out["IsAlone"] = (X_out["FamilySize"] == 1).astype(int)

        # 6. Unbenoetigte Spalten entfernen
        drop_cols = ["PassengerId", "Name", "Ticket", "Cabin", "SibSp", "Parch"]
        X_out = X_out.drop(columns=[c for c in drop_cols if c in X_out.columns])

        return X_out
