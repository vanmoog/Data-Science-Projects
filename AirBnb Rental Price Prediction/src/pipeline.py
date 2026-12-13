"""
Scikit-Learn Pipeline Modul fuer AirBnb Rental Price Prediction.
Definiert Preprocessing mit OneHotEncoding, RobustScaler und
TransformedTargetRegressor fuer die logarithmische Zieltransformation.
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge


def clean_airbnb_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bereinigt den Datensatz:
    - Entfernt Listings mit ungueltigem Preis (<= 0 $)
    - Schneidet unplausible Extrem-Werte oberhalb von 2.000 $ leicht ab,
      um Datenqualitaets-Fehler (z. B. Fake-Listings mit 10.000 $) abzufedern.
    """
    df_clean = df[df["price"] > 0].copy()
    # 99.5% aller echten NYC Listings liegen unter 1.500 $
    df_clean = df_clean[df_clean["price"] <= 1500]
    return df_clean


def build_preprocessor() -> ColumnTransformer:
    """
    Erstellt den ColumnTransformer:
    - Kategoriale Features (neighbourhood_group, room_type) via OneHotEncoder
      (verhindert die fehlerhafte Rangordnung des frueheren LabelEncoders)
    - Numerische Features via SimpleImputer(0) und RobustScaler
    - Verwirft Metadaten und Freitext (id, name, host_id, host_name, last_review)
    """
    cat_features = ["neighbourhood_group", "room_type"]
    num_features = [
        "latitude",
        "longitude",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365"
    ]

    cat_transformer = Pipeline(steps=[
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", RobustScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_transformer, cat_features),
            ("num", num_transformer, num_features)
        ],
        remainder="drop"
    )
    return preprocessor


def build_airbnb_pipeline(regressor=None, use_log_target: bool = True):
    """
    Kapselt Preprocessing und Regressor.
    Wenn use_log_target=True: Verwendet TransformedTargetRegressor mit log(1 + y),
    sodass das Modell auf normalisierten Preisen trainiert und automatisch
    wieder in echte Dollar-Werte zuruecktransformiert.
    """
    if regressor is None:
        regressor = Ridge(alpha=1.0)

    base_pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("regressor", regressor)
    ])

    if use_log_target:
        return TransformedTargetRegressor(
            regressor=base_pipeline,
            func=np.log1p,
            inverse_func=np.expm1
        )
    return base_pipeline


def get_feature_names(fitted_pipeline) -> list:
    """Extrahiert die Feature-Namen aus dem gefitteten ColumnTransformer."""
    # Falls TransformedTargetRegressor uebergeben wurde
    if hasattr(fitted_pipeline, "regressor_"):
        pipe = fitted_pipeline.regressor_
    else:
        pipe = fitted_pipeline

    preprocessor = pipe.named_steps["preprocessor"]
    cat_names = list(preprocessor.named_transformers_["cat"].named_steps["encoder"].get_feature_names_out(["neighbourhood_group", "room_type"]))
    num_names = [
        "latitude",
        "longitude",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365"
    ]
    return cat_names + num_names
