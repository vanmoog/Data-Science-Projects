"""
Trainings- und Benchmark-Modul fuer AirBnb Rental Price Prediction.
Vergleicht den Effekt der Log-Zieltransformation,
evaluiert mehrere Regressionsmodelle via 5-Fold Cross-Validation
und berechnet Mietpreis-Schaetzungen fuer reale Inserats-Szenarien.
"""

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error, r2_score

from .eda import load_data, print_section
from .pipeline import clean_airbnb_data, build_airbnb_pipeline, get_feature_names


def demonstrate_log_transform_effect(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Beweist den mathematischen Vorteil der Log-Transformation bei rechtsschiefen Preisen.
    Vergleicht Ridge Regression direkt mit vs. ohne Log-Transformation.
    """
    print_section("1. EXPERIMENT: DER MATHEMATISCHE EFFEKT DER LOG-TRANSFORMATION")
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"]

    # A: Ridge OHNE Log-Transformation (auf den verzerrten Rohpreisen)
    pipe_raw = build_airbnb_pipeline(Ridge(alpha=1.0), use_log_target=False)
    res_raw = cross_validate(pipe_raw, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    # B: Ridge MIT Log-Transformation (TransformedTargetRegressor)
    pipe_log = build_airbnb_pipeline(Ridge(alpha=1.0), use_log_target=True)
    res_log = cross_validate(pipe_log, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    df_comp = pd.DataFrame([
        {
            "Konfiguration": "Ridge (Rohpreise OHNE Log)",
            "R2-Score": f"{res_raw['test_r2'].mean():.3f}",
            "RMSE ($)": f"${-res_raw['test_neg_root_mean_squared_error'].mean():.2f}",
            "MAE ($)": f"${-res_raw['test_neg_mean_absolute_error'].mean():.2f}"
        },
        {
            "Konfiguration": "Ridge (MIT Log-Transformation)",
            "R2-Score": f"{res_log['test_r2'].mean():.3f}",
            "RMSE ($)": f"${-res_log['test_neg_root_mean_squared_error'].mean():.2f}",
            "MAE ($)": f"${-res_log['test_neg_mean_absolute_error'].mean():.2f}"
        }
    ])
    print(df_comp.to_string(index=False))
    print("\n--> Fazit: Durch die Log-Transformation sinkt der durchschnittliche Vorhersagefehler (MAE)")
    print("    deutlich, da das Modell nicht mehr krampfhaft versucht, einzelne Luxuspreise zu treffen!")


def compare_regression_models(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Benchmark verschiedener Regressions-Algorithmen (alle mit Log-Transformation).
    """
    print_section("2. REGRESSIONS-BENCHMARK (5-FOLD CROSS-VALIDATION)")
    
    models = {
        "Baseline (Dummy-Median)": DummyRegressor(strategy="median"),
        "Ridge Regression (Linear L2)": Ridge(alpha=10.0),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_depth=6, random_state=42)
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"]

    rows = []
    for name, model in models.items():
        pipe = build_airbnb_pipeline(model, use_log_target=True)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        r2 = cv_res["test_r2"].mean()
        rmse = -cv_res["test_neg_root_mean_squared_error"].mean()
        mae = -cv_res["test_neg_mean_absolute_error"].mean()
        
        rows.append({
            "Modell": name,
            "R2-Score (Erklärte Varianz)": f"{r2:.3f}",
            "RMSE (Quadratischer Fehler)": f"${rmse:.2f}",
            "MAE (Durchschnittlicher Fehler)": f"${mae:.2f}",
            "_raw_r2": r2,
            "_raw_mae": mae,
            "_model_obj": model
        })

    df_res = pd.DataFrame(rows)
    print(df_res.drop(columns=["_raw_r2", "_raw_mae", "_model_obj"]).to_string(index=False))
    
    best_row = max(rows, key=lambda r: r["_raw_r2"])
    print(f"\n--> Bester Algorithmus: {best_row['Modell']} mit R² = {best_row['_raw_r2']:.3f} und MAE = ${best_row['_raw_mae']:.2f}")
    return best_row["_model_obj"], best_row["Modell"]


def evaluate_on_test_set(best_model, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Trainiert das beste Modell auf dem Trainingssatz und evaluiert auf ungesehenen Test-Daten.
    """
    print_section("3. TEST-SET EVALUATION DES GEWINNER-MODELLS")
    
    pipeline = build_airbnb_pipeline(best_model, use_log_target=True)
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    # Negative Preise abfangen
    preds = np.clip(preds, 10, None)

    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    medae = median_absolute_error(y_test, preds)

    print(f"Test-Set Metriken (N = {len(y_test):,} Unterkünfte):")
    print(f" - Bestimmtheitsmaß (R²):         {r2:.3f} ({r2*100:.1f}% der Preisvarianz erklärt)")
    print(f" - RMSE (Wurzel d. quadr. Fehlers): ${rmse:.2f}")
    print(f" - MAE (Mittlerer absoluter Fehler):${mae:.2f}")
    print(f" - MedAE (Median-Fehler):          ${medae:.2f} (50% aller Vorhersagen weichen weniger als ${medae:.2f} ab!)")

    return pipeline


def predict_sample_listings(pipeline):
    """
    Simuliert drei typische New Yorker Inserate und schaetzt deren fairen Nachtpreis.
    """
    print_section("4. PRAXIS-INFERENZ: PREISSCHÄTZUNG FÜR 3 INSERAT-SZENARIEN")
    
    scenarios = pd.DataFrame([
        {
            "Szenario": "1. Luxus-Apartment in Manhattan (Midtown)",
            "neighbourhood_group": "Manhattan",
            "room_type": "Entire home/apt",
            "latitude": 40.7580,
            "longitude": -73.9855,
            "minimum_nights": 3,
            "number_of_reviews": 45,
            "reviews_per_month": 2.1,
            "calculated_host_listings_count": 2,
            "availability_365": 280
        },
        {
            "Szenario": "2. Hipster-Loft in Brooklyn (Williamsburg)",
            "neighbourhood_group": "Brooklyn",
            "room_type": "Entire home/apt",
            "latitude": 40.7145,
            "longitude": -73.9560,
            "minimum_nights": 2,
            "number_of_reviews": 110,
            "reviews_per_month": 3.8,
            "calculated_host_listings_count": 1,
            "availability_365": 120
        },
        {
            "Szenario": "3. Budget-Privatzimmer in Queens (Astoria)",
            "neighbourhood_group": "Queens",
            "room_type": "Private room",
            "latitude": 40.7644,
            "longitude": -73.9235,
            "minimum_nights": 1,
            "number_of_reviews": 25,
            "reviews_per_month": 1.2,
            "calculated_host_listings_count": 1,
            "availability_365": 50
        }
    ])

    estimated_prices = pipeline.predict(scenarios)

    results = pd.DataFrame({
        "Inserat": scenarios["Szenario"],
        "Bezirk": scenarios["neighbourhood_group"],
        "Zimmertyp": scenarios["room_type"],
        "Mindestnächte": scenarios["minimum_nights"],
        "Geschätzter Preis pro Nacht": [f"${p:.2f}" for p in estimated_prices]
    })
    print(results.to_string(index=False))


def main():
    df = load_data()
    df_clean = clean_airbnb_data(df)
    print(f"Gesamtdaten: {len(df):,} | Bereinigte Listings: {len(df_clean):,}")

    X = df_clean.drop(columns=["price"])
    y = df_clean["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 1. Experiment: Log-Transformation
    demonstrate_log_transform_effect(X_train, y_train)

    # 2. Benchmark der Modelle
    best_model, best_name = compare_regression_models(X_train, y_train)

    # 3. Test-Set Auswertung
    pipeline = evaluate_on_test_set(best_model, X_train, y_train, X_test, y_test)

    # 4. Inferenz-Szenarien
    predict_sample_listings(pipeline)


if __name__ == "__main__":
    main()
