"""
Trainings- und Evaluierungs-Modul.
Vergleicht verschiedene Modellfamilien mittels Stratified 5-Fold Cross-Validation,
evaluiert das beste Modell auf dem Test-Set und erklaert die wichtigsten Features.
"""

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from .eda import load_data
from .pipeline import build_full_pipeline


def compare_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """
    Vergleicht mehrere Modell-Familien via Stratified 5-Fold Cross-Validation
    auf den Trainingsdaten.
    """
    models = {
        "Logistic Regression (Linear)": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest (Ensemble/Bagging)": RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42),
        "HistGradientBoosting (Boosting)": HistGradientBoostingClassifier(max_depth=4, random_state=42)
    }

    scoring = ["accuracy", "roc_auc", "precision", "recall", "f1"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {}
    print("\n" + "=" * 75)
    print("MODELLVERGLEICH MIT STRATIFIED 5-FOLD CROSS-VALIDATION")
    print("=" * 75)

    comparison_data = []

    for name, model in models.items():
        pipe = build_full_pipeline(classifier=model)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        row = {
            "Modell": name,
            "Accuracy": f"{cv_res['test_accuracy'].mean():.3f} (±{cv_res['test_accuracy'].std():.3f})",
            "ROC-AUC": f"{cv_res['test_roc_auc'].mean():.3f} (±{cv_res['test_roc_auc'].std():.3f})",
            "Precision": f"{cv_res['test_precision'].mean():.3f} (±{cv_res['test_precision'].std():.3f})",
            "Recall": f"{cv_res['test_recall'].mean():.3f} (±{cv_res['test_recall'].std():.3f})",
            "F1-Score": f"{cv_res['test_f1'].mean():.3f} (±{cv_res['test_f1'].std():.3f})",
            "_mean_auc": cv_res["test_roc_auc"].mean(),
            "_model_obj": model
        }
        comparison_data.append(row)

    comp_df = pd.DataFrame(comparison_data)
    print(comp_df.drop(columns=["_mean_auc", "_model_obj"]).to_string(index=False))

    # Bestes Modell basierend auf ROC-AUC ermitteln
    best_row = max(comparison_data, key=lambda x: x["_mean_auc"])
    print(f"\n--> Bester Algorithmus nach Cross-Validation: {best_row['Modell']} (ROC-AUC: {best_row['_mean_auc']:.3f})")

    return best_row["_model_obj"], best_row["Modell"]


def evaluate_final_model(best_model, model_name: str, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """
    Trainiert das beste Modell auf dem gesamten Trainingsset und testet
    auf dem bis dahin unberuehrten Testset.
    """
    print("\n" + "=" * 75)
    print(f"FINALE EVALUATION DES GEWINNER-MODELLS AUF DEM TEST-SET: {model_name}")
    print("=" * 75)

    final_pipeline = build_full_pipeline(classifier=best_model)
    final_pipeline.fit(X_train, y_train)

    # Vorhersagen
    y_pred = final_pipeline.predict(X_test)
    y_proba = final_pipeline.predict_proba(X_test)[:, 1]

    # Metriken berechnen
    test_acc = final_pipeline.score(X_test, y_test)
    test_auc = roc_auc_score(y_test, y_proba)

    print(f"Test Accuracy: {test_acc:.3f}")
    print(f"Test ROC-AUC:  {test_auc:.3f}")

    print("\n[A] Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm, 
        index=["Tatsächlich Nicht-Überlebt (0)", "Tatsächlich Überlebt (1)"],
        columns=["Vorhersage Tot (0)", "Vorhersage Überlebt (1)"]
    )
    print(cm_df.to_string())

    print("\n[B] Detaillierter Klassifikationsbericht:")
    print(classification_report(y_test, y_pred, target_names=["Umgekommen (0)", "Überlebt (1)"]))

    # Feature-Analyse
    print("\n[C] Wichtigste Einflussfaktoren (Explainability):")
    if hasattr(final_pipeline.named_steps["classifier"], "coef_"):
        preprocessor = final_pipeline.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        coefs = final_pipeline.named_steps["classifier"].coef_[0]
        coef_df = pd.DataFrame({"Feature": feature_names, "Koeffizient": coefs})
        coef_df["Absolut"] = coef_df["Koeffizient"].abs()
        coef_df = coef_df.sort_values("Absolut", ascending=False).drop(columns=["Absolut"])
        print(coef_df.head(8).to_string(index=False))
    else:
        from sklearn.inspection import permutation_importance
        perm = permutation_importance(final_pipeline, X_test, y_test, n_repeats=10, random_state=42)
        sorted_idx = perm.importances_mean.argsort()[::-1]
        perm_df = pd.DataFrame({
            "Feature": X_test.columns[sorted_idx],
            "Importance (Drop in Accuracy)": perm.importances_mean[sorted_idx]
        })
        print(perm_df.head(8).to_string(index=False))


def run():
    # 1. Daten laden
    df = load_data()
    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    # 2. Train-Test-Split (80% Train, 20% Test, stratifiziert nach Klassenverteilung)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Modellvergleich mit 5-Fold Cross-Validation
    best_model, best_name = compare_models(X_train, y_train)

    # 4. Finale Evaluation auf ungesehenem Testset
    evaluate_final_model(best_model, best_name, X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    run()
