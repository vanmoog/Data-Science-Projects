"""
Trainings- und Evaluierungs-Modul fuer das Iris-Flower-Projekt.
Vergleicht Multinomial Logistic Regression, KNN und SVM mittels Stratified 5-Fold Cross-Validation.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

from .eda import load_data
from .pipeline import build_iris_pipeline

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def compare_models(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Vergleicht 3 verschiedene Modell-Familien mittels Stratified 5-Fold CV.
    """
    models = {
        "Logistic Regression (Multinomial)": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine (RBF Kernel)": SVC(kernel="rbf", probability=True, random_state=42)
    }

    # Bei Multiclass nutzen wir Macro-Averaging
    scoring = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n" + "=" * 75)
    print("MODELLVERGLEICH MIT STRATIFIED 5-FOLD CROSS-VALIDATION (MULTICLASS)")
    print("=" * 75)

    comparison_data = []

    for name, model in models.items():
        pipe = build_iris_pipeline(classifier=model)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        row = {
            "Modell": name,
            "Accuracy": f"{cv_res['test_accuracy'].mean():.3f} (±{cv_res['test_accuracy'].std():.3f})",
            "F1-Macro": f"{cv_res['test_f1_macro'].mean():.3f} (±{cv_res['test_f1_macro'].std():.3f})",
            "Precision-Macro": f"{cv_res['test_precision_macro'].mean():.3f} (±{cv_res['test_precision_macro'].std():.3f})",
            "Recall-Macro": f"{cv_res['test_recall_macro'].mean():.3f} (±{cv_res['test_recall_macro'].std():.3f})",
            "_mean_acc": cv_res["test_accuracy"].mean(),
            "_model_obj": model
        }
        comparison_data.append(row)

    comp_df = pd.DataFrame(comparison_data)
    print(comp_df.drop(columns=["_mean_acc", "_model_obj"]).to_string(index=False))

    best_row = max(comparison_data, key=lambda x: x["_mean_acc"])
    print(f"\n--> Bester Algorithmus: {best_row['Modell']} (CV-Accuracy: {best_row['_mean_acc']:.3f})")
    return best_row["_model_obj"], best_row["Modell"]


def evaluate_final_model(best_model, model_name: str, X_train, y_train, X_test, y_test):
    """
    Trainiert das beste Modell auf den gesamten Trainingsdaten und testet auf dem Test-Set.
    """
    print("\n" + "=" * 75)
    print(f"FINALE EVALUATION AUF DEM UNBERÜHRTEN TEST-SET (30 BLÜTEN): {model_name}")
    print("=" * 75)

    final_pipeline = build_iris_pipeline(classifier=best_model)
    final_pipeline.fit(X_train, y_train)

    y_pred = final_pipeline.predict(X_test)
    test_acc = final_pipeline.score(X_test, y_test)

    print(f"Test Accuracy: {test_acc:.3f} ({int(test_acc * len(y_test))}/{len(y_test)} korrekt vorhergesagt)")

    print("\n[A] Multiclass Confusion Matrix (3x3):")
    labels = ["setosa", "versicolor", "virginica"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Tatsächlich: {l}" for l in labels],
        columns=[f"Vorhersage: {l}" for l in labels]
    )
    print(cm_df.to_string())

    print("\n[B] Klassifikationsbericht (pro Blütenart):")
    print(classification_report(y_test, y_pred, target_names=labels))

    # Pipeline speichern
    model_path = MODELS_DIR / "iris_best_pipeline.joblib"
    joblib.dump(final_pipeline, model_path)
    print(f"[C] Produktionsreife Pipeline gespeichert unter: {model_path}")


def run():
    df = load_data()
    X = df.drop(columns=["species"])
    y = df["species"]

    # Stratified Train-Test-Split (80% Train, 20% Test = 120 Train, 30 Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    best_model, best_name = compare_models(X_train, y_train)
    evaluate_final_model(best_model, best_name, X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    run()
