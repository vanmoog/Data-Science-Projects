"""
Trainings- und Evaluierungs-Modul fuer Customer Churn.
Fuehrt Stratified 5-Fold Cross-Validation durch, vergleicht Standard vs. Balanced Models
und generiert Inferenz-Vorhersagen fuer neue Kunden (new_customers_1.csv).
"""

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from .eda import load_data, print_section
from .pipeline import build_churn_pipeline, get_feature_names


def get_models_dict() -> dict:
    """
    Definiert die Modellfamilien fuer den Vergleich.
    Stellt ungewichtete Modelle direkt den Varianten mit class_weight='balanced' gegenueber.
    """
    return {
        "Logistic Regression (Standard)": LogisticRegression(random_state=42, max_iter=1000),
        "Logistic Regression (Balanced)": LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000),
        "SVM RBF (Standard)": SVC(probability=True, random_state=42),
        "SVM RBF (Balanced)": SVC(class_weight="balanced", probability=True, random_state=42),
        "Random Forest (Standard)": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42),
        "K-Nearest Neighbors (k=7)": KNeighborsClassifier(n_neighbors=7)
    }


def compare_models(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """
    Evaluiert alle Modelle mit Stratified 5-Fold Cross-Validation.
    Besonderer Fokus auf den Recall-Gewinn durch class_weight='balanced'.
    """
    print_section("STRATIFIED 5-FOLD CROSS-VALIDATION VERGLEICH")
    
    models = get_models_dict()
    scoring = ["accuracy", "roc_auc", "recall", "precision", "f1"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    for name, model in models.items():
        pipe = build_churn_pipeline(classifier=model)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        row = {
            "Modell": name,
            "Recall (Trefferquote)": cv_res["test_recall"].mean(),
            "Precision (Genauigkeit)": cv_res["test_precision"].mean(),
            "F1-Score": cv_res["test_f1"].mean(),
            "ROC-AUC": cv_res["test_roc_auc"].mean(),
            "Accuracy": cv_res["test_accuracy"].mean(),
        }
        rows.append(row)

    df_results = pd.DataFrame(rows)
    formatted_df = df_results.copy()
    for col in ["Recall (Trefferquote)", "Precision (Genauigkeit)", "F1-Score", "ROC-AUC", "Accuracy"]:
        formatted_df[col] = formatted_df[col].apply(lambda x: f"{x * 100:.1f}%")

    print(formatted_df.to_string(index=False))
    return df_results


def evaluate_best_model(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Trainiert das beste ausgewogene Modell (Logistic Regression Balanced)
    und bewertet die Performance auf dem ungesehenen Test-Set.
    """
    print_section("EVALUATION DES BESTEN BALANCED MODELLS AUF DEM TEST-SET")
    
    # Logistic Regression (Balanced) ist hochgradig interpretierbar und erzielt top Recall
    best_clf = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    pipeline = build_churn_pipeline(classifier=best_clf)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"Test-Set ROC-AUC: {roc_auc:.3f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Bleibt (0)", "Kündigt (1)"]))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Tatsächlich Treu (0)", "Tatsächlich Churn (1)"],
        columns=["Vorhergesagt Treu (0)", "Vorhergesagt Churn (1)"]
    )
    print(cm_df.to_string())

    # Koeffizienten-Analyse
    feature_names = get_feature_names()
    coefs = pipeline.named_steps["classifier"].coef_[0]
    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Koeffizient (Log-Odds)": np.round(coefs, 3),
        "Odds-Ratio (exp)": np.round(np.exp(coefs), 3)
    }).sort_values(by="Koeffizient (Log-Odds)", ascending=False)

    print("\nFeature-Einfluss (Logistische Regression):")
    print(coef_df.to_string(index=False))

    return pipeline


def predict_new_customers(pipeline) -> pd.DataFrame:
    """
    Laedt new_customers_1.csv und berechnet Churn-Wahrscheinlichkeiten und Handlungsempfehlungen.
    """
    print_section("INFERENZ: CHURN-RISIKO NEUER KUNDEN (new_customers_1.csv)")
    
    data_dir = Path(__file__).resolve().parent.parent / "data"
    new_path = data_dir / "new_customers_1.csv"
    if not new_path.exists():
        print("Datei new_customers_1.csv nicht gefunden.")
        return None

    df_new = pd.read_csv(new_path)
    probs = pipeline.predict_proba(df_new)[:, 1]
    preds = pipeline.predict(df_new)

    def get_action(p):
        if p >= 0.70:
            return "[AKUT GEFAHR] Sofortiger Executive-Anruf & Retention-Angebot"
        elif p >= 0.40:
            return "[BEOBACHTEN] Proaktiver Account-Manager Check-in"
        else:
            return "[STABIL] Standard-Betreuung"

    results = pd.DataFrame({
        "Firma": df_new["Company"],
        "Ansprechpartner": df_new["Names"],
        "Num_Sites": df_new["Num_Sites"],
        "Years": df_new["Years"],
        "Churn_Wahrscheinlichkeit": [f"{p * 100:.1f}%" for p in probs],
        "Vorhersage": ["Kündigt (1)" if p == 1 else "Bleibt (0)" for p in preds],
        "Handlungsempfehlung": [get_action(p) for p in probs]
    })

    print(results.to_string(index=False))
    return results


def main():
    df = load_data()
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Stratified Split 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train-Datensätze: {len(X_train)} (Churn-Rate: {y_train.mean()*100:.1f}%)")
    print(f"Test-Datensätze:  {len(X_test)} (Churn-Rate: {y_test.mean()*100:.1f}%)")

    # 1. Modellvergleich
    compare_models(X_train, y_train)

    # 2. Evaluation Best Model
    pipeline = evaluate_best_model(X_train, y_train, X_test, y_test)

    # 3. Vorhersagen fuer Neukunden
    predict_new_customers(pipeline)


if __name__ == "__main__":
    main()
