"""
Trainings- und Benchmark-Modul fuer Heart Failure Prediction.
Vergleicht den Leakage-Effekt (mit vs. ohne 'time'),
evaluiert mehrere Klassifikationsmodelle via Stratified 5-Fold CV
und berechnet klinische Triage-Risikoscores fuer Patienten.
"""

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from .eda import load_data, print_section
from .pipeline import build_heart_failure_pipeline, get_feature_names


def demonstrate_leakage_effect(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Demonstriert den methodischen Schein-Gewinn durch das ge-leakte Merkmal 'time'.
    Vergleicht Random Forest mit und ohne 'time'.
    """
    print_section("1. METHODISCHER BEWEIS: DER TARGET-LEAKAGE-EFFEKT VON 'TIME'")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "roc_auc", "recall", "precision"]

    # Modell A: Reales Notaufnahme-Modell (OHNE time)
    pipe_no_time = build_heart_failure_pipeline(
        classifier=RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
        include_time=False
    )
    res_no_time = cross_validate(pipe_no_time, X_train, y_train, cv=cv, scoring=scoring)

    # Modell B: Kaggle-Notebook-Modell (MIT time)
    pipe_with_time = build_heart_failure_pipeline(
        classifier=RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
        include_time=True
    )
    res_with_time = cross_validate(pipe_with_time, X_train, y_train, cv=cv, scoring=scoring)

    leak_df = pd.DataFrame([
        {
            "Modell-Konfiguration": "Klinisch Valide (OHNE time)",
            "ROC-AUC": f"{res_no_time['test_roc_auc'].mean():.3f} (±{res_no_time['test_roc_auc'].std():.3f})",
            "Recall": f"{res_no_time['test_recall'].mean()*100:.1f}%",
            "Precision": f"{res_no_time['test_precision'].mean()*100:.1f}%",
            "Accuracy": f"{res_no_time['test_accuracy'].mean()*100:.1f}%"
        },
        {
            "Modell-Konfiguration": "Geleaktes Modell (MIT time)",
            "ROC-AUC": f"{res_with_time['test_roc_auc'].mean():.3f} (±{res_with_time['test_roc_auc'].std():.3f})",
            "Recall": f"{res_with_time['test_recall'].mean()*100:.1f}%",
            "Precision": f"{res_with_time['test_precision'].mean()*100:.1f}%",
            "Accuracy": f"{res_with_time['test_accuracy'].mean()*100:.1f}%"
        }
    ])
    print(leak_df.to_string(index=False))
    print("\n--> Fazit: Das ge-leakte Modell wirkt überlegen, ist aber in der Praxis unbrauchbar,")
    print("    da 'time' erst bekannt ist, NACHDEM der Patient das Krankenhaus verlassen hat oder verstorben ist!")


def compare_clinical_models(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """
    Evaluiert verschiedene praxistaugliche Modelle (alle strikt OHNE 'time') via 5-Fold CV.
    """
    print_section("2. KLINISCHER BENCHMARK (STRIKT OHNE 'TIME')")
    
    models = {
        "Logistic Regression (Standard)": LogisticRegression(random_state=42, max_iter=1000),
        "Logistic Regression (Balanced)": LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000),
        "Random Forest (Standard)": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42),
        "SVM RBF (Balanced)": SVC(class_weight="balanced", probability=True, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_depth=4, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "roc_auc", "recall", "precision", "f1"]

    rows = []
    for name, model in models.items():
        pipe = build_heart_failure_pipeline(classifier=model, include_time=False)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        rows.append({
            "Modell": name,
            "Recall (Patientenschutz)": cv_res["test_recall"].mean(),
            "Precision": cv_res["test_precision"].mean(),
            "ROC-AUC": cv_res["test_roc_auc"].mean(),
            "F1-Score": cv_res["test_f1"].mean(),
            "Accuracy": cv_res["test_accuracy"].mean(),
            "_raw_auc": cv_res["test_roc_auc"].mean(),
            "_model_obj": model
        })

    df_results = pd.DataFrame(rows)
    formatted = df_results.copy()
    for col in ["Recall (Patientenschutz)", "Precision", "ROC-AUC", "F1-Score", "Accuracy"]:
        formatted[col] = formatted[col].apply(lambda x: f"{x * 100:.1f}%")

    print(formatted.drop(columns=["_raw_auc", "_model_obj"]).to_string(index=False))
    
    best_row = max(rows, key=lambda r: r["_raw_auc"])
    print(f"\n--> Bester Algorithmus nach klinischem ROC-AUC: {best_row['Modell']} ({best_row['_raw_auc']*100:.1f}%)")
    return best_row["_model_obj"]


def evaluate_test_set(best_model, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Trainiert das ausgewaehlte Modell auf den Trainingsdaten und prueft die Generalisierung auf dem Test-Set.
    """
    print_section("3. TEST-SET EVALUATION DES BESTEN KLINISCHEN MODELLS")
    
    pipe = build_heart_failure_pipeline(classifier=best_model, include_time=False)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"Test-Set ROC-AUC: {roc_auc:.3f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Überlebt (0)", "Verstorben (1)"]))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Tatsächlich Überlebt (0)", "Tatsächlich Verstorben (1)"],
        columns=["Vorhergesagt Überlebt (0)", "Vorhergesagt Verstorben (1)"]
    )
    print(cm_df.to_string())

    # Koeffizienten / Importances
    feature_names = get_feature_names(include_time=False)
    clf = pipe.named_steps["classifier"]
    
    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        imp_df = pd.DataFrame({
            "Biomarker": feature_names,
            "Koeffizient (Log-Odds)": np.round(coefs, 3),
            "Odds-Ratio (exp)": np.round(np.exp(coefs), 3)
        }).sort_values(by="Koeffizient (Log-Odds)", ascending=False)
        print("\nBiomarker-Einfluss (Logistische Regression Odds-Ratios):")
        print(imp_df.to_string(index=False))
    elif hasattr(clf, "feature_importances_"):
        imp_df = pd.DataFrame({
            "Biomarker": feature_names,
            "Importance": np.round(clf.feature_importances_, 3)
        }).sort_values(by="Importance", ascending=False)
        print("\nFeature Importances (Random Forest):")
        print(imp_df.to_string(index=False))

    return pipe


def clinical_triage_simulation(pipeline):
    """
    Simuliert drei typische Notaufnahme-Patienten und berechnet deren klinischen Triage-Risikoscore.
    """
    print_section("4. KLINISCHE TRIAGE-SIMULATION (NOTAUFNAHME-EINSATZ)")
    
    sample_patients = pd.DataFrame([
        {
            "Patient": "Patient A (Kritisch: Kardiorenales Syndrom)",
            "age": 75.0,
            "anaemia": 1,
            "creatinine_phosphokinase": 582,
            "diabetes": 1,
            "ejection_fraction": 20,       # Extrem niedrige Auswurffraktion
            "high_blood_pressure": 1,
            "platelets": 263358.0,
            "serum_creatinine": 2.8,       # Akute Niereninsuffizienz
            "serum_sodium": 130,
            "sex": 1,
            "smoking": 0,
            "time": 0                      # Wird von Pipeline ignoriert
        },
        {
            "Patient": "Patient B (Moderat: Älter, leichte Herzschwäche)",
            "age": 68.0,
            "anaemia": 0,
            "creatinine_phosphokinase": 250,
            "diabetes": 0,
            "ejection_fraction": 38,       # Grenzwertig
            "high_blood_pressure": 1,
            "platelets": 240000.0,
            "serum_creatinine": 1.3,       # Leicht erhöht
            "serum_sodium": 136,
            "sex": 0,
            "smoking": 0,
            "time": 0
        },
        {
            "Patient": "Patient C (Stabil: Gute Pumpfunktion)",
            "age": 50.0,
            "anaemia": 0,
            "creatinine_phosphokinase": 115,
            "diabetes": 0,
            "ejection_fraction": 60,       # Gesunde Pumpfunktion
            "high_blood_pressure": 0,
            "platelets": 310000.0,
            "serum_creatinine": 0.9,       # Gesunde Nieren
            "serum_sodium": 140,
            "sex": 1,
            "smoking": 1,
            "time": 0
        }
    ])

    probs = pipeline.predict_proba(sample_patients)[:, 1]
    
    def triage_level(prob):
        if prob >= 0.65:
            return "[ROT: AKUT] Intensivstation / Notfallmonitoring"
        elif prob >= 0.35:
            return "[GELB: MODERAT] Kardiologische Überwachungsstation"
        else:
            return "[GRÜN: STABIL] Normalstationäre Betreuung"

    res = pd.DataFrame({
        "Patientenprofil": sample_patients["Patient"],
        "EF (%)": sample_patients["ejection_fraction"],
        "Kreatinin (mg/dL)": sample_patients["serum_creatinine"],
        "Mortalitäts-Risiko": [f"{p * 100:.1f}%" for p in probs],
        "Klinische Triage": [triage_level(p) for p in probs]
    })
    print(res.to_string(index=False))


def main():
    df = load_data()
    X = df.drop(columns=["DEATH_EVENT"])
    y = df["DEATH_EVENT"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Kohorte: {len(df)} Patienten | Train: {len(X_train)} | Test: {len(X_test)}")

    # 1. Leakage-Beweis
    demonstrate_leakage_effect(X_train, y_train)

    # 2. Benchmark ohne time
    best_model = compare_clinical_models(X_train, y_train)

    # 3. Test-Set Evaluation
    pipe = evaluate_test_set(best_model, X_train, y_train, X_test, y_test)

    # 4. Klinische Triage-Simulation
    clinical_triage_simulation(pipe)


if __name__ == "__main__":
    main()
