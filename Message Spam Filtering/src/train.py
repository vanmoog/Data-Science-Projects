"""
Trainings- und Evaluierungs-Modul fuer Message Spam Filtering.
Fuehrt Stratified 5-Fold Cross-Validation durch mit Fokus auf Precision (Zero False Positives),
analysiert die wichtigsten Signal-Wortgewichte und testet fiese Praxis-Grenzfaelle.
"""

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score

from .eda import load_data, print_section
from .pipeline import build_spam_pipeline, get_feature_names


def compare_nlp_models(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Vergleicht 4 Text-Klassifikatoren via Stratified 5-Fold Cross-Validation.
    Leitmetrik: Precision (Spam) zum Schutz vor fehlerhafter Blockierung echter SMS.
    """
    print_section("1. MODELL-BENCHMARK MIT STRATIFIED 5-FOLD CROSS-VALIDATION")
    
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Linear Support Vector (LinearSVC)": LinearSVC(C=1.0, random_state=42),
        "Logistic Regression (C=10.0)": LogisticRegression(C=10.0, max_iter=1000, random_state=42),
        "Random Forest (Ensemble)": RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["precision", "recall", "f1", "accuracy"]

    rows = []
    for name, model in models.items():
        pipe = build_spam_pipeline(classifier=model)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        prec = cv_res["test_precision"].mean()
        rec = cv_res["test_recall"].mean()
        f1 = cv_res["test_f1"].mean()
        acc = cv_res["test_accuracy"].mean()
        
        rows.append({
            "Modell": name,
            "Precision (Spam)": f"{prec * 100:.2f}%",
            "Recall (Spam)": f"{rec * 100:.2f}%",
            "F1-Score": f"{f1 * 100:.2f}%",
            "Accuracy": f"{acc * 100:.2f}%",
            "_raw_prec": prec,
            "_raw_f1": f1,
            "_model_obj": model
        })

    df_res = pd.DataFrame(rows)
    print(df_res.drop(columns=["_raw_prec", "_raw_f1", "_model_obj"]).to_string(index=False))
    
    # Bestes Modell: Maximale Precision bei hoher Trefferquote
    best_row = max(rows, key=lambda r: (r["_raw_prec"], r["_raw_f1"]))
    print(f"\n--> Gewinner-Modell: {best_row['Modell']} mit {best_row['Precision (Spam)']} Precision!")
    return best_row["_model_obj"], best_row["Modell"]


def evaluate_on_test_set(model, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Trainiert das beste Modell und prueft die Generalisierung auf dem ungesehenen Test-Set.
    """
    print_section("2. TEST-SET EVALUATION (N = 1,115 SMS)")
    
    pipeline = build_spam_pipeline(classifier=model)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Ham (Legitim)", "Spam"]))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Tatsächlich Ham (0)", "Tatsächlich Spam (1)"],
        columns=["Vorhergesagt Ham (0)", "Vorhergesagt Spam (1)"]
    )
    print(cm_df.to_string())

    false_positives = cm[0, 1]
    print(f"\n--> KRITISCHE BEWERTUNG:")
    print(f"    Fehlalarme (False Positives): {false_positives} von {cm[0].sum()} legitimen SMS.")
    if false_positives == 0:
        print("    PERFEKT: Kein einziger legitimer Kontakt wurde blockiert (100% Precision)!")
    else:
        print(f"    Fast perfekt: Nur {false_positives} echte Nachricht(en) wurden versehentlich gefiltert.")

    # Top-Signalwörter (Logistische Regression oder LinearSVC)
    feature_names = get_feature_names(pipeline)
    clf = pipeline.named_steps["classifier"]
    
    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        coef_df = pd.DataFrame({
            "Merkmal": feature_names,
            "Koeffizient": coefs
        }).sort_values(by="Koeffizient", ascending=False)
        
        print("\nTop 10 stärkste SPAM-Indikatoren:")
        print(coef_df.head(10).to_string(index=False))
        
        print("\nTop 10 stärkste HAM-Indikatoren (Legitim):")
        print(coef_df.tail(10).to_string(index=False))

    return pipeline


def run_hard_edge_cases(pipeline):
    """
    Testet den trainierten Filter an realistischen, teils tückischen Grenzfall-Nachrichten.
    """
    print_section("3. PRAXIS-INFERENZ: DER HÄRTETEST MIT REALEN & TRICKY NACHRICHTEN")
    
    test_cases = pd.DataFrame([
        {
            "Typ": "Legitim (Alltag)",
            "Message": "Hey mom, I'll be home a bit late today. Please don't wait for dinner."
        },
        {
            "Typ": "Phishing-Spam (Gewinnspiel)",
            "Message": "CONGRATULATIONS! You have won a $1000 Walmart Gift Card! Call 0800-FREE-NOW to claim your cash prize!"
        },
        {
            "Typ": "Kritischer Grenzfall (Termin)",
            "Message": "Reminder: Your appointment with Dr. Schmidt is tomorrow at 10 AM. Please reply YES to confirm or call 030-12345."
        },
        {
            "Typ": "Bank-Sicherheit (Legitim)",
            "Message": "Your one-time mobile TAN code is 849201. Never share this code with anyone. Valid for 5 minutes."
        },
        {
            "Typ": "Aggressiver SMS-Spam",
            "Message": "URGENT! We are trying to contact you. Last chance to claim £5000 prize. Txt STOP to 84122 to opt out."
        }
    ])

    predictions = pipeline.predict(test_cases)
    
    results = pd.DataFrame({
        "Erwarteter Typ": test_cases["Typ"],
        "Nachricht (Auszug)": test_cases["Message"].apply(lambda s: s[:55] + ("..." if len(s) > 55 else "")),
        "Filter-Urteil": ["SPAM" if p == 1 else "HAM (Zulassen)" for p in predictions],
        "Aktion": ["[SPAM] In Spam verschoben" if p == 1 else "[POSTEINGANG] Sicher zugestellt" for p in predictions]
    })
    print(results.to_string(index=False))


def main():
    df = load_data()
    X = pd.DataFrame({"Message": df["Message"]})
    y = (df["Class"] == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Gesamt-SMS: {len(df):,} | Train: {len(X_train):,} | Test: {len(X_test):,}")

    # 1. Benchmark der 4 Modelle
    best_model, best_name = compare_nlp_models(X_train, y_train)

    # 2. Test-Set Auswertung
    pipeline = evaluate_on_test_set(best_model, X_train, y_train, X_test, y_test)

    # 3. Praxis-Härtetest
    run_hard_edge_cases(pipeline)


if __name__ == "__main__":
    main()
