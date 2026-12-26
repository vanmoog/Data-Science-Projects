"""
Trainings- und Benchmark-Modul fuer Twitter Sentiment Analysis.
Evaluiert NLP-Klassifikatoren via Stratified 5-Fold Cross-Validation,
prueft die Generalisierung auf 2.000 Test-Tweets,
analysiert die maechtigsten Stimmungs-Indikatoren und fuehrt Live-Inferenz durch.
"""

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score

from .eda import load_data, print_section
from .pipeline import build_sentiment_pipeline, get_feature_names


def compare_sentiment_models(X_train: pd.Series, y_train: pd.Series):
    """
    Benchmark von 4 NLP-Klassifikatoren via Stratified 5-Fold CV.
    """
    print_section("1. MODELL-BENCHMARK (STRATIFIED 5-FOLD CROSS-VALIDATION)")
    
    models = {
        "Logistic Regression (Linear)": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "Linear Support Vector (LinearSVC)": LinearSVC(C=1.0, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Random Forest (Ensemble)": RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "f1", "precision", "recall"]

    rows = []
    for name, model in models.items():
        pipe = build_sentiment_pipeline(classifier=model)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        acc = cv_res["test_accuracy"].mean()
        f1 = cv_res["test_f1"].mean()
        prec = cv_res["test_precision"].mean()
        rec = cv_res["test_recall"].mean()
        
        rows.append({
            "Modell": name,
            "Accuracy": f"{acc * 100:.2f}%",
            "F1-Score": f"{f1 * 100:.2f}%",
            "Precision": f"{prec * 100:.2f}%",
            "Recall": f"{rec * 100:.2f}%",
            "_raw_acc": acc,
            "_raw_f1": f1,
            "_model_obj": model
        })

    df_res = pd.DataFrame(rows)
    print(df_res.drop(columns=["_raw_acc", "_raw_f1", "_model_obj"]).to_string(index=False))
    
    best_row = max(rows, key=lambda r: (r["_raw_acc"], r["_raw_f1"]))
    print(f"\n--> Bester Algorithmus: {best_row['Modell']} mit {best_row['Accuracy']} Accuracy!")
    return best_row["_model_obj"], best_row["Modell"]


def evaluate_on_test_set(best_model, X_train: pd.Series, y_train: pd.Series, X_test: pd.Series, y_test: pd.Series):
    """
    Trainiert das beste Modell und evaluiert auf 2.000 ungesehenen Test-Tweets.
    """
    print_section("2. TEST-SET EVALUATION (N = 2,000 TWEETS)")
    
    pipeline = build_sentiment_pipeline(classifier=best_model)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Negativ (0)", "Positiv (1)"]))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Tatsächlich Negativ (0)", "Tatsächlich Positiv (1)"],
        columns=["Vorhergesagt Negativ (0)", "Vorhergesagt Positiv (1)"]
    )
    print(cm_df.to_string())

    acc = accuracy_score(y_test, y_pred)
    errors = (y_test != y_pred).sum()
    print(f"\n--> GESAMT-GENAUIGKEIT: {acc*100:.2f}% | Nur {errors} von 2.000 Tweets falsch klassifiziert!")

    # Feature-Analyse der Stimmungs-Treiber
    feature_names = get_feature_names(pipeline)
    clf = pipeline.named_steps["classifier"]
    
    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        coef_df = pd.DataFrame({
            "Merkmal": feature_names,
            "Koeffizient": coefs
        }).sort_values(by="Koeffizient", ascending=False)
        
        print("\nTop 15 stärkste POSITIVE Indikatoren (Grün):")
        print(coef_df.head(15).to_string(index=False))
        
        print("\nTop 15 stärkste NEGATIVE Indikatoren (Rot):")
        print(coef_df.tail(15).to_string(index=False))

    return pipeline


def test_live_tweets(pipeline):
    """
    Testet das Modell an 5 realistischen Live-Tweets inklusive Emoticons, Slang und Kontrasten.
    """
    print_section("3. PRAXIS-INFERENZ: LIVE-STIMMUNGSMESSUNG NEUER TWEETS")
    
    sample_tweets = pd.Series([
        "Just finished an amazing pair programming session with my AI coding assistant! So happy :D",
        "My flight was delayed by 6 hours and my luggage is completely lost. Truly the worst day ever :(",
        "Thank you so much for the quick help, really appreciate your support <3",
        "Feeling sick and having to study for exams all weekend, life is tough :-(",
        "I was expecting this movie to be bad, but it turned out to be surprisingly great :)"
    ])

    preds = pipeline.predict(sample_tweets)
    # Wahrscheinlichkeiten ermitteln, falls Classifier predict_proba unterstuetzt
    has_proba = hasattr(pipeline.named_steps["classifier"], "predict_proba")
    probs = pipeline.predict_proba(sample_tweets)[:, 1] if has_proba else [None] * len(preds)

    results = []
    for tweet, p, prob in zip(sample_tweets, preds, probs):
        sentiment = "[POSITIV]" if p == 1 else "[NEGATIV]"
        prob_str = f"{prob*100:.1f}% Positiv" if prob is not None else "N/A"
        results.append({
            "Tweet": tweet[:65] + ("..." if len(tweet) > 65 else ""),
            "Klassifikation": sentiment,
            "Konfidenz": prob_str
        })

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))


def main():
    df = load_data()
    X = df["tweet"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Gesamtdaten: {len(df):,} Tweets | Train: {len(X_train):,} | Test: {len(X_test):,}")

    # 1. Benchmark
    best_model, best_name = compare_sentiment_models(X_train, y_train)

    # 2. Test-Evaluation
    pipeline = evaluate_on_test_set(best_model, X_train, y_train, X_test, y_test)

    # 3. Live-Test
    test_live_tweets(pipeline)


if __name__ == "__main__":
    main()
