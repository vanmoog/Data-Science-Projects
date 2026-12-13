"""
Model Training and Benchmarking for AirBnb Reviews Sentiment Analysis.

Performs:
1. Stratified 80/20 train/test split (leakage-free).
2. 5-Fold Stratified Cross-Validation across candidate models:
   - Multinomial Logistic Regression
   - Linear Support Vector Classifier (LinearSVC)
   - Multinomial Naive Bayes (MultinomialNB)
   - Complement Naive Bayes (ComplementNB)
3. Full evaluation on held-out test set (Classification Report, Confusion Matrix, Macro F1).
4. Real-world inference tests demonstrating sentiment classification and the multilingual false friend artifact.
5. Model persistence via joblib.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from pipeline import create_sentiment_pipeline


def train_and_evaluate(data_path: str = "data/reviews.csv", model_output: str = "data/sentiment_model.joblib"):
    print("=" * 70)
    print("PHASE 2: MODEL TRAINING & BENCHMARKING (AIRBNB SENTIMENT)")
    print("=" * 70)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    
    # Feature X (raw review comments) and target y (sentiment)
    # Strictly exclude 'polarity' to avoid 100% Target Leakage
    X = df['comments'].astype(str)
    y = df['sentiment'].astype(str)

    print(f"Total samples: {len(X):,}")
    print(f"Target distribution:\n{y.value_counts()}\n")

    # 1. Stratified Train/Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training set: {len(X_train):,} samples")
    print(f"Test set:     {len(X_test):,} samples\n")

    # 2. Candidate Models Definition
    candidate_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "LinearSVC": LinearSVC(C=1.0, max_iter=2000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Complement Naive Bayes": ComplementNB(alpha=0.5)
    }

    # 3. 5-Fold Stratified Cross-Validation Benchmark
    print("-" * 70)
    print("5-FOLD STRATIFIED CROSS-VALIDATION ON TRAINING SET")
    print("-" * 70)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    for name, clf in candidate_models.items():
        pipe = create_sentiment_pipeline(clf)
        # Macro F1 is key for balanced multi-class evaluation
        f1_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='f1_macro', n_jobs=-1)
        acc_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        
        cv_results[name] = {
            'macro_f1_mean': np.mean(f1_scores),
            'macro_f1_std': np.std(f1_scores),
            'acc_mean': np.mean(acc_scores),
            'acc_std': np.std(acc_scores)
        }
        print(f"  {name:<26}: Macro F1 = {np.mean(f1_scores):.4f} (+/- {np.std(f1_scores):.4f}) | "
              f"Accuracy = {np.mean(acc_scores):.4f}")

    # Select best model based on Macro F1
    best_model_name = max(cv_results, key=lambda k: cv_results[k]['macro_f1_mean'])
    print(f"\n--> Best Performing Model: {best_model_name} (Macro F1: {cv_results[best_model_name]['macro_f1_mean']:.4f})")

    # 4. Train Best Model on Full Training Set & Evaluate on Test Set
    print("\n" + "-" * 70)
    print(f"EVALUATION ON HELD-OUT TEST SET (MODEL: {best_model_name})")
    print("-" * 70)

    best_pipeline = create_sentiment_pipeline(candidate_models[best_model_name])
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    test_f1_macro = f1_score(y_test, y_pred, average='macro')
    test_f1_weighted = f1_score(y_test, y_pred, average='weighted')

    print(f"Test Accuracy:  {test_acc:.4f}")
    print(f"Test Macro F1:  {test_f1_macro:.4f}")
    print(f"Test Weighted F1: {test_f1_weighted:.4f}\n")

    print("Detailed Classification Report:")
    classes = ['negative', 'neutral', 'positive']
    print(classification_report(y_test, y_pred, target_names=classes, digits=4))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cm_df = pd.DataFrame(cm, index=[f"Actual {c}" for c in classes], columns=[f"Pred {c}" for c in classes])
    print(cm_df.to_string())

    # 5. Persist Best Pipeline
    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    joblib.dump(best_pipeline, model_output)
    print(f"\n[INFO] Best pipeline persisted to: {model_output}")

    # 6. Real-World Inference & Artifact Validation
    print("\n" + "-" * 70)
    print("LIVE INFERENCE TEST CASES")
    print("-" * 70)
    test_reviews = [
        ("The flat was absolutely gorgeous, sparkling clean and the host was super friendly!", "Clear Positive"),
        ("Terrible place. Loud noise all night, broken heating, dirty sheets. Never again!", "Clear Negative"),
        ("The location was fine. The room was okay, though a bit noisy and small.", "Subtle / Neutral"),
        ("Wunderbare Unterkunft, alles perfekt und das Bad war sehr sauber!", "German Positive (Testing 'Bad' Artifact)")
    ]

    for review, description in test_reviews:
        pred = best_pipeline.predict([review])[0]
        # If model supports predict_proba (LogisticRegression)
        if hasattr(best_pipeline.named_steps['classifier'], 'predict_proba'):
            probs = best_pipeline.predict_proba([review])[0]
            prob_dict = {cls: f"{p*100:.1f}%" for cls, p in zip(best_pipeline.classes_, probs)}
            print(f"Review: \"{review}\"")
            print(f"  Type: {description} -> PREDICTION: [{pred.upper()}] (Probabilities: {prob_dict})\n")
        else:
            print(f"Review: \"{review}\"")
            print(f"  Type: {description} -> PREDICTION: [{pred.upper()}]\n")

    print("=" * 70)
    return best_pipeline, X_test, y_test, y_pred


if __name__ == "__main__":
    train_and_evaluate()
