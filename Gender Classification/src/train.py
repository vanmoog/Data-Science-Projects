"""
Model Training and Benchmarking for Gender Image Classification.

Executes:
1. Loads train (240 images) and test (60 images) sets.
2. Extracts 1,280-dimensional deep feature embeddings via frozen MobileNetV2.
3. 5-Fold Stratified Cross-Validation across candidate classifiers:
   - Logistic Regression (L2)
   - Linear Support Vector Classifier (LinearSVC)
   - Multi-Layer Perceptron (MLP)
   - Random Forest
4. Evaluates the best model on held-out test set (Classification Report, Confusion Matrix, ROC-AUC).
5. Trains End-to-End Keras Model with Data Augmentation and logs epoch history for visualization.
6. Persists models and test predictions for the dashboard.
"""

import os
import sys
import io

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import json
import joblib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
import tensorflow as tf
from tensorflow import keras

from pipeline import load_image_dataset, build_feature_extractor, build_end_to_end_model


def train_and_evaluate(data_dir: str = "data"):
    print("=" * 70)
    print("PHASE 2: MODEL TRAINING & TRANSFER LEARNING BENCHMARK")
    print("=" * 70)

    # 1. Load Raw Image Splits
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")

    print("\n1. LOADING IMAGE DATASETS")
    print("-" * 50)
    X_train_raw, y_train, train_paths = load_image_dataset(train_dir)
    X_test_raw, y_test, test_paths = load_image_dataset(test_dir)

    print(f"  Training Set: {len(X_train_raw)} images (Men: {(y_train == 0).sum()}, Women: {(y_train == 1).sum()})")
    print(f"  Test Set:     {len(X_test_raw)} images (Men: {(y_test == 0).sum()}, Women: {(y_test == 1).sum()})")

    # 2. Extract Deep Feature Embeddings via MobileNetV2
    print("\n2. EXTRACTING 1,280-D DEEP FEATURE EMBEDDINGS (MobileNetV2)")
    print("-" * 50)
    extractor = build_feature_extractor()
    
    print("  Extracting training embeddings...")
    X_train_emb = extractor.predict(X_train_raw, batch_size=32, verbose=0)
    print("  Extracting test embeddings...")
    X_test_emb = extractor.predict(X_test_raw, batch_size=32, verbose=0)
    print(f"  Embedding dimensions: {X_train_emb.shape[1]:,} features per image.")

    # 3. 5-Fold Stratified Cross-Validation Benchmark
    print("\n3. 5-FOLD STRATIFIED CROSS-VALIDATION ON EMBEDDINGS")
    print("-" * 50)
    candidate_models = {
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "LinearSVC": LinearSVC(C=1.0, max_iter=2000, random_state=42),
        "MLP Classifier": MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    for name, clf in candidate_models.items():
        f1_scores = cross_val_score(clf, X_train_emb, y_train, cv=cv, scoring='f1_macro', n_jobs=1)
        acc_scores = cross_val_score(clf, X_train_emb, y_train, cv=cv, scoring='accuracy', n_jobs=1)

        cv_results[name] = {
            'macro_f1_mean': np.mean(f1_scores),
            'macro_f1_std': np.std(f1_scores),
            'acc_mean': np.mean(acc_scores),
            'acc_std': np.std(acc_scores)
        }
        print(f"  {name:<22}: Macro F1 = {np.mean(f1_scores):.4f} (±{np.std(f1_scores):.4f}) | "
              f"Accuracy = {np.mean(acc_scores):.4f}")

    best_clf_name = max(cv_results, key=lambda k: cv_results[k]['macro_f1_mean'])
    print(f"\n--> Best Transfer-Learning Classifier: {best_clf_name} (Macro F1: {cv_results[best_clf_name]['macro_f1_mean']:.4f})")

    # 4. Train Best Classifier & Evaluate on Held-Out Test Set
    print("\n" + "-" * 70)
    print(f"EVALUATION ON HELD-OUT TEST SET (MODEL: {best_clf_name}, N=60)")
    print("-" * 70)

    best_clf = candidate_models[best_clf_name]
    best_clf.fit(X_train_emb, y_train)

    y_pred = best_clf.predict(X_test_emb)
    test_acc = accuracy_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred, average='macro')
    
    if hasattr(best_clf, 'predict_proba'):
        y_probs = best_clf.predict_proba(X_test_emb)[:, 1]
    elif hasattr(best_clf, 'decision_function'):
        df_scores = best_clf.decision_function(X_test_emb)
        # Sigmoid calibration of decision function
        y_probs = 1.0 / (1.0 + np.exp(-df_scores))
    else:
        y_probs = y_pred.astype(float)

    test_roc_auc = roc_auc_score(y_test, y_probs)

    print(f"Test Accuracy:   {test_acc:.4f} ({int(test_acc * len(y_test))}/{len(y_test)} correct)")
    print(f"Test Macro F1:   {test_f1:.4f}")
    print(f"Test ROC-AUC:    {test_roc_auc:.4f}\n")

    classes = ['Men', 'Women']
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes, digits=4))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=[f"Actual {c}" for c in classes], columns=[f"Pred {c}" for c in classes])
    print(cm_df.to_string())

    # 5. Train End-to-End Keras Model for Learning Curves
    print("\n" + "-" * 70)
    print("TRAINING END-TO-END MODEL WITH DATA AUGMENTATION (15 EPOCHS)")
    print("-" * 70)

    e2e_model = build_end_to_end_model()
    e2e_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=['accuracy']
    )

    # 20% validation split from training images
    val_split_idx = int(len(X_train_raw) * 0.8)
    indices = np.random.RandomState(42).permutation(len(X_train_raw))
    train_idx, val_idx = indices[:val_split_idx], indices[val_split_idx:]

    X_tr, y_tr = X_train_raw[train_idx], y_train[train_idx]
    X_val, y_val = X_train_raw[val_idx], y_train[val_idx]

    history = e2e_model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=15,
        batch_size=16,
        verbose=1
    )

    # Save artifacts
    os.makedirs("data", exist_ok=True)
    joblib.dump(best_clf, "data/best_classifier.joblib")
    e2e_model.save("data/gender_model.keras")

    # Save evaluation data for visualizer
    eval_data = {
        'y_test': y_test.tolist(),
        'y_pred': y_pred.tolist(),
        'y_probs': y_probs.tolist(),
        'test_paths': test_paths,
        'train_acc_history': [float(x) for x in history.history['accuracy']],
        'val_acc_history': [float(x) for x in history.history['val_accuracy']],
        'train_loss_history': [float(x) for x in history.history['loss']],
        'val_loss_history': [float(x) for x in history.history['val_loss']],
        'best_model_name': best_clf_name,
        'test_acc': float(test_acc),
        'test_f1': float(test_f1),
        'test_roc_auc': float(test_roc_auc)
    }

    with open("data/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)

    print("\n[INFO] Models and evaluation results persisted to 'data/'")
    print("=" * 70)


if __name__ == "__main__":
    train_and_evaluate()
