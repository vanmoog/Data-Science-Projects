"""
Benchmarking Script for Face Recognition:
1. Closed-Set Identification (5-Fold Stratified Cross-Validation on LBPH vs Eigenfaces vs Deep Metric).
2. Biometric Verification & Distance Analysis (Genuine vs Impostor Pair Distributions).
3. Open-Set Evaluation (Rejecting Unseen Impostor Faces).
4. Output: data/face_recognition_benchmark.json
"""

import os
import sys
import glob
import time
import json
import cv2
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'images')
IMPOSTOR_DIR = os.path.join(DATA_DIR, 'impostors')
CASCADE_PATH = os.path.join(BASE_DIR, 'cascades', 'haarcascade_frontalface_alt2.xml')
BENCHMARK_PATH = os.path.join(BASE_DIR, 'data', 'face_recognition_benchmark.json')

from pipeline import LBPHFaceRecognizerWrapper, EigenfacesRecognizerWrapper, DeepMetricRecognizer


def extract_face(img_bgr, face_cascade, target_size=(128, 128)):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        crop_gray = gray[y : y + h, x : x + w]
        crop_bgr = img_bgr[y : y + h, x : x + w]
    else:
        h, w = gray.shape
        size = min(h, w)
        crop_gray = gray[(h - size) // 2 : (h + size) // 2, (w - size) // 2 : (w + size) // 2]
        crop_bgr = img_bgr[(h - size) // 2 : (h + size) // 2, (w - size) // 2 : (w + size) // 2]
    return cv2.resize(crop_gray, target_size), cv2.resize(crop_bgr, target_size)


def run_benchmark():
    print("=" * 70)
    print("FACE RECOGNITION BENCHMARK: LBPH vs EIGENFACES vs DEEP METRIC")
    print("=" * 70)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    identities = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)) and d != 'impostors'])

    all_crops_gray = []
    all_crops_bgr = []
    all_labels = []
    all_file_paths = []

    for id_name in identities:
        id_dir = os.path.join(DATA_DIR, id_name)
        files = sorted(glob.glob(os.path.join(id_dir, '*.*')))
        for p in files:
            if any(p.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png']):
                bgr = cv2.imread(p)
                if bgr is not None:
                    c_gray, c_bgr = extract_face(bgr, face_cascade)
                    all_crops_gray.append(c_gray)
                    all_crops_bgr.append(c_bgr)
                    all_labels.append(id_name)
                    all_file_paths.append(p)

    n_samples = len(all_labels)
    unique_classes = sorted(list(set(all_labels)))
    print(f"Loaded {n_samples} face crops across {len(unique_classes)} identities.")

    # 1. Closed-Set Cross-Validation (5-Fold Stratified)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lbph_preds, lbph_times = [], []
    eigen_preds, eigen_times = [], []
    deep_preds, deep_times = [], []
    true_labels_cv = []

    # Pre-extract all deep embeddings once to optimize CV speed
    deep_extractor = DeepMetricRecognizer()
    all_deep_embeddings = deep_extractor.extract_embeddings(all_crops_bgr)

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_crops_gray, all_labels)):
        # Data slices
        train_gray = [all_crops_gray[i] for i in train_idx]
        train_bgr = [all_crops_bgr[i] for i in train_idx]
        train_y = [all_labels[i] for i in train_idx]

        val_gray = [all_crops_gray[i] for i in val_idx]
        val_bgr = [all_crops_bgr[i] for i in val_idx]
        val_y = [all_labels[i] for i in val_idx]
        true_labels_cv.extend(val_y)

        # Model A: LBPH
        lbph = LBPHFaceRecognizerWrapper()
        lbph.fit(train_gray, train_y)
        for c in val_gray:
            t0 = time.perf_counter()
            pred = lbph.predict_one(c)
            lbph_times.append((time.perf_counter() - t0) * 1000.0)
            lbph_preds.append(pred['label'])

        # Model B: Eigenfaces
        eigen = EigenfacesRecognizerWrapper(n_components=12, random_state=42)
        eigen.fit(train_gray, train_y)
        for c in val_gray:
            t0 = time.perf_counter()
            pred = eigen.predict_one(c)
            eigen_times.append((time.perf_counter() - t0) * 1000.0)
            eigen_preds.append(pred['label'])

        # Model C: Deep Metric (using precomputed embeddings for gallery & query)
        train_embs = all_deep_embeddings[train_idx]
        val_embs = all_deep_embeddings[val_idx]

        # Calculate centroids per class
        centroids = {}
        for lbl in unique_classes:
            c_idx = [k for k, y_val in enumerate(train_y) if y_val == lbl]
            if len(c_idx) > 0:
                mean_v = np.mean(train_embs[c_idx], axis=0)
                centroids[lbl] = mean_v / (np.linalg.norm(mean_v) + 1e-10)

        for v_emb in val_embs:
            t0 = time.perf_counter()
            best_lbl = max(centroids.keys(), key=lambda k: np.dot(v_emb, centroids[k]))
            deep_times.append((time.perf_counter() - t0) * 1000.0)
            deep_preds.append(best_lbl)

    # Compute Metrics
    lbph_acc = accuracy_score(true_labels_cv, lbph_preds)
    lbph_f1 = f1_score(true_labels_cv, lbph_preds, average='macro')
    lbph_lat = float(np.mean(lbph_times))

    eigen_acc = accuracy_score(true_labels_cv, eigen_preds)
    eigen_f1 = f1_score(true_labels_cv, eigen_preds, average='macro')
    eigen_lat = float(np.mean(eigen_times))

    deep_acc = accuracy_score(true_labels_cv, deep_preds)
    deep_f1 = f1_score(true_labels_cv, deep_preds, average='macro')
    deep_lat = float(np.mean(deep_times))

    print("\n" + "=" * 50)
    print("CLOSED-SET IDENTIFICATION BENCHMARK (5-FOLD CV)")
    print("=" * 50)
    print(f"1. LBPH Face Recognizer  : Accuracy = {lbph_acc * 100:.2f}%, Macro F1 = {lbph_f1 * 100:.2f}%, Latency = {lbph_lat:.2f} ms")
    print(f"2. Eigenfaces (PCA + SVM): Accuracy = {eigen_acc * 100:.2f}%, Macro F1 = {eigen_f1 * 100:.2f}%, Latency = {eigen_lat:.2f} ms")
    print(f"3. Deep Metric Embeddings: Accuracy = {deep_acc * 100:.2f}%, Macro F1 = {deep_f1 * 100:.2f}%, Latency = {deep_lat:.2f} ms")

    # 2. Pairwise Verification Distance Analysis (Genuine vs Impostor)
    # Cosine Distance = 1 - dot(v1, v2) for normalized vectors
    genuine_distances = []
    impostor_distances = []

    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            cos_sim = float(np.dot(all_deep_embeddings[i], all_deep_embeddings[j]))
            cos_dist = 1.0 - cos_sim
            if all_labels[i] == all_labels[j]:
                genuine_distances.append(cos_dist)
            else:
                impostor_distances.append(cos_dist)

    mean_gen_dist = float(np.mean(genuine_distances))
    mean_imp_dist = float(np.mean(impostor_distances))
    distance_margin = mean_imp_dist - mean_gen_dist

    # Verification ROC-AUC (Genuine = class 1, Impostor = class 0)
    y_true_pairs = [1] * len(genuine_distances) + [0] * len(impostor_distances)
    # Similarity scores (higher is more likely genuine)
    y_scores_pairs = [1.0 - d for d in genuine_distances] + [1.0 - d for d in impostor_distances]
    verification_auc = float(roc_auc_score(y_true_pairs, y_scores_pairs))

    print("\n" + "=" * 50)
    print("PAIRWISE BIOMETRIC VERIFICATION (GENUINE vs IMPOSTOR)")
    print("=" * 50)
    print(f"Total pairs evaluated       : {len(y_true_pairs)} ({len(genuine_distances)} Genuine, {len(impostor_distances)} Impostor)")
    print(f"Mean Genuine Cosine Distance : {mean_gen_dist:.4f}")
    print(f"Mean Impostor Cosine Distance: {mean_imp_dist:.4f}")
    print(f"Biometric Separation Margin  : {distance_margin:.4f}")
    print(f"Verification ROC-AUC Score   : {verification_auc * 100:.2f}%")

    # 3. Open-Set Evaluation (Testing with Unseen Impostor Probes)
    impostor_files = sorted(glob.glob(os.path.join(IMPOSTOR_DIR, '*.*')))
    impostor_crops_bgr = []
    for ip in impostor_files:
        bgr = cv2.imread(ip)
        if bgr is not None:
            _, c_bgr = extract_face(bgr, face_cascade)
            impostor_crops_bgr.append(c_bgr)

    # Train full Deep Metric model on all known faces
    full_deep_model = DeepMetricRecognizer(verification_threshold=0.55)
    full_deep_model.fit(all_crops_bgr, all_labels)

    # Test on known faces (should be verified as known)
    known_eval = full_deep_model.predict(all_crops_bgr)
    known_verified_correct = sum(1 for p, y in zip(known_eval, all_labels) if p['label'] == y)
    known_acc_pct = (known_verified_correct / len(all_labels)) * 100.0

    # Test on impostors (should be rejected as 'Unknown')
    impostor_eval = full_deep_model.predict(impostor_crops_bgr)
    impostors_rejected = sum(1 for p in impostor_eval if p['label'] == 'Unknown')
    impostor_rejection_pct = (impostors_rejected / len(impostor_crops_bgr)) * 100.0 if impostor_crops_bgr else 100.0

    print("\n" + "=" * 50)
    print("OPEN-SET RECOGNITION (VERIFICATION THRESHOLD = 0.55)")
    print("=" * 50)
    print(f"Known Faces Correctly Verified: {known_verified_correct}/{len(all_labels)} ({known_acc_pct:.1f}%)")
    print(f"Impostor Faces Correctly Rejected: {impostors_rejected}/{len(impostor_crops_bgr)} ({impostor_rejection_pct:.1f}%)")

    # Confusion matrix for top model
    cm = confusion_matrix(true_labels_cv, deep_preds, labels=unique_classes).tolist()

    # Save benchmark payload
    benchmark_data = {
        "classes": unique_classes,
        "n_samples": n_samples,
        "n_impostors": len(impostor_crops_bgr),
        "models": {
            "lbph": {
                "name": "LBPH Face Recognizer",
                "accuracy_pct": float(lbph_acc * 100.0),
                "macro_f1_pct": float(lbph_f1 * 100.0),
                "avg_latency_ms": float(lbph_lat),
                "predictions": lbph_preds
            },
            "eigenfaces": {
                "name": "Eigenfaces (PCA + SVM)",
                "accuracy_pct": float(eigen_acc * 100.0),
                "macro_f1_pct": float(eigen_f1 * 100.0),
                "avg_latency_ms": float(eigen_lat),
                "predictions": eigen_preds
            },
            "deep_metric": {
                "name": "Deep Metric Embeddings (MobileNetV2)",
                "accuracy_pct": float(deep_acc * 100.0),
                "macro_f1_pct": float(deep_f1 * 100.0),
                "avg_latency_ms": float(deep_lat),
                "predictions": deep_preds
            }
        },
        "ground_truth_cv": true_labels_cv,
        "confusion_matrix_deep": cm,
        "verification": {
            "mean_genuine_distance": mean_gen_dist,
            "mean_impostor_distance": mean_imp_dist,
            "separation_margin": distance_margin,
            "roc_auc_pct": float(verification_auc * 100.0),
            "genuine_distances": genuine_distances,
            "impostor_distances": impostor_distances
        },
        "open_set": {
            "known_accuracy_pct": float(known_acc_pct),
            "impostor_rejection_pct": float(impostor_rejection_pct),
            "sample_impostor_sims": [float(p['cosine_similarity']) for p in impostor_eval]
        }
    }

    with open(BENCHMARK_PATH, 'w', encoding='utf-8') as f:
        json.dump(benchmark_data, f, indent=2)

    print(f"\n[OK] Benchmark saved successfully to: {BENCHMARK_PATH}")


if __name__ == '__main__':
    run_benchmark()
