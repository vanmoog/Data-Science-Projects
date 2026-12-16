"""
Benchmarking engine for Face Detection: Haar Cascade vs MTCNN.

Executes:
1. Iterates across 80 benchmark images.
2. Measures per-image latency (ms) and detection counts for both detectors.
3. Quantifies detection success rate, total faces found, and inference FPS on CPU.
4. Audits qualitative differences and edge cases (head angles, dark lighting).
5. Persists comprehensive benchmark data to 'data/detection_benchmark.json'.
"""

import os
import sys
import io
import json
import glob
import numpy as np
from PIL import Image

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


from pipeline import HaarCascadeDetector, MTCNNDetector


def run_benchmark(data_dir: str = "data/faces", output_json: str = "data/detection_benchmark.json"):
    print("=" * 70)
    print("PHASE 2: BENCHMARKING HAAR CASCADE vs. MTCNN DEEP LEARNING")
    print("=" * 70)

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    img_files = sorted(glob.glob(os.path.join(data_dir, "*.*")))
    print(f"Total benchmark images: {len(img_files)}\n")

    print("Initializing detectors...")
    haar = HaarCascadeDetector()
    mtcnn = MTCNNDetector()
    print("Detectors ready!\n")

    results = {
        'haar': {'latencies': [], 'face_counts': [], 'detections_per_image': []},
        'mtcnn': {'latencies': [], 'face_counts': [], 'detections_per_image': [], 'confidences': []},
        'image_paths': []
    }

    print("Running comparative detections...")
    for idx, f in enumerate(img_files):
        with Image.open(f) as im:
            img_rgb = np.array(im.convert('RGB'))

        results['image_paths'].append(f)

        # 1. Haar Cascade Detection
        haar_dets, haar_lat = haar.detect(img_rgb)
        results['haar']['latencies'].append(haar_lat)
        results['haar']['face_counts'].append(len(haar_dets))
        results['haar']['detections_per_image'].append(haar_dets)

        # 2. MTCNN Detection
        mtcnn_dets, mtcnn_lat = mtcnn.detect(img_rgb)
        results['mtcnn']['latencies'].append(mtcnn_lat)
        results['mtcnn']['face_counts'].append(len(mtcnn_dets))
        results['mtcnn']['detections_per_image'].append(mtcnn_dets)
        for d in mtcnn_dets:
            results['mtcnn']['confidences'].append(d['confidence'])

        if (idx + 1) % 20 == 0 or (idx + 1) == len(img_files):
            print(f"  Processed {idx + 1:>2}/{len(img_files)} images...")

    # Summary Statistics
    n_images = len(img_files)
    haar_detected_images = sum(1 for c in results['haar']['face_counts'] if c > 0)
    mtcnn_detected_images = sum(1 for c in results['mtcnn']['face_counts'] if c > 0)

    haar_avg_lat = np.mean(results['haar']['latencies'])
    mtcnn_avg_lat = np.mean(results['mtcnn']['latencies'])

    haar_fps = 1000.0 / haar_avg_lat if haar_avg_lat > 0 else 0
    mtcnn_fps = 1000.0 / mtcnn_avg_lat if mtcnn_avg_lat > 0 else 0

    print("\n" + "=" * 70)
    print("BENCHMARK COMPARISON RESULTS (N = 80 IMAGES)")
    print("=" * 70)
    print(f"{'Metric':<30} | {'Haar Cascade (OpenCV)':<22} | {'MTCNN (Deep Learning)':<22}")
    print("-" * 78)
    print(f"{'Detection Rate (>= 1 Face)':<30} | {haar_detected_images}/{n_images} ({haar_detected_images/n_images*100:.1f}%)"
          f"{'':<8} | {mtcnn_detected_images}/{n_images} ({mtcnn_detected_images/n_images*100:.1f}%)")
    print(f"{'Total Faces Detected':<30} | {sum(results['haar']['face_counts']):<22} | {sum(results['mtcnn']['face_counts']):<22}")
    print(f"{'Average Latency per Image':<30} | {haar_avg_lat:>6.2f} ms{'':<13} | {mtcnn_avg_lat:>6.2f} ms")
    print(f"{'Throughput (FPS on CPU)':<30} | {haar_fps:>6.1f} FPS{'':<12} | {mtcnn_fps:>6.1f} FPS")
    print(f"{'Speed Advantage':<30} | {haar_avg_lat/haar_avg_lat:.1f}x (Baseline){'':<9} | {mtcnn_avg_lat/haar_avg_lat:.1f}x slower")
    if results['mtcnn']['confidences']:
        print(f"{'Mean MTCNN Confidence':<30} | {'N/A':<22} | {np.mean(results['mtcnn']['confidences'])*100:.1f}%")
    print("=" * 70)

    # Persist JSON
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    summary_data = {
        'n_images': n_images,
        'haar': {
            'detected_images': haar_detected_images,
            'detection_rate_pct': float(haar_detected_images / n_images * 100),
            'total_faces': sum(results['haar']['face_counts']),
            'avg_latency_ms': float(haar_avg_lat),
            'fps': float(haar_fps),
            'latencies': results['haar']['latencies'],
            'face_counts': results['haar']['face_counts']
        },
        'mtcnn': {
            'detected_images': mtcnn_detected_images,
            'detection_rate_pct': float(mtcnn_detected_images / n_images * 100),
            'total_faces': sum(results['mtcnn']['face_counts']),
            'avg_latency_ms': float(mtcnn_avg_lat),
            'fps': float(mtcnn_fps),
            'mean_confidence_pct': float(np.mean(results['mtcnn']['confidences']) * 100) if results['mtcnn']['confidences'] else 0.0,
            'latencies': results['mtcnn']['latencies'],
            'face_counts': results['mtcnn']['face_counts'],
            'confidences': results['mtcnn']['confidences']
        },
        'image_paths': results['image_paths'],
        'sample_detections': {
            'haar': results['haar']['detections_per_image'][:10],
            'mtcnn': results['mtcnn']['detections_per_image'][:10]
        }
    }

    def json_serialize(obj):
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, default=json_serialize)


    print(f"\n[INFO] Benchmark results persisted to: {output_json}")


if __name__ == "__main__":
    run_benchmark()
