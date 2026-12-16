"""
Diagnostic Visualization Dashboard for Face Detection.

Generates a publication-quality 4-panel figure (figures/face_detection_dashboard.png):
1. Side-by-Side Qualitative Comparison: Haar Cascade (Cyan) vs MTCNN (Green) on sample faces.
2. 5-Point Facial Landmark Geometry: Zoomed view of MTCNN landmarks (eyes, nose, mouth corners).
3. Latency & Throughput Benchmark: Runtime (ms) and FPS comparison on CPU.
4. Detection Counts & Confidence Distribution across all 80 benchmark images.
"""

import os
import sys
import io
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def generate_dashboard(
    benchmark_json: str = "data/detection_benchmark.json",
    output_path: str = "figures/face_detection_dashboard.png"
):
    print("=" * 70)
    print("PHASE 3: GENERATING FACE DETECTION DIAGNOSTIC DASHBOARD")
    print("=" * 70)

    if not os.path.exists(benchmark_json):
        raise FileNotFoundError(f"Benchmark results not found: {benchmark_json}")

    with open(benchmark_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams['font.sans-serif'] = 'Segoe UI, DejaVu Sans, Arial, Helvetica'

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

    # -------------------------------------------------------------
    # Panel 1: Side-by-Side Detection Comparison (Haar vs MTCNN)
    # -------------------------------------------------------------
    sub_gs1 = gs[0, 0].subgridspec(2, 3, wspace=0.15, hspace=0.25)
    sample_paths = data['image_paths'][:3]
    haar_samples = data['sample_detections']['haar'][:3]
    mtcnn_samples = data['sample_detections']['mtcnn'][:3]

    for i, p in enumerate(sample_paths):
        # Haar Row (Top)
        ax_haar = fig.add_subplot(sub_gs1[0, i])
        with Image.open(p) as im:
            im_draw = im.convert('RGB')
            draw = ImageDraw.Draw(im_draw)
            for det in haar_samples[i]:
                x, y, w, h = det['box']
                draw.rectangle([x, y, x + w, y + h], outline="#00b4d8", width=3)
            ax_haar.imshow(im_draw)
        ax_haar.set_xticks([])
        ax_haar.set_yticks([])
        ax_haar.set_title(f"Haar: {len(haar_samples[i])} Face(s)", fontsize=10, fontweight='bold', color='#0077b6')

        # MTCNN Row (Bottom)
        ax_mtcnn = fig.add_subplot(sub_gs1[1, i])
        with Image.open(p) as im:
            im_draw = im.convert('RGB')
            draw = ImageDraw.Draw(im_draw)
            for det in mtcnn_samples[i]:
                x, y, w, h = det['box']
                draw.rectangle([x, y, x + w, y + h], outline="#2b9348", width=3)
                if det.get('landmarks'):
                    for pt_name, (lx, ly) in det['landmarks'].items():
                        draw.ellipse([lx - 3, ly - 3, lx + 3, ly + 3], fill="#e63946")
            ax_mtcnn.imshow(im_draw)
        ax_mtcnn.set_xticks([])
        ax_mtcnn.set_yticks([])
        conf_str = f"{mtcnn_samples[i][0]['confidence']*100:.0f}%" if mtcnn_samples[i] else "None"
        ax_mtcnn.set_title(f"MTCNN: {len(mtcnn_samples[i])} Face ({conf_str})", fontsize=10, fontweight='bold', color='#2b9348')

    fig.text(0.28, 0.95, "Panel 1: Visual Detections (Top: Haar [Cyan] | Bottom: MTCNN [Green + Landmarks])",
             fontsize=13, fontweight='bold', ha='center')

    # -------------------------------------------------------------
    # Panel 2: Facial Landmark Geometry Zoom (MTCNN)
    # -------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    zoom_path = sample_paths[0]
    with Image.open(zoom_path) as im:
        zoom_im = im.convert('RGB')
        draw2 = ImageDraw.Draw(zoom_im)
        for det in mtcnn_samples[0]:
            x, y, w, h = det['box']
            draw2.rectangle([x, y, x + w, y + h], outline="#2b9348", width=4)
            if det.get('landmarks'):
                pts = det['landmarks']
                colors = {'left_eye': '#0077b6', 'right_eye': '#0077b6', 'nose': '#e63946',
                          'mouth_left': '#f77f00', 'mouth_right': '#f77f00'}
                for pt_name, (lx, ly) in pts.items():
                    c = colors.get(pt_name, '#e63946')
                    draw2.ellipse([lx - 5, ly - 5, lx + 5, ly + 5], fill=c, outline='white', width=1)
        ax2.imshow(zoom_im)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("Panel 2: Deep 5-Point Facial Landmark Geometry (MTCNN)\n(Eyes [Blue], Nose [Red], Mouth Corners [Orange])",
                  fontsize=14, fontweight='bold', pad=12)

    # -------------------------------------------------------------
    # Panel 3: Latency & Throughput Benchmark
    # -------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    methods = ['Haar Cascade\n(Viola-Jones 2001)', 'MTCNN\n(Deep CNN 2016)']
    latencies = [data['haar']['avg_latency_ms'], data['mtcnn']['avg_latency_ms']]
    fps_values = [data['haar']['fps'], data['mtcnn']['fps']]

    x = np.arange(len(methods))
    width = 0.35

    bar1 = ax3.bar(x - width/2, latencies, width, label='Latency (ms/image)', color='#0077b6', alpha=0.85)
    ax3_fps = ax3.twinx()
    bar2 = ax3_fps.bar(x + width/2, fps_values, width, label='Throughput (FPS)', color='#5cb85c', alpha=0.85)

    ax3.set_ylabel("Average Latency per Image (ms)", fontsize=12, labelpad=8, color='#0077b6')
    ax3_fps.set_ylabel("Frames Per Second (FPS on CPU)", fontsize=12, labelpad=8, color='#5cb85c')
    ax3.set_xticks(x)
    ax3.set_xticklabels(methods, fontsize=11, fontweight='bold')
    ax3.set_title("Panel 3: Runtime Speed & Latency Benchmark\n(The Classic Speed vs. Accuracy Trade-off)",
                  fontsize=14, fontweight='bold', pad=12)

    # Annotate bars
    for b in bar1:
        h = b.get_height()
        ax3.annotate(f"{h:.1f} ms", xy=(b.get_x() + b.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')
    for b in bar2:
        h = b.get_height()
        ax3_fps.annotate(f"{h:.1f} FPS", xy=(b.get_x() + b.get_width()/2, h),
                         xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    # Combined legend
    lines = [bar1, bar2]
    labels = ['Latency (ms/image)', 'Throughput (FPS)']
    ax3.legend(lines, labels, loc='upper center', frameon=True, facecolor='white', framealpha=0.9)

    # -------------------------------------------------------------
    # Panel 4: Detection Performance & Confidence Distribution
    # -------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    metric_labels = ['Images with >=1 Face', 'Total Detected Faces']
    haar_counts = [data['haar']['detected_images'], data['haar']['total_faces']]
    mtcnn_counts = [data['mtcnn']['detected_images'], data['mtcnn']['total_faces']]

    x4 = np.arange(len(metric_labels))
    w4 = 0.35

    b1 = ax4.bar(x4 - w4/2, haar_counts, w4, label=f"Haar Cascade ({data['haar']['detection_rate_pct']:.1f}%)", color='#0077b6', alpha=0.85)
    b2 = ax4.bar(x4 + w4/2, mtcnn_counts, w4, label=f"MTCNN ({data['mtcnn']['detection_rate_pct']:.1f}%, Mean Conf: {data['mtcnn']['mean_confidence_pct']:.1f}%)", color='#2b9348', alpha=0.85)

    ax4.set_xticks(x4)
    ax4.set_xticklabels(metric_labels, fontsize=11, fontweight='bold')
    ax4.set_ylabel("Count (out of 80 Benchmark Images)", fontsize=12, labelpad=8)
    ax4.set_title(f"Panel 4: Detection Reliability & Yield\n(Benchmark: 80 Real Face Images)",
                  fontsize=14, fontweight='bold', pad=12)
    ax4.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)

    for b in b1:
        h = b.get_height()
        ax4.annotate(f"{int(h)}", xy=(b.get_x() + b.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')
    for b in b2:
        h = b.get_height()
        ax4.annotate(f"{int(h)}", xy=(b.get_x() + b.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    plt.suptitle("Face Detection Architecture Comparison - Haar Cascade vs. MTCNN",
                 fontsize=18, fontweight='bold', y=0.99)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Dashboard saved successfully to: {output_path}")


if __name__ == "__main__":
    generate_dashboard()
