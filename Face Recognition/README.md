# Computer Vision - Face Recognition Benchmark

End-to-end Comparative Benchmark evaluating classical texture analysis (OpenCV LBPH), linear subspace projections (Eigenfaces / PCA + SVM), and deep metric feature embeddings (MobileNetV2 with Cosine Similarity and Open-Set Verification).

## Overview & Scientific Methodology

Face Recognition differs fundamentally from Face Detection:
- **Detection**: Bounding box localization ("Where is the face?").
- **Recognition**: Biometric identity verification & classification ("Whose face is this?").

### Three Evaluated Paradigms:
1. **Local Binary Patterns Histograms (LBPH - Ahonen et al., 2006)**:
   - Divides grayscale face crops into an 8x8 grid of local spatial cells.
   - Computes local pixel micro-textures (8-neighbor thresholding) and concatenates histograms.
   - Matching via Chi-Square distance. Highly robust against monotonic illumination changes.
2. **Eigenfaces (Turk & Pentland, 1991)**:
   - Flattens normalized face crops into 1D vectors and applies Principal Component Analysis (PCA).
   - Projects faces into a low-dimensional orthogonal subspace capturing global variance (eigenvectors).
   - Classification via regularized Linear Support Vector Machine (LinearSVC).
3. **Deep Metric Feature Embeddings (MobileNetV2 Backbone)**:
   - Deep Convolutional Neural Network pretrained on ImageNet extracts 1,280-dimensional continuous semantic feature embeddings.
   - L2-normalized embeddings matched via Cosine Similarity and nearest centroid distances.
   - Capable of both Closed-Set Identification (Rank-1 Accuracy) and Open-Set Verification (rejecting unknown impostors).

## Directory Structure

```
Face Recognition/
├── cascades/               # Haar Cascade XML models (alt2, eye, smile)
├── data/
│   ├── images/             # Labeled face galleries (5 identities + impostors)
│   │   ├── emilia-clarke/
│   │   ├── kit-harington/
│   │   ├── nikolaj-coster-waldau/
│   │   ├── peter-dinklage/
│   │   ├── t-ak/
│   │   └── impostors/
│   └── face_recognition_benchmark.json
├── figures/
│   ├── eda_patterns.png
│   └── face_recognition_dashboard.png
├── src/
│   ├── __init__.py
│   ├── eda.py              # Exploratory data analysis & feature maps
│   ├── pipeline.py         # Recognizer implementations (LBPH, Eigenfaces, Deep Metric)
│   ├── train.py            # Cross-validation & open-set verification benchmark
│   └── visualize.py        # 4-panel diagnostic dashboard
├── README.md
└── requirements.txt
```

## How to Run

Execute using the project virtual environment:
```powershell
# 1. Exploratory Data Analysis & Texture Map Extraction
python src/eda.py

# 2. Benchmark Pipeline (LBPH vs Eigenfaces vs Deep Metric)
python src/train.py

# 3. Generate Diagnostic Dashboard
python src/visualize.py
```
