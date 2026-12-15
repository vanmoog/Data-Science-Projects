# Computer Vision - Eye Disease Detection Benchmark

End-to-end Deep Transfer Learning pipeline classifying 5 clinical eye conditions from ocular photography, while exposing and fixing the offline data augmentation leakage found in typical open-source implementations.

## Clinical Context & Diseases

1. **Bulging Eyes (Exophthalmus / Proptosis)**:
   - Protrusion of the eyeball from the orbit, characteristically caused by Graves' ophthalmopathy (autoimmune hyperthyroidism).
2. **Cataracts (Katarakt / Grauer Star)**:
   - Clouding and opacification of the natural eye lens, resulting in decreased vision and a cloudy white/grey pupillary reflex.
3. **Crossed Eyes (Strabismus / Schielen)**:
   - Extraocular muscle misalignment causing gaze deviation (esotropia / exotropia).
4. **Glaucoma (Glaukom / Grüner Star)**:
   - Progressive optic neuropathy often associated with elevated intraocular pressure, visible via optic disc excavation and vascular congestion.
5. **Uveitis (Entzündung der Uvea)**:
   - Inflammation of the uveal tract (iris, ciliary body, choroid), presenting with marked ciliary flush (red perimeter surrounding the cornea) and photophobia.

## The Data Leakage Discovery & Fix

In the reference implementation (`model.ipynb`), images were augmented offline (horizontal flips and 180-degree rotations) and saved into an `Augmented Dataset` folder *prior* to a random 80/20 train-test split:
- **Consequence**: The exact same patient eye appeared in both training and test sets in different rotated orientations, yielding artificially inflated, invalid test metrics.
- **Our Fix**: We work strictly with the 246 unique original images. We perform a **Stratified 80/20 Train-Test Split first**, and apply data augmentation (flips, slight rotations, zoom, brightness shifts) **dynamically on-the-fly only on the training set**.

## Directory Structure

```
Eye Disease Detection/
├── data/
│   ├── original/           # 246 unaugmented original images
│   │   ├── bulging_eyes/   # 54 images
│   │   ├── cataracts/      # 59 images
│   │   ├── crossed_eyes/   # 40 images
│   │   ├── glaucoma/       # 39 images
│   │   └── uveitis/        # 54 images
│   └── eye_disease_benchmark.json
├── figures/
│   ├── eda_eye_diseases.png
│   └── eye_disease_dashboard.png
├── src/
│   ├── __init__.py
│   ├── eda.py              # Clinical inspection, aspect ratios & color distributions
│   ├── pipeline.py         # Data loading, on-the-fly augmentation & model architecture
│   ├── train.py            # Clean transfer learning training & evaluation
│   └── visualize.py        # 4-panel publication-ready dashboard
├── README.md
└── requirements.txt
```

## How to Run

Execute using the project virtual environment:
```powershell
# 1. Exploratory Data Analysis
python src/eda.py

# 2. Train and Benchmark (Baseline vs Fine-Tuned CNN)
python src/train.py

# 3. Generate Diagnostic Dashboard
python src/visualize.py
```
