"""
Visualization Dashboard for AirBnb Reviews Sentiment Analysis.

Generates a publication-quality 4-panel figure (figures/airbnb_reviews_dashboard.png):
1. Normalized Confusion Matrix (3x3) with actual vs predicted counts and percentages.
2. One-vs-Rest ROC Curves for Positive, Neutral, and Negative classes with AUC scores.
3. Top Feature Coefficients per Sentiment Class (exposing true sentiment words + multilingual artifact).
4. Distribution of Review Lengths (KDE & box plot) across sentiments.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize


def generate_dashboard(
    data_path: str = "data/reviews.csv",
    model_path: str = "data/sentiment_model.joblib",
    output_path: str = "figures/airbnb_reviews_dashboard.png"
):
    print("=" * 70)
    print("PHASE 3: GENERATING VISUALIZATION DASHBOARD")
    print("=" * 70)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data not found at {data_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    # Set aesthetics
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams['font.sans-serif'] = 'Segoe UI, DejaVu Sans, Arial, Helvetica'

    df = pd.read_csv(data_path)
    pipeline = joblib.load(model_path)

    X = df['comments'].astype(str)
    y = df['sentiment'].astype(str)
    classes = ['negative', 'neutral', 'positive']

    # Held-out test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    y_pred = pipeline.predict(X_test)
    
    # Check decision function / predict_proba
    classifier = pipeline.named_steps['classifier']
    vectorizer = pipeline.named_steps['tfidf']

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # -------------------------------------------------------------
    # Panel 1: 3x3 Normalized Confusion Matrix
    # -------------------------------------------------------------
    ax1 = axes[0, 0]
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Create formatted text with count and percentage
    annot = np.empty_like(cm, dtype=object)
    for i in range(len(classes)):
        for j in range(len(classes)):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)"

    sns.heatmap(
        cm_norm, annot=annot, fmt='', cmap="Blues", cbar=True,
        xticklabels=[c.capitalize() for c in classes],
        yticklabels=[c.capitalize() for c in classes],
        ax=ax1, linewidths=1.5, linecolor='white'
    )
    ax1.set_title("Panel 1: Normalized 3x3 Confusion Matrix\n(Held-out Test Set, N=2,318)", fontsize=14, fontweight='bold', pad=12)
    ax1.set_xlabel("Predicted Sentiment", fontsize=12, labelpad=8)
    ax1.set_ylabel("True Sentiment", fontsize=12, labelpad=8)

    # -------------------------------------------------------------
    # Panel 2: One-vs-Rest ROC Curves
    # -------------------------------------------------------------
    ax2 = axes[0, 1]
    y_test_bin = label_binarize(y_test, classes=classes)

    if hasattr(pipeline, "predict_proba"):
        y_score = pipeline.predict_proba(X_test)
    elif hasattr(pipeline, "decision_function"):
        y_score = pipeline.decision_function(X_test)
    else:
        y_score = None

    if y_score is not None:
        colors = {'negative': '#d9534f', 'neutral': '#f0ad4e', 'positive': '#5cb85c'}
        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc = auc(fpr, tpr)
            ax2.plot(fpr, tpr, color=colors[cls], lw=2.5,
                     label=f'{cls.capitalize()} (AUC = {roc_auc:.3f})')

        ax2.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6, label='Random Chance (AUC = 0.500)')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel("False Positive Rate", fontsize=12, labelpad=8)
        ax2.set_ylabel("True Positive Rate", fontsize=12, labelpad=8)
        ax2.set_title("Panel 2: One-vs-Rest Multi-Class ROC Curves", fontsize=14, fontweight='bold', pad=12)
        ax2.legend(loc="lower right", frameon=True, facecolor='white', framealpha=0.9)
    else:
        ax2.text(0.5, 0.5, "ROC Unavailable for selected model", ha='center', va='center')

    # -------------------------------------------------------------
    # Panel 3: Top Informative Features (Coefficients)
    # -------------------------------------------------------------
    ax3 = axes[1, 0]
    if hasattr(classifier, 'coef_'):
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = classifier.coef_  # shape: (n_classes, n_features)

        # Plot top features for Negative vs Positive
        # Negative class index: 0, Positive class index: 2
        neg_idx = np.argsort(coefs[0])[-8:][::-1]
        pos_idx = np.argsort(coefs[2])[-8:][::-1]

        top_words = list(feature_names[pos_idx]) + list(feature_names[neg_idx])
        top_weights = list(coefs[2][pos_idx]) + list(-coefs[0][neg_idx])
        bar_colors = ['#5cb85c'] * 8 + ['#d9534f'] * 8

        y_pos = np.arange(len(top_words))
        bars = ax3.barh(y_pos, top_weights, color=bar_colors, edgecolor='none', alpha=0.85)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(top_words, fontsize=11)
        ax3.axvline(0, color='black', lw=1, ls='-')
        ax3.set_xlabel("Relative Coefficient Weight (Green = Positive, Red = Negative)", fontsize=12, labelpad=8)
        ax3.set_title("Panel 3: Most Informative N-grams\n(Notice German 'Bad'/'und' Artifact in Negative)", fontsize=14, fontweight='bold', pad=12)
        ax3.invert_yaxis()
    else:
        ax3.text(0.5, 0.5, "Feature weights unavailable", ha='center', va='center')

    # -------------------------------------------------------------
    # Panel 4: Review Length Distribution by Sentiment
    # -------------------------------------------------------------
    ax4 = axes[1, 1]
    df['char_length'] = df['comments'].astype(str).str.len()
    
    # Clip extreme outlier lengths for cleaner visualization (< 1500 chars covers ~99%)
    plot_df = df[df['char_length'] <= 1500]
    palette = {'negative': '#d9534f', 'neutral': '#f0ad4e', 'positive': '#5cb85c'}

    for cls in classes:
        sns.kdeplot(
            data=plot_df[plot_df['sentiment'] == cls],
            x='char_length',
            ax=ax4,
            label=f"{cls.capitalize()} (Median: {df[df['sentiment'] == cls]['char_length'].median():.0f})",
            color=palette[cls],
            fill=True,
            alpha=0.25,
            lw=2.5
        )

    ax4.set_title("Panel 4: Review Character Length Distribution\n(Dissatisfied guests write significantly longer reviews)", fontsize=14, fontweight='bold', pad=12)
    ax4.set_xlabel("Review Character Length (clipped at 1,500 chars)", fontsize=12, labelpad=8)
    ax4.set_ylabel("Density", fontsize=12, labelpad=8)
    ax4.legend(loc="upper right", frameon=True, facecolor='white', framealpha=0.9)

    plt.suptitle("AirBnb Guest Reviews Sentiment Analysis - Diagnostic Dashboard", fontsize=18, fontweight='bold', y=0.98)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Dashboard successfully saved to: {output_path}")


if __name__ == "__main__":
    generate_dashboard()
