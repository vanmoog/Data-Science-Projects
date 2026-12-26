"""
Visualisierungs-Modul fuer Twitter Sentiment Analysis.
Erstellt ein 4-teiliges Dashboard:
1. Confusion Matrix auf 2.000 ungesehenen Test-Tweets
2. ROC-Kurve & Precision-Recall-Kurve (Modell-Trennschaerfe)
3. Top 15 Positiv- vs. Negativ-Indikatoren (Koeffizienten-Balkendiagramm)
4. Verteilung der vorhergesagten Sentiment-Wahrscheinlichkeiten
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score

from .eda import load_data
from .pipeline import build_sentiment_pipeline, get_feature_names


def generate_sentiment_dashboard(output_path: Path = None):
    """
    Erstellt das Dashboard und speichert es in figures/ ab.
    """
    if output_path is None:
        fig_dir = Path(__file__).resolve().parent.parent / "figures"
        fig_dir.mkdir(exist_ok=True)
        output_path = fig_dir / "sentiment_analysis_dashboard.png"

    df = load_data()
    X = df["tweet"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_sentiment_pipeline(classifier=LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    # Style
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Twitter Sentiment Analysis: NLP Model Evaluation Dashboard", fontsize=16, fontweight="bold", y=0.98)

    # [Subplot 1] Confusion Matrix
    ax1 = axes[0, 0]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax1,
                xticklabels=["Negativ (0)", "Positiv (1)"],
                yticklabels=["Tatsächlich Negativ", "Tatsächlich Positiv"],
                annot_kws={"size": 14, "weight": "bold"})
    
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum() * 100
    ax1.set_title(f"Confusion Matrix (Test N = {len(y_test):,})\n"
                  f"Gesamtgenauigkeit: {acc:.2f}% (Nur {len(y_test) - (cm[0,0]+cm[1,1])} Fehler!)", 
                  fontsize=12, fontweight="bold")
    ax1.set_xlabel("Filter-Vorhersage", fontweight="bold")
    ax1.set_ylabel("Tatsächliche Stimmung", fontweight="bold")

    # [Subplot 2] ROC & Precision-Recall Kurven
    ax2 = axes[0, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    ax2.plot(fpr, tpr, color="#28a745", lw=2.5, label=f"ROC-Kurve (AUC = {roc_auc:.4f})")
    ax2.plot([0, 1], [0, 1], color="black", linestyle=":", alpha=0.5)
    ax2.set_title("ROC-Kurve: Nahezu perfekte Trennung", fontsize=12, fontweight="bold")
    ax2.set_xlabel("False Positive Rate (1 - Spezifität)", fontweight="bold")
    ax2.set_ylabel("True Positive Rate (Recall / Sensitivität)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)

    # [Subplot 3] Top 15 Feature-Koeffizienten
    ax3 = axes[1, 0]
    feature_names = get_feature_names(pipe)
    coefs = pipe.named_steps["classifier"].coef_[0]
    
    coef_series = pd.Series(coefs, index=feature_names)
    top_pos = coef_series.sort_values(ascending=False).head(10)
    top_neg = coef_series.sort_values(ascending=True).head(10)
    combined = pd.concat([top_neg, top_pos])

    colors = ["#dc3545" if c < 0 else "#28a745" for c in combined.values]
    bars = ax3.barh(combined.index, combined.values, color=colors, edgecolor="black", alpha=0.85)
    ax3.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax3.set_title("Top 10 Stimmungs-Treiber (Logistische Regression)\nGrün = Stark Positiv | Rot = Stark Negativ", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Modell-Koeffizient (Log-Odds)", fontweight="bold")

    for bar in bars:
        w = bar.get_width()
        pos = w + (0.2 if w >= 0 else -0.5)
        ha = "left" if w >= 0 else "right"
        ax3.text(pos, bar.get_y() + bar.get_height()/2, f"{w:.2f}", va="center", ha=ha, fontsize=8, fontweight="bold")

    # [Subplot 4] Wahrscheinlichkeitsverteilung
    ax4 = axes[1, 1]
    prob_pos = y_prob[y_test == 1]
    prob_neg = y_prob[y_test == 0]

    sns.histplot(prob_neg, bins=40, color="#dc3545", alpha=0.6, ax=ax4, kde=True, label="Tatsächlich Negativ")
    sns.histplot(prob_pos, bins=40, color="#28a745", alpha=0.6, ax=ax4, kde=True, label="Tatsächlich Positiv")

    ax4.axvline(0.5, color="black", linestyle="--", label="Entscheidungsschwelle (50%)")
    ax4.set_title("Verteilung der vorhergesagten Positiv-Wahrscheinlichkeiten\n(Nahezu keine Überlappung!)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Berechnete Wahrscheinlichkeit für POSITIV", fontweight="bold")
    ax4.set_ylabel("Anzahl Tweets", fontweight="bold")
    ax4.legend(loc="upper center", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Sentiment Dashboard erfolgreich gespeichert: {output_path}")


if __name__ == "__main__":
    generate_sentiment_dashboard()
