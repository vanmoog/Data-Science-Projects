"""
Visualisierungs-Modul fuer Message Spam Filtering.
Erstellt ein 4-teiliges NLP-Dashboard:
1. Confusion Matrix mit Fokus auf False Positives (Null-Toleranz fuer geblockte echte SMS)
2. Precision-Recall-Kurve des Spamfilters
3. Top 15 Signal-Wortgewichte (Spam-Treiber vs. Ham-Treiber)
4. Metadaten-Analyse: Grossbuchstaben & Sonderzeichen im Vergleich
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score

from .eda import load_data
from .pipeline import build_spam_pipeline, get_feature_names


def generate_spam_dashboard(output_path: Path = None):
    """
    Erstellt das Dashboard und speichert es in figures/ ab.
    """
    if output_path is None:
        fig_dir = Path(__file__).resolve().parent.parent / "figures"
        fig_dir.mkdir(exist_ok=True)
        output_path = fig_dir / "spam_filtering_dashboard.png"

    df = load_data()
    X = pd.DataFrame({"Message": df["Message"]})
    y = (df["Class"] == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline mit Logistic Regression fuer Wahrscheinlichkeiten und interpretierbare Gewichte
    pipe = build_spam_pipeline(classifier=LogisticRegression(C=10.0, max_iter=1000, random_state=42))
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    # Style
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Message Spam Filtering: NLP Evaluation & Precision Dashboard", fontsize=16, fontweight="bold", y=0.98)

    # [Subplot 1] Confusion Matrix
    ax1 = axes[0, 0]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax1,
                xticklabels=["Ham (Zulassen)", "Spam (Blockieren)"],
                yticklabels=["Tatsächlich Ham", "Tatsächlich Spam"],
                annot_kws={"size": 14, "weight": "bold"})
    
    fp = cm[0, 1]
    title_color = "green" if fp <= 1 else "red"
    ax1.set_title(f"Confusion Matrix (Test N = {len(y_test):,})\n"
                  f"Fehlalarme (False Positives): {fp} von {cm[0].sum()} echten SMS!", 
                  fontsize=12, fontweight="bold", color=title_color)
    ax1.set_xlabel("Filter-Vorhersage", fontweight="bold")
    ax1.set_ylabel("Tatsächliche SMS-Klasse", fontweight="bold")

    # [Subplot 2] Precision-Recall Kurve
    ax2 = axes[0, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    
    ax2.plot(recall, precision, color="#007bff", lw=2.5, label=f"Spam-Filter (AP = {ap:.3f})")
    ax2.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    ax2.set_title("Precision-Recall-Kurve (Fokus auf Zero False Positives)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall (Anteil gefangener Spam-Nachrichten)", fontweight="bold")
    ax2.set_ylabel("Precision (Zuverlässigkeit der Spam-Alarme)", fontweight="bold")
    ax2.set_ylim(0.7, 1.05)
    ax2.legend(loc="lower left", frameon=True)

    # [Subplot 3] Top 20 Signal-Wörter (Koeffizienten)
    ax3 = axes[1, 0]
    feature_names = get_feature_names(pipe)
    coefs = pipe.named_steps["classifier"].coef_[0]
    
    coef_series = pd.Series(coefs, index=feature_names)
    top_spam = coef_series.sort_values(ascending=False).head(10)
    top_ham = coef_series.sort_values(ascending=True).head(10)
    combined = pd.concat([top_ham, top_spam])

    colors = ["#28a745" if c < 0 else "#dc3545" for c in combined.values]
    bars = ax3.barh(combined.index, combined.values, color=colors, edgecolor="black", alpha=0.85)
    ax3.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax3.set_title("Top-Feature-Gewichte (Logistische Regression)\nRot = Starke Spam-Indikatoren | Grün = Legitime Ham-Indikatoren", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Modell-Koeffizient (Einfluss auf Spam-Score)", fontweight="bold")

    for bar in bars:
        w = bar.get_width()
        pos = w + (0.15 if w >= 0 else -0.4)
        ha = "left" if w >= 0 else "right"
        ax3.text(pos, bar.get_y() + bar.get_height()/2, f"{w:.2f}", va="center", ha=ha, fontsize=8, fontweight="bold")

    # [Subplot 4] Metadaten-Verteilung (Caps & Ausrufezeichen)
    ax4 = axes[1, 1]
    # Aus EDA: Durchschnittswerte
    df_meta = pd.DataFrame({
        "Kategorie": ["Großbuchstaben", "Ausrufezeichen (!)", "Währungszeichen ($/£)", "Wortanzahl (x10)"],
        "Ham (Legitim)": [4.04, 0.17, 0.00, 14.2 / 10],
        "Spam": [15.44, 0.73, 0.44, 23.85 / 10]
    })
    
    x_idx = np.arange(len(df_meta))
    width = 0.35
    b1 = ax4.bar(x_idx - width/2, df_meta["Ham (Legitim)"], width, label="Ham (Legitime SMS)", color="#28a745", edgecolor="black", alpha=0.85)
    b2 = ax4.bar(x_idx + width/2, df_meta["Spam"], width, label="Spam (Werbung/Phishing)", color="#dc3545", edgecolor="black", alpha=0.85)
    
    ax4.set_xticks(x_idx)
    ax4.set_xticklabels(df_meta["Kategorie"], fontweight="bold")
    ax4.set_title("Vergleich struktureller Textmerkmale (Metadaten)", fontsize=12, fontweight="bold")
    ax4.set_ylabel("Durchschnittliche Häufigkeit pro SMS", fontweight="bold")
    ax4.legend(loc="upper left", frameon=True)

    for bar in b1:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2, h + 0.3, f"{h:.1f}", ha="center", fontsize=9, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2, h + 0.3, f"{h:.1f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"NLP Dashboard erfolgreich gespeichert: {output_path}")


if __name__ == "__main__":
    generate_spam_dashboard()
