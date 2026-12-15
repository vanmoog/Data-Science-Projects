"""
Visualisierungs-Modul fuer Cyber-Bullying Prediction.
Erstellt ein 4-teiliges Dashboard:
1. Das Accuracy-Paradoxon (Accuracy vs. Recall Vergleich)
2. Confusion Matrix des Balanced-Modells auf dem Test-Set
3. Precision-Recall-Kurve
4. Top 15 toxische Cyber-Bullying Signalwoerter
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score

from .eda import load_data
from .pipeline import build_cyberbullying_pipeline, get_feature_names


def generate_cyberbullying_dashboard(output_path: Path = None):
    """
    Erstellt das Dashboard und speichert es in figures/ ab.
    """
    if output_path is None:
        fig_dir = Path(__file__).resolve().parent.parent / "figures"
        fig_dir.mkdir(exist_ok=True)
        output_path = fig_dir / "cyberbullying_dashboard.png"

    df = load_data()
    X = pd.DataFrame({"text": df["text"]})
    y = (df["answer"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline fuer interpretierbare Wahrscheinlichkeiten und Feature-Koeffizienten
    pipe = build_cyberbullying_pipeline(classifier=LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    # Style
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Cyber-Bullying Detection: NLP Imbalance & Accuracy Paradox Dashboard", fontsize=16, fontweight="bold", y=0.98)

    # [Subplot 1] Das Accuracy-Paradoxon
    ax1 = axes[0, 0]
    models = ["Dummy (Immer 'No')", "Standard SVC (Kaggle)", "Balanced Model (Praxis)"]
    acc_vals = [93.5, 95.3, 91.2]
    rec_vals = [0.0, 39.4, 73.5]

    x_idx = np.arange(len(models))
    width = 0.35
    b1 = ax1.bar(x_idx - width/2, acc_vals, width, label="Accuracy (Täuschend hoch)", color="#6c757d", alpha=0.85, edgecolor="black")
    b2 = ax1.bar(x_idx + width/2, rec_vals, width, label="Recall (Echte Mobbing-Erkennung)", color="#dc3545", alpha=0.85, edgecolor="black")

    ax1.set_title("Das Accuracy-Paradoxon: Warum 95% Accuracy wertlos ist", fontsize=12, fontweight="bold")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(models, fontweight="bold")
    ax1.set_ylabel("Prozentwert (%)", fontweight="bold")
    ax1.set_ylim(0, 110)
    ax1.legend(loc="lower right", frameon=True)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold", color="darkred")

    # [Subplot 2] Confusion Matrix
    ax2 = axes[0, 1]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", cbar=False, ax=ax2,
                xticklabels=["Harmlos (0)", "Mobbing (1)"],
                yticklabels=["Tatsächlich Harmlos", "Tatsächlich Mobbing"],
                annot_kws={"size": 14, "weight": "bold"})
    
    detected = cm[1, 1]
    total_mobbing = cm[1].sum()
    ax2.set_title(f"Confusion Matrix: Balanced Model (Test N = {len(y_test):,})\n"
                  f"Erfolgreich erkannt: {detected} von {total_mobbing} Mobbing-Angriffen ({detected/total_mobbing*100:.1f}%)!",
                  fontsize=12, fontweight="bold")
    ax2.set_xlabel("Filter-Vorhersage", fontweight="bold")
    ax2.set_ylabel("Tatsächliche Klasse", fontweight="bold")

    # [Subplot 3] Precision-Recall Kurve
    ax3 = axes[1, 0]
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)

    ax3.plot(recall, precision, color="#dc3545", lw=2.5, label=f"Balanced NLP Filter (PR-AUC = {ap:.3f})")
    ax3.axhline(y_test.mean(), color="black", linestyle="--", alpha=0.5, label=f"Zufalls-Baseline ({y_test.mean()*100:.1f}%)")
    ax3.set_title("Precision-Recall-Kurve bei 14:1 Klassenungleichgewicht", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Recall (Anteil erkannter Mobbing-Attacken)", fontweight="bold")
    ax3.set_ylabel("Precision (Zuverlässigkeit des Mobbing-Alarms)", fontweight="bold")
    ax3.set_ylim(0, 1.05)
    ax3.legend(loc="upper right", frameon=True)

    # [Subplot 4] Top 15 Toxische Signal-Wörter
    ax4 = axes[1, 1]
    feature_names = get_feature_names(pipe)
    coefs = pipe.named_steps["classifier"].coef_[0]
    
    coef_df = pd.DataFrame({"Feature": feature_names, "Coef": coefs}).sort_values(by="Coef", ascending=False)
    top_toxic = coef_df.head(15).sort_values(by="Coef", ascending=True)

    bars4 = ax4.barh(top_toxic["Feature"], top_toxic["Coef"], color="#dc3545", edgecolor="black", alpha=0.85)
    ax4.set_title("Top 15 stärkste toxische Signal-Wörter / Phrasen\n(Höchste Modell-Gewichte für Cyber-Bullying)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Log-Odds Einfluss auf Mobbing-Klassifikation", fontweight="bold")

    for bar in bars4:
        w = bar.get_width()
        ax4.text(w + 0.08, bar.get_y() + bar.get_height()/2, f"{w:.2f}", va="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Cyber-Bullying Dashboard erfolgreich gespeichert: {output_path}")


if __name__ == "__main__":
    generate_cyberbullying_dashboard()
