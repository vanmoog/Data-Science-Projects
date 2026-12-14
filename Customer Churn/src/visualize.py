"""
Visualisierungs-Modul fuer Customer Churn.
Erstellt ein 4-teiliges Dashboard:
1. Confusion Matrix Vergleich: Standard vs. Balanced (Visualisierung von False Negatives vs. False Positives)
2. ROC-Kurve & Precision-Recall-Kurve
3. Feature Importances / Koeffizienten-Einfluss
4. Churn-Risiko-Verteilung der 6 neuen Kunden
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
from .pipeline import build_churn_pipeline, get_feature_names


def generate_churn_dashboard(output_path: Path = None):
    """
    Generiert das Churn-Dashboard und speichert es ab.
    """
    if output_path is None:
        figures_dir = Path(__file__).resolve().parent.parent / "figures"
        figures_dir.mkdir(exist_ok=True)
        output_path = figures_dir / "churn_evaluation_dashboard.png"

    df = load_data()
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Standard Logistic Regression
    pipe_std = build_churn_pipeline(classifier=LogisticRegression(random_state=42, max_iter=1000))
    pipe_std.fit(X_train, y_train)
    y_pred_std = pipe_std.predict(X_test)
    y_prob_std = pipe_std.predict_proba(X_test)[:, 1]

    # 2. Balanced Logistic Regression
    pipe_bal = build_churn_pipeline(classifier=LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000))
    pipe_bal.fit(X_train, y_train)
    y_pred_bal = pipe_bal.predict(X_test)
    y_prob_bal = pipe_bal.predict_proba(X_test)[:, 1]

    # Style Setup
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("Customer Churn: Model Evaluation & Business Risk Dashboard", fontsize=16, fontweight="bold", y=0.98)

    # [Subplot 1] Confusion Matrix Vergleich: Standard vs. Balanced
    ax1 = axes[0, 0]
    cm_std = confusion_matrix(y_test, y_pred_std)
    cm_bal = confusion_matrix(y_test, y_pred_bal)

    # Side-by-side annotation matrix or side-by-side bars
    # Wir stellen die CM des Balanced-Modells mit Hervorhebung dar
    sns.heatmap(cm_bal, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax1,
                xticklabels=["Bleibt (0)", "Kündigt (1)"],
                yticklabels=["Tatsächlich Bleibt", "Tatsächlich Kündigt"],
                annot_kws={"size": 14, "weight": "bold"})
    ax1.set_title(f"Confusion Matrix: Balanced Model (Test N={len(y_test)})\n"
                  f"Standard verpasste {cm_std[1, 0]} Churner, Balanced nur noch {cm_bal[1, 0]}!", 
                  fontsize=12, fontweight="bold")
    ax1.set_xlabel("Vorhergesagte Klasse", fontweight="bold")
    ax1.set_ylabel("Tatsächliche Klasse", fontweight="bold")

    # [Subplot 2] Precision-Recall & ROC Kurven
    ax2 = axes[0, 1]
    fpr_std, tpr_std, _ = roc_curve(y_test, y_prob_std)
    fpr_bal, tpr_bal, _ = roc_curve(y_test, y_prob_bal)
    auc_std = auc(fpr_std, tpr_std)
    auc_bal = auc(fpr_bal, tpr_bal)

    ax2.plot(fpr_std, tpr_std, label=f"Standard LR (ROC-AUC = {auc_std:.3f})", color="#6c757d", linestyle="--", lw=2)
    ax2.plot(fpr_bal, tpr_bal, label=f"Balanced LR (ROC-AUC = {auc_bal:.3f})", color="#007bff", lw=2.5)
    ax2.plot([0, 1], [0, 1], color="black", linestyle=":", alpha=0.5)
    ax2.set_title("ROC-Kurve: Hervorragende Trennschärfe", fontsize=12, fontweight="bold")
    ax2.set_xlabel("False Positive Rate (1 - Spezifität)", fontweight="bold")
    ax2.set_ylabel("True Positive Rate (Recall)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)

    # [Subplot 3] Feature Importances / Koeffizienten
    ax3 = axes[1, 0]
    feature_names = get_feature_names()
    coefs = pipe_bal.named_steps["classifier"].coef_[0]
    coef_series = pd.Series(coefs, index=feature_names).sort_values()

    colors = ["#dc3545" if c > 0 else "#28a745" for c in coef_series.values]
    bars = ax3.barh(coef_series.index, coef_series.values, color=colors, alpha=0.85, edgecolor="black")
    ax3.axvline(0, color="black", linewidth=1)
    ax3.set_title("Feature-Koeffizienten (Log-Odds Impact)\nRot = Erhöht Churn-Risiko | Grün = Reduziert Churn-Risiko", 
                  fontsize=12, fontweight="bold")
    ax3.set_xlabel("Koeffizientenwert (Log-Odds)", fontweight="bold")

    for bar in bars:
        w = bar.get_width()
        ax3.text(w + (0.05 if w >= 0 else -0.15), bar.get_y() + bar.get_height() / 2,
                 f"{w:.2f}", va="center", ha="left" if w >= 0 else "right", fontsize=10, fontweight="bold")

    # [Subplot 4] Inferenz: Risikobewertung der Neukunden
    ax4 = axes[1, 1]
    new_path = Path(__file__).resolve().parent.parent / "data" / "new_customers_1.csv"
    if new_path.exists():
        df_new = pd.read_csv(new_path)
        probs_new = pipe_bal.predict_proba(df_new)[:, 1] * 100
        
        new_df_plot = pd.DataFrame({
            "Company": df_new["Company"] + "\n(" + df_new["Names"] + ")",
            "Churn_Prob": probs_new
        }).sort_values(by="Churn_Prob", ascending=True)

        bar_colors = ["#dc3545" if p >= 70 else ("#ffc107" if p >= 40 else "#28a745") for p in new_df_plot["Churn_Prob"]]
        new_bars = ax4.barh(new_df_plot["Company"], new_df_plot["Churn_Prob"], color=bar_colors, edgecolor="black", alpha=0.85)
        ax4.axvline(50, color="gray", linestyle="--", label="50% Churn-Schwelle")
        ax4.set_xlim(0, 105)
        ax4.set_title("Churn-Risiko der 6 neuen Kunden (new_customers_1.csv)\nRot = Akute Gefahr | Gelb = Beobachten | Grün = Stabil", 
                      fontsize=12, fontweight="bold")
        ax4.set_xlabel("Berechnete Churn-Wahrscheinlichkeit (%)", fontweight="bold")

        for bar in new_bars:
            w = bar.get_width()
            ax4.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Erfolgreich gespeichert: {output_path}")


if __name__ == "__main__":
    generate_churn_dashboard()
