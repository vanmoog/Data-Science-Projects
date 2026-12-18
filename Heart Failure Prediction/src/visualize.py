"""
Visualisierungs-Modul fuer Heart Failure Prediction.
Erstellt ein 4-teiliges klinisches Dashboard:
1. Klinischer Merkmalsraum: Ejection Fraction vs. Serum Creatinine
2. Der Leakage-Effekt: 'Mit time' (Kaggle) vs. 'Ohne time' (Klinische Realitaet)
3. ROC-Kurven der klinischen Modelle
4. Biomarker Odds-Ratios (Treiber der Patientensterblichkeit)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

from .eda import load_data
from .pipeline import build_heart_failure_pipeline, get_feature_names


def generate_heart_failure_dashboard(output_path: Path = None):
    """
    Generiert das 4-teilige Dashboard und speichert es in figures/.
    """
    if output_path is None:
        fig_dir = Path(__file__).resolve().parent.parent / "figures"
        fig_dir.mkdir(exist_ok=True)
        output_path = fig_dir / "heart_failure_dashboard.png"

    df = load_data()
    X = df.drop(columns=["DEATH_EVENT"])
    y = df["DEATH_EVENT"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Style
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Heart Failure Clinical Risk & Target Leakage Analysis", fontsize=16, fontweight="bold", y=0.98)

    # [Subplot 1] Klinischer Merkmalsraum (EF vs. Creatinine)
    ax1 = axes[0, 0]
    surv = df[df["DEATH_EVENT"] == 0]
    dead = df[df["DEATH_EVENT"] == 1]
    
    ax1.scatter(surv["ejection_fraction"], surv["serum_creatinine"], 
                color="#28a745", alpha=0.7, label="Überlebt (0)", edgecolors="black", s=50)
    ax1.scatter(dead["ejection_fraction"], dead["serum_creatinine"], 
                color="#dc3545", alpha=0.85, label="Verstorben (1)", edgecolors="black", s=65, marker="^")
    
    # Kritische Schwellenwerte einzeichnen
    ax1.axvline(35, color="darkred", linestyle="--", alpha=0.7, label="EF-Gefahrenschwelle (< 35%)")
    ax1.axhline(1.4, color="darkorange", linestyle="--", alpha=0.7, label="Kreatinin-Schwelle (>= 1.4 mg/dL)")
    ax1.fill_between([10, 35], 1.4, 10, color="red", alpha=0.12, label="Hochrisikozone (Kardiorenal)")
    
    ax1.set_xlim(10, 85)
    ax1.set_ylim(0.3, 9.7)
    ax1.set_title("Klinischer Entscheidungsraum: Herz- vs. Nierenfunktion", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Ejection Fraction / Auswurffraktion (%)", fontweight="bold")
    ax1.set_ylabel("Serum Creatinine (mg/dL)", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, fontsize=9)

    # [Subplot 2] Der Leakage-Effekt (Mit vs. Ohne time)
    ax2 = axes[0, 1]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    rf_no_time = build_heart_failure_pipeline(RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42), include_time=False)
    rf_with_time = build_heart_failure_pipeline(RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42), include_time=True)
    
    res_no = cross_validate(rf_no_time, X_train, y_train, cv=cv, scoring=["roc_auc", "recall", "accuracy"])
    res_with = cross_validate(rf_with_time, X_train, y_train, cv=cv, scoring=["roc_auc", "recall", "accuracy"])

    metrics = ["ROC-AUC", "Recall", "Accuracy"]
    vals_no = [res_no["test_roc_auc"].mean() * 100, res_no["test_recall"].mean() * 100, res_no["test_accuracy"].mean() * 100]
    vals_with = [res_with["test_roc_auc"].mean() * 100, res_with["test_recall"].mean() * 100, res_with["test_accuracy"].mean() * 100]

    x_idx = np.arange(len(metrics))
    width = 0.35
    b1 = ax2.bar(x_idx - width/2, vals_no, width, label="Valide Praxis (OHNE time)", color="#007bff", edgecolor="black")
    b2 = ax2.bar(x_idx + width/2, vals_with, width, label="Kaggle Leakage (MIT time)", color="#ffc107", edgecolor="black")

    ax2.set_ylabel("Prozentwert (%)", fontweight="bold")
    ax2.set_title("Der Target-Leakage-Effekt: 'Mit time' vs. 'Ohne time'", fontsize=12, fontweight="bold")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(metrics, fontweight="bold")
    ax2.set_ylim(0, 110)
    ax2.legend(loc="lower right", frameon=True)

    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # [Subplot 3] ROC-Kurven der klinischen Modelle (ohne time)
    ax3 = axes[1, 0]
    pipe_lr = build_heart_failure_pipeline(LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000), include_time=False)
    pipe_rf = build_heart_failure_pipeline(RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42), include_time=False)

    pipe_lr.fit(X_train, y_train)
    pipe_rf.fit(X_train, y_train)

    prob_lr = pipe_lr.predict_proba(X_test)[:, 1]
    prob_rf = pipe_rf.predict_proba(X_test)[:, 1]

    fpr_lr, tpr_lr, _ = roc_curve(y_test, prob_lr)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, prob_rf)

    ax3.plot(fpr_lr, tpr_lr, label=f"Balanced Logistic Regression (AUC = {auc(fpr_lr, tpr_lr):.3f})", color="#007bff", lw=2.5)
    ax3.plot(fpr_rf, tpr_rf, label=f"Balanced Random Forest (AUC = {auc(fpr_rf, tpr_rf):.3f})", color="#28a745", lw=2)
    ax3.plot([0, 1], [0, 1], linestyle=":", color="black", alpha=0.5)

    ax3.set_title("ROC-Kurven auf dem ungesehenen Test-Set (N = 60)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("False Positive Rate (1 - Spezifität)", fontweight="bold")
    ax3.set_ylabel("True Positive Rate (Recall / Sensitivität)", fontweight="bold")
    ax3.legend(loc="lower right", frameon=True)

    # [Subplot 4] Biomarker Odds-Ratios (Logistic Regression)
    ax4 = axes[1, 1]
    feature_names = get_feature_names(include_time=False)
    coefs = pipe_lr.named_steps["classifier"].coef_[0]
    odds = np.exp(coefs)
    
    odds_series = pd.Series(odds, index=feature_names).sort_values()
    colors = ["#dc3545" if o > 1.0 else "#28a745" for o in odds_series.values]
    
    bars = ax4.barh(odds_series.index, odds_series.values, color=colors, edgecolor="black", alpha=0.85)
    ax4.axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Neutral (Odds-Ratio = 1.0)")
    ax4.set_title("Biomarker Odds-Ratios (Sterberisiko-Multiplikatoren)\nRot = Erhöht Sterberisiko | Grün = Schützend", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Odds-Ratio [exp(Koeffizient)]", fontweight="bold")
    ax4.legend(loc="lower right", frameon=True)

    for bar in bars:
        w = bar.get_width()
        ax4.text(w + 0.05, bar.get_y() + bar.get_height()/2, f"{w:.2f}x", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Dashboard erfolgreich gespeichert: {output_path}")


if __name__ == "__main__":
    generate_heart_failure_dashboard()
