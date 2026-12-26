"""
Visualisierungs-Modul fuer das Titanic Survival Prediction Projekt.
Generiert ansprechende, hochaufloesende Visualisierungen fuer EDA und Modell-Evaluation.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from .eda import load_data
from .pipeline import build_full_pipeline

# Modernes Styling konfigurieren
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.2,
    "grid.color": "#F1F5F9",
    "grid.linestyle": "--",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "figure.titleweight": "bold"
})

PLOTS_DIR = Path(__file__).resolve().parent.parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def plot_eda_insights(df: pd.DataFrame) -> Path:
    """Erstellt ein ansprechendes 4-Panel EDA Dashboard."""
    df_plot = df.copy()
    df_plot["HasCabin"] = df_plot["Cabin"].notna().map({True: "Mit Kabine", False: "Ohne Kabine"})
    df_plot["Title"] = df_plot["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    rare_titles = ["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"]
    df_plot["Title"] = df_plot["Title"].replace(rare_titles, "Rare").replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df_plot["FamilySize"] = df_plot["SibSp"] + df_plot["Parch"] + 1

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("Titanic Exploratory Data Analysis: Key Insights", fontsize=18, color="#0F172A", y=0.98)

    # 1. Überlebensrate nach Titel
    title_order = ["Mrs", "Miss", "Master", "Rare", "Mr"]
    title_surv = df_plot.groupby("Title")["Survived"].mean().reindex(title_order) * 100
    colors_title = ["#10B981" if x > 50 else "#F43F5E" for x in title_surv]
    bars1 = axes[0, 0].bar(title_order, title_surv, color=colors_title, width=0.55, edgecolor="#334155", linewidth=1.2)
    axes[0, 0].set_title("Überlebensrate nach sozialem Titel / Anrede", pad=12)
    axes[0, 0].set_ylabel("Überlebensrate (%)")
    axes[0, 0].set_ylim(0, 100)
    for bar in bars1:
        yval = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, yval + 2, f"{yval:.1f}%", ha="center", va="bottom", fontweight="bold", color="#1E293B")

    # 2. Überlebensrate nach Klasse & Geschlecht
    class_sex = df_plot.groupby(["Pclass", "Sex"])["Survived"].mean().unstack() * 100
    class_sex.plot(kind="bar", ax=axes[0, 1], color=["#EC4899", "#3B82F6"], edgecolor="#334155", linewidth=1.2, width=0.6)
    axes[0, 1].set_title("Einfluss von Klasse und Geschlecht", pad=12)
    axes[0, 1].set_xlabel("Passagierklasse (1 = Luxus, 3 = Dritte Klasse)")
    axes[0, 1].set_ylabel("Überlebensrate (%)")
    axes[0, 1].set_ylim(0, 100)
    axes[0, 1].legend(["Weiblich (female)", "Männlich (male)"], frameon=True, facecolor="white")
    axes[0, 1].tick_params(axis="x", rotation=0)

    # 3. Familiengröße Sweet-Spot
    fam_surv = df_plot.groupby("FamilySize")["Survived"].agg(["mean", "count"])
    fam_surv = fam_surv[fam_surv["count"] >= 5]
    fam_pct = fam_surv["mean"] * 100
    axes[1, 0].plot(fam_pct.index, fam_pct.values, marker="o", markersize=9, linewidth=2.5, color="#8B5CF6", markerfacecolor="#F59E0B")
    axes[1, 0].axvspan(1.8, 4.2, color="#10B981", alpha=0.15, label="Optimal: 2-4 Personen")
    axes[1, 0].set_title("Familiengröße: Der 'Sweet Spot' beim Überleben", pad=12)
    axes[1, 0].set_xlabel("Familiengröße (inkl. Passagier)")
    axes[1, 0].set_ylabel("Überlebensrate (%)")
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].legend(loc="upper right", frameon=True, facecolor="white")

    # 4. Ticketpreis vs. Kabinennachweis
    sns.boxplot(data=df_plot, x="HasCabin", y="Fare", ax=axes[1, 1], palette=["#94A3B8", "#0EA5E9"], showfliers=False)
    axes[1, 1].set_title("Ticketpreis (Fare) nach Kabinennachweis (ohne Extrem-Outlier)", pad=12)
    axes[1, 1].set_xlabel("Kabinennachweis")
    axes[1, 1].set_ylabel("Ticketpreis (£)")

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    out_path = PLOTS_DIR / "titanic_eda_insights.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_model_evaluation(X_train, y_train, X_test, y_test) -> Path:
    """Erstellt ein 4-Panel Performance & Explainability Dashboard."""
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), "#3B82F6"),
        "Random Forest": (RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42), "#10B981"),
        "HistGradientBoosting": (HistGradientBoostingClassifier(max_depth=4, random_state=42), "#F59E0B")
    }

    fitted_pipes = {}
    probs = {}

    for name, (clf, _) in models.items():
        pipe = build_full_pipeline(classifier=clf)
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe
        probs[name] = pipe.predict_proba(X_test)[:, 1]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("Titanic Model Benchmarking & Interpretability", fontsize=18, color="#0F172A", y=0.98)

    # 1. ROC Curves
    for name, (_, color) in models.items():
        fpr, tpr, _ = roc_curve(y_test, probs[name])
        roc_score = auc(fpr, tpr)
        axes[0, 0].plot(fpr, tpr, label=f"{name} (AUC = {roc_score:.3f})", color=color, linewidth=2.2)

    axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Zufall (AUC = 0.500)")
    axes[0, 0].set_title("ROC Curves auf dem Test-Set (Out-of-Sample)", pad=12)
    axes[0, 0].set_xlabel("False Positive Rate (1 - Spezifität)")
    axes[0, 0].set_ylabel("True Positive Rate (Recall)")
    axes[0, 0].legend(loc="lower right", frameon=True, facecolor="white")

    # 2. Confusion Matrix (fuer das Gewinner-Modell: HistGradientBoosting)
    best_pipe = fitted_pipes["HistGradientBoosting"]
    y_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0, 1],
        xticklabels=["Vorhersage: Tot (0)", "Vorhersage: Überlebt (1)"],
        yticklabels=["Tatsächlich: Tot (0)", "Tatsächlich: Überlebt (1)"],
        annot_kws={"size": 14, "weight": "bold"}
    )
    axes[0, 1].set_title("Confusion Matrix (HistGradientBoosting)", pad=12)

    # 3. Permutation Feature Importance
    perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=15, random_state=42)
    sorted_idx = perm.importances_mean.argsort()
    features_sorted = X_test.columns[sorted_idx]
    importances_sorted = perm.importances_mean[sorted_idx]

    colors_perm = ["#6366F1" if imp > 0.05 else "#94A3B8" for imp in importances_sorted]
    axes[1, 0].barh(range(len(features_sorted)), importances_sorted, color=colors_perm, edgecolor="#334155", linewidth=1.1)
    axes[1, 0].set_yticks(range(len(features_sorted)))
    axes[1, 0].set_yticklabels(features_sorted)
    axes[1, 0].set_title("Permutation Feature Importance (Impact on Accuracy)", pad=12)
    axes[1, 0].set_xlabel("Mittlerer Genauigkeitsverlust bei Permutation")

    # 4. Metriken-Vergleich (Accuracy vs Precision vs Recall vs F1)
    metrics_names = ["Accuracy", "ROC-AUC", "Precision", "Recall", "F1-Score"]
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    comp_metrics = []
    for name, pipe in fitted_pipes.items():
        yp = pipe.predict(X_test)
        comp_metrics.append([
            accuracy_score(y_test, yp),
            auc(*roc_curve(y_test, probs[name])[:2]),
            precision_score(y_test, yp),
            recall_score(y_test, yp),
            f1_score(y_test, yp)
        ])
    
    comp_df = pd.DataFrame(comp_metrics, columns=metrics_names, index=models.keys()).T
    comp_df.plot(kind="bar", ax=axes[1, 1], colormap="viridis", edgecolor="#334155", linewidth=1.1, width=0.7)
    axes[1, 1].set_title("Direkter Metriken-Vergleich auf dem Test-Set", pad=12)
    axes[1, 1].set_ylabel("Score (0.0 - 1.0)")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].legend(frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    out_path = PLOTS_DIR / "titanic_model_dashboard.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def main():
    print("Generiere Visualisierungen...")
    df = load_data()
    
    # 1. EDA Dashboard plotten
    p1 = plot_eda_insights(df)
    print(f"EDA Dashboard gespeichert: {p1}")

    # 2. Modell-Dashboard plotten
    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    p2 = plot_model_evaluation(X_train, y_train, X_test, y_test)
    print(f"Modell Dashboard gespeichert: {p2}")
    print("Alle Visualisierungen erfolgreich erstellt!")


if __name__ == "__main__":
    main()
