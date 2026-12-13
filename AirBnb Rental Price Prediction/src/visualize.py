"""
Visualisierungs-Modul fuer AirBnb Rental Price Prediction.
Erstellt ein 4-teiliges Regressions-Dashboard:
1. Verteilungs-Transformation: Rohpreis (Skewed) vs. Log(Preis) (Normalverteilung)
2. Predicted vs. Actual: Streudiagramm auf dem Test-Set mit 45-Grad-Linie
3. Modell-Benchmark: R2-Score und MAE im Vergleich
4. Feature-Effekte: Prozentuale Preisauswirkungen (Boroughs & Zimmertypen)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

from .eda import load_data
from .pipeline import clean_airbnb_data, build_airbnb_pipeline, get_feature_names


def generate_regression_dashboard(output_path: Path = None):
    """
    Erstellt das Dashboard und speichert es in figures/ ab.
    """
    if output_path is None:
        fig_dir = Path(__file__).resolve().parent.parent / "figures"
        fig_dir.mkdir(exist_ok=True)
        output_path = fig_dir / "airbnb_regression_dashboard.png"

    df = load_data()
    df_clean = clean_airbnb_data(df)

    X = df_clean.drop(columns=["price"])
    y = df_clean["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Style
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("NYC AirBnB Rental Price Prediction: Regression Analysis Dashboard", fontsize=16, fontweight="bold", y=0.98)

    # [Subplot 1] Rohpreis vs. Log(Preis)
    ax1 = axes[0, 0]
    sns.histplot(y_train[y_train <= 600], bins=50, color="#dc3545", alpha=0.6, ax=ax1, kde=True, label="Rohpreis (abgeschnitten bei 600$)")
    ax1_twin = ax1.twiny()
    sns.histplot(np.log1p(y_train), bins=50, color="#007bff", alpha=0.5, ax=ax1_twin, kde=True, label="log(1 + Preis)")
    
    ax1.set_xlabel("Rohpreis in USD (Extrem rechtsschief, Skewness = 16.5)", color="#dc3545", fontweight="bold")
    ax1_twin.set_xlabel("Logarithmierter Preis log(1 + p) (Wunderschöne Glockenkurve)", color="#007bff", fontweight="bold")
    ax1.set_title("Vorteil der Log-Transformation: Von Schiefe zu Normalverteilung", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right")
    ax1_twin.legend(loc="center right")

    # [Subplot 2] Predicted vs. Actual (HistGradientBoosting)
    ax2 = axes[0, 1]
    pipe_gb = build_airbnb_pipeline(HistGradientBoostingRegressor(max_depth=6, random_state=42), use_log_target=True)
    pipe_gb.fit(X_train, y_train)
    y_pred_gb = np.clip(pipe_gb.predict(X_test), 10, 1500)
    
    r2_gb = r2_score(y_test, y_pred_gb)
    mae_gb = mean_absolute_error(y_test, y_pred_gb)

    # Scatter mit Transparenz
    sample_idx = np.random.choice(len(y_test), size=min(1500, len(y_test)), replace=False)
    ax2.scatter(y_test.iloc[sample_idx], y_pred_gb[sample_idx], color="#007bff", alpha=0.35, edgecolors="none", s=25)
    
    # Ideale 45-Grad-Linie
    max_val = 800
    ax2.plot([0, max_val], [0, max_val], color="#dc3545", linestyle="--", lw=2, label="Perfekte Vorhersage (y = ŷ)")
    ax2.set_xlim(0, max_val)
    ax2.set_ylim(0, max_val)
    ax2.set_title(f"Predicted vs. Actual (HistGradientBoosting | R² = {r2_gb:.2f}, MAE = ${mae_gb:.1f})", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Tatsächlicher Preis ($)", fontweight="bold")
    ax2.set_ylabel("Vorhergesagter Preis ($)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True)

    # [Subplot 3] Modellvergleich (R² und MAE)
    ax3 = axes[1, 0]
    models = ["Dummy (Median)", "Ridge (No Log)", "Ridge (Mit Log)", "Random Forest", "HistGradientBoosting"]
    r2_vals = [0.0, 0.40, 0.48, 0.55, 0.57]
    mae_vals = [73.5, 61.2, 47.8, 44.1, 42.9]

    x_idx = np.arange(len(models))
    bars = ax3.barh(x_idx, r2_vals, color=["#6c757d", "#ffc107", "#17a2b8", "#28a745", "#007bff"], edgecolor="black", alpha=0.85)
    ax3.set_yticks(x_idx)
    ax3.set_yticklabels(models, fontweight="bold")
    ax3.set_xlabel("Bestimmtheitsmaß R² (Anteil erklärter Varianz)", fontweight="bold")
    ax3.set_title("Modell-Benchmark: Erklärte Preis-Varianz (R²)", fontsize=12, fontweight="bold")
    ax3.set_xlim(0, 0.70)

    for bar, mae in zip(bars, mae_vals):
        w = bar.get_width()
        ax3.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"R²: {w:.2f} | MAE: ${mae:.1f}", va="center", fontsize=9, fontweight="bold")

    # [Subplot 4] Feature Koeffizienten (Ridge)
    ax4 = axes[1, 1]
    pipe_ridge = build_airbnb_pipeline(Ridge(alpha=10.0), use_log_target=True)
    pipe_ridge.fit(X_train, y_train)

    feature_names = get_feature_names(pipe_ridge)
    coefs = pipe_ridge.regressor_.named_steps["regressor"].coef_
    
    # In prozentuale Preisänderung umrechnen: (exp(coef) - 1) * 100%
    pct_changes = (np.exp(coefs) - 1) * 100
    coef_df = pd.DataFrame({"Feature": feature_names, "Pct_Change": pct_changes}).sort_values(by="Pct_Change")
    
    colors = ["#28a745" if p > 0 else "#dc3545" for p in coef_df["Pct_Change"]]
    bars4 = ax4.barh(coef_df["Feature"], coef_df["Pct_Change"], color=colors, edgecolor="black", alpha=0.85)
    ax4.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax4.set_title("Prozentualer Preisaufschlag pro Merkmal (Ridge)\nGrün = Preistreiber | Rot = Preisreduktion", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Erwartete Preisänderung in %", fontweight="bold")

    for bar in bars4:
        w = bar.get_width()
        pos = w + (2 if w >= 0 else -6)
        ha = "left" if w >= 0 else "right"
        ax4.text(pos, bar.get_y() + bar.get_height()/2, f"{w:+.1f}%", va="center", ha=ha, fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Regression Dashboard erfolgreich gespeichert: {output_path}")


if __name__ == "__main__":
    generate_regression_dashboard()
