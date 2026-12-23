"""
Visualisierungs-Modul fuer das Iris-Flower-Projekt.
Erstellt hochaufloesende Plots fuer Entscheidungsgrenzen (Decision Boundaries)
und die Multiclass Confusion Matrix.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

from .eda import load_data
from .pipeline import build_iris_pipeline

# Styling
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.2,
    "grid.color": "#F1F5F9",
    "grid.linestyle": "--",
    "figure.titlesize": 16,
    "figure.titleweight": "bold"
})

PLOTS_DIR = Path(__file__).resolve().parent.parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def plot_feature_distributions(df: pd.DataFrame) -> Path:
    """Erstellt Verteilungs-Boxplots und Scatter-Plots der Kronblaetter."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Iris Feature Separation: Warum Petals den Unterschied machen", fontsize=16, color="#0F172A", y=0.98)

    palette = {"setosa": "#3B82F6", "versicolor": "#10B981", "virginica": "#F59E0B"}

    # 1. Scatterplot: Petal Length vs Petal Width
    sns.scatterplot(
        data=df, x="petal_length", y="petal_width", hue="species",
        palette=palette, s=80, edgecolor="#1E293B", linewidth=1.1, ax=axes[0]
    )
    axes[0].set_title("Geometrische Trennbarkeit (Petal Length vs. Petal Width)", pad=10, fontweight="bold")
    axes[0].set_xlabel("Kronblatt-Länge (petal_length in cm)", fontweight="bold")
    axes[0].set_ylabel("Kronblatt-Breite (petal_width in cm)", fontweight="bold")
    axes[0].legend(title="Spezies", frameon=True, facecolor="white")

    # 2. Boxplot aller 4 Merkmale pro Spezies
    df_melted = pd.melt(df, id_vars=["species"], var_name="Feature", value_name="Wert (cm)")
    sns.boxplot(data=df_melted, x="Feature", y="Wert (cm)", hue="species", palette=palette, ax=axes[1])
    axes[1].set_title("Vergleich aller 4 Merkmale über die 3 Arten", pad=10, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(title="Spezies", frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_path = PLOTS_DIR / "iris_feature_separation.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_decision_boundaries(df: pd.DataFrame) -> Path:
    """
    Visualisiert die Entscheidungsgrenzen (Decision Boundaries) von
    Logistic Regression, KNN und SVM im 2D-Raum (Petal-Maße).
    """
    X = df[["petal_length", "petal_width"]].values
    y_str = df["species"].values
    species_map = {"setosa": 0, "versicolor": 1, "virginica": 2}
    y = np.array([species_map[s] for s in y_str])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    classifiers = {
        "Logistic Regression (Linear)": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine (RBF)": SVC(kernel="rbf", random_state=42)
    }

    # Meshgrid fuer die Entscheidungsgrenzen
    x_min, x_max = X_scaled[:, 0].min() - 0.6, X_scaled[:, 0].max() + 0.6
    y_min, y_max = X_scaled[:, 1].min() - 0.6, X_scaled[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle("Entscheidungsgrenzen im Vergleich (2D: Petal Length vs. Petal Width)", fontsize=16, color="#0F172A", y=0.98)

    cmap_bg = plt.colormaps.get_cmap("Pastel1")
    point_colors = ["#1E40AF", "#047857", "#B45309"]

    for ax, (name, clf) in zip(axes, classifiers.items()):
        clf.fit(X_scaled, y)
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        ax.contourf(xx, yy, Z, alpha=0.35, cmap=cmap_bg)
        ax.contour(xx, yy, Z, colors="#64748B", linewidths=1.0)

        for class_val, color, sp_name in zip([0, 1, 2], point_colors, ["setosa", "versicolor", "virginica"]):
            idx = np.where(y == class_val)
            ax.scatter(
                X_scaled[idx, 0], X_scaled[idx, 1],
                c=color, label=sp_name, edgecolors="#0F172A", s=50, linewidth=0.8
            )

        ax.set_title(name, pad=10, fontweight="bold")
        ax.set_xlabel("Petal Length (standardisiert)", fontweight="bold")
        ax.set_ylabel("Petal Width (standardisiert)", fontweight="bold")
        ax.legend(loc="upper left", frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_path = PLOTS_DIR / "iris_decision_boundaries.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def main():
    print("Generiere Visualisierungen fuer Iris...")
    df = load_data()
    p1 = plot_feature_distributions(df)
    print(f"Feature-Distribution Plot gespeichert: {p1}")

    p2 = plot_decision_boundaries(df)
    print(f"Decision-Boundaries Plot gespeichert: {p2}")
    print("Visualisierungen fertiggestellt!")


if __name__ == "__main__":
    main()
