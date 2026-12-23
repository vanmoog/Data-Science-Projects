"""
Exploratory Data Analysis (EDA) fuer das Iris-Flower-Projekt.
Untersucht Klassenbalancierung, Merkmalsverteilungen und Trennbarkeit der Arten.
"""

from pathlib import Path
import pandas as pd
import numpy as np


def load_data(data_path: Path = None) -> pd.DataFrame:
    """Laedt das Iris-Dataset."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "iris.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden unter: {data_path}")
    return pd.read_csv(data_path)


def print_section(title: str) -> None:
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")


def analyze_iris(df: pd.DataFrame) -> None:
    """Fuehrt die statistische Analyse fuer den Iris-Datensatz durch."""
    print_section("1. DATEN-ÜBERSICHT")
    print(f"Zeilen: {df.shape[0]} | Spalten: {df.shape[1]}")
    print("\nDatentypen & Null-Werte:")
    for col in df.columns:
        print(f" - {col:<15} : {str(df[col].dtype):<10} | Fehlend: {df[col].isnull().sum()}")

    print_section("2. KLASSENVERTEILUNG (TARGET: SPECIES)")
    counts = df["species"].value_counts()
    pcts = df["species"].value_counts(normalize=True) * 100
    for sp, c in counts.items():
        print(f" - {sp:<12}: {c:>3} Exemplare ({pcts[sp]:.1f}%)")

    print_section("3. STATISTISCHE KENNZAHLEN PRO ART (MEAN ± STD)")
    grouped = df.groupby("species").agg(["mean", "std"])
    for col in ["sepal_length", "sepal_width", "petal_length", "petal_width"]:
        print(f"\nMerkmal: {col.upper()} (in cm)")
        for sp in df["species"].unique():
            mean_val = grouped[col]["mean"][sp]
            std_val = grouped[col]["std"][sp]
            print(f" - {sp:<12}: {mean_val:.2f} cm (±{std_val:.2f})")

    print_section("4. TRENNKRAFT DER MERKMALE (ANOVA F-VALUE)")
    from sklearn.feature_selection import f_classif
    X = df.drop(columns=["species"])
    y = df["species"]
    f_vals, p_vals = f_classif(X, y)
    
    f_df = pd.DataFrame({
        "Feature": X.columns,
        "F-Score (Trennkraft)": f_vals,
        "p-Wert": p_vals
    }).sort_values("F-Score (Trennkraft)", ascending=False)
    print(f_df.to_string(index=False))

    print("\n--> Erkenntnis: Petal-Maße (Kronblätter) trennen die Arten um ein Vielfaches stärker als Sepal-Maße!")


if __name__ == "__main__":
    df = load_data()
    analyze_iris(df)
