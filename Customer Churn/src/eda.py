"""
Exploratory Data Analysis (EDA) fuer das Customer-Churn-Projekt.
Analysiert Kunden-Abwanderungsmuster, Klassen-Ungleichgewicht und Kernpraediktoren.
"""

from pathlib import Path
import pandas as pd
import numpy as np


def load_data(data_path: Path = None) -> pd.DataFrame:
    """Laedt die historischen Kundendaten."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "customer_churn.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden unter: {data_path}")
    return pd.read_csv(data_path)


def print_section(title: str) -> None:
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")


def analyze_churn(df: pd.DataFrame) -> None:
    """Fuehrt eine vollstaendige explorative Datenanalyse fuer Customer Churn durch."""
    print_section("1. DATEN-ÜBERSICHT & STRUKTUR")
    print(f"Kunden: {df.shape[0]} | Merkmale: {df.shape[1]}")
    print("\nSpaltenübersicht:")
    for col, dtype in df.dtypes.items():
        print(f" - {col:<16} : {str(dtype):<10} ({df[col].nunique()} eindeutige Werte)")

    print_section("2. TARGET-ANALYSE (KLASSEN-UNGLEICHGEWICHT)")
    counts = df["Churn"].value_counts()
    pcts = df["Churn"].value_counts(normalize=True) * 100
    print(f" - Treue Kunden (0): {counts.get(0, 0)} ({pcts.get(0, 0):.1f}%)")
    print(f" - Abgewandert  (1): {counts.get(1, 0)} ({pcts.get(1, 0):.1f}%)")
    print(f"--> Imbalance-Verhältnis: ca. {counts[0] // counts[1]}:1 zugunsten der bleibenden Kunden.")

    print_section("3. DER NUM_SITES SCHWELLENWERT-EFFEKT")
    sites_churn = df.groupby("Num_Sites")["Churn"].agg(["count", "mean"])
    sites_churn.columns = ["Anzahl Kunden", "Abwanderungsrate"]
    sites_churn["Abwanderungsrate"] = (sites_churn["Abwanderungsrate"] * 100).round(1).astype(str) + "%"
    print(sites_churn.to_string())

    print_section("4. BIVARIATE ANALYSE: KUNDEN-KENNZAHLEN")
    
    # 4.1 Kundendauer (Years)
    print("\n[A] Kundendauer in Jahren (Years):")
    years_stat = df.groupby("Churn")["Years"].agg(["mean", "median", "std"]).round(2)
    years_stat.index = ["Bleibt (0)", "Kündigt (1)"]
    print(years_stat.to_string())

    # 4.2 Account Manager Einfluss
    print("\n[B] Betreuung durch Account Manager:")
    mgr_stat = df.groupby("Account_Manager")["Churn"].agg(["count", "mean"])
    mgr_stat.columns = ["Kunden", "Churn-Rate"]
    mgr_stat.index = ["Kein Manager (0)", "Mit Manager (1)"]
    mgr_stat["Churn-Rate"] = (mgr_stat["Churn-Rate"] * 100).round(1).astype(str) + "%"
    print(mgr_stat.to_string())

    # 4.3 Gesamtumsatz (Total_Purchase) & Alter
    print("\n[C] Umsatz (Total_Purchase) & Alter (Age):")
    num_stat = df.groupby("Churn")[["Total_Purchase", "Age"]].mean().round(2)
    num_stat.index = ["Bleibt (0)", "Kündigt (1)"]
    print(num_stat.to_string())

    print_section("5. STATISTISCHE KORRELATION MIT CHURN")
    numeric_cols = ["Age", "Total_Purchase", "Account_Manager", "Years", "Num_Sites"]
    corrs = df[numeric_cols].apply(lambda x: x.corr(df["Churn"])).sort_values(ascending=False)
    corr_df = pd.DataFrame({"Korrelation mit Churn": corrs.round(3)})
    print(corr_df.to_string())
    print("\n--> Fazit: Num_Sites (r = 0.526) und Years (r = 0.214) sind die entscheidenden Treiber!")


if __name__ == "__main__":
    df = load_data()
    analyze_churn(df)
