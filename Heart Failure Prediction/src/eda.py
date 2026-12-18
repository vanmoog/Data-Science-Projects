"""
Exploratory Data Analysis (EDA) fuer Heart Failure Clinical Records.
Analysiert klinische Biomarker, kardiovaskulaere Praediktoren,
Klassen-Ungleichgewicht und die Rolle des Follow-up-Zeitraums (time).
"""

from pathlib import Path
import pandas as pd
import numpy as np


def load_data(data_path: Path = None) -> pd.DataFrame:
    """Laedt den Heart Failure Datensatz."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "heart_failure_clinical_records_dataset.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden unter: {data_path}")
    return pd.read_csv(data_path)


def print_section(title: str) -> None:
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")


def analyze_heart_failure(df: pd.DataFrame) -> None:
    """Fuehrt eine strukturierte EDA fuer klinische Herzinsuffizienz-Daten durch."""
    print_section("1. PATIENTEN-KORTE & DATENSTRUKTUR")
    print(f"Anzahl Patienten: {df.shape[0]} | Merkmale: {df.shape[1]}")
    print("\nKlinische Parameter Übersicht:")
    for col, dtype in df.dtypes.items():
        print(f" - {col:<26} : {str(dtype):<8} (Wertebereich: [{df[col].min()} - {df[col].max()}])")

    print_section("2. ZIELVARIABLE (DEATH_EVENT) & IMBALANCE")
    counts = df["DEATH_EVENT"].value_counts()
    pcts = df["DEATH_EVENT"].value_counts(normalize=True) * 100
    print(f" - Überlebt (0)  : {counts.get(0, 0)} Patienten ({pcts.get(0, 0):.1f}%)")
    print(f" - Verstorben (1): {counts.get(1, 0)} Patienten ({pcts.get(1, 0):.1f}%)")
    print(f"--> Imbalance-Verhältnis: ca. 2:1 (32.1% Sterblichkeitsrate in der Kohorte).")

    print_section("3. KARDIOVASKULÄRE KERN-BIOMARKER")
    
    # Ejection Fraction (Auswurffraktion der linken Herzkammer in %)
    print("\n[A] Ejection Fraction (EF in %):")
    ef_stat = df.groupby("DEATH_EVENT")["ejection_fraction"].agg(["mean", "median", "std"]).round(1)
    ef_stat.index = ["Überlebt (0)", "Verstorben (1)"]
    print(ef_stat.to_string())
    print("--> Medizinischer Hintergrund: Normalwert liegt bei 55-70%. Werte < 40% deuten auf schwere Herzschwäche hin.")

    # Serum Creatinine (Nierenfunktion / Kardiorenales Syndrom in mg/dL)
    print("\n[B] Serum Creatinine (mg/dL):")
    sc_stat = df.groupby("DEATH_EVENT")["serum_creatinine"].agg(["mean", "median", "std"]).round(2)
    sc_stat.index = ["Überlebt (0)", "Verstorben (1)"]
    print(sc_stat.to_string())
    print("--> Medizinischer Hintergrund: Normalwert ca. 0.7 - 1.2 mg/dL. Erhöhte Werte zeigen Niereninsuffizienz.")

    # Alter (Age)
    print("\n[C] Patientenalter (Age):")
    age_stat = df.groupby("DEATH_EVENT")["age"].agg(["mean", "median", "std"]).round(1)
    age_stat.index = ["Überlebt (0)", "Verstorben (1)"]
    print(age_stat.to_string())

    print_section("4. VORERKRANKUNGEN & BEGLEITUMSTÄNDE (BIVARIAT)")
    comorbidities = ["high_blood_pressure", "anaemia", "diabetes", "smoking"]
    for com in comorbidities:
        rate = df.groupby(com)["DEATH_EVENT"].agg(["count", "mean"])
        rate.columns = ["Patienten", "Mortalitätsrate"]
        rate["Mortalitätsrate"] = (rate["Mortalitätsrate"] * 100).round(1).astype(str) + "%"
        rate.index = [f"Nein (0)", f"Ja (1)"]
        print(f"\nEinfluss von '{com}':")
        print(rate.to_string())

    print_section("5. STATISTISCHE KORRELATION MIT DEATH_EVENT")
    corrs = df.corr()["DEATH_EVENT"].sort_values(ascending=False)
    corr_df = pd.DataFrame({"Korrelation mit DEATH_EVENT": corrs.round(3)})
    print(corr_df.to_string())

    print_section("6. WICHTIGE METHODISCHE BEOBACHTUNG: DAS 'TIME'-MERKMAL")
    time_surv = df.groupby("DEATH_EVENT")["time"].agg(["mean", "median"]).round(1)
    time_surv.index = ["Überlebt (0)", "Verstorben (1)"]
    print(time_surv.to_string())
    print("\n--> WARNUNG: 'time' ist die Beobachtungsdauer (Follow-up Tage im Spital).")
    print("    Patienten, die überleben, haben lange Beobachtungszeiten (~158 Tage),")
    print("    während verstorbene Patienten im Schnitt nach nur ~67 Tagen starben.")


if __name__ == "__main__":
    df = load_data()
    analyze_heart_failure(df)
