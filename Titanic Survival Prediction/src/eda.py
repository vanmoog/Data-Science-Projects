"""
Exploratory Data Analysis (EDA) Module
Untersucht Rohdaten, Verteilungen, Missing Values und Hypothesen.
"""

from pathlib import Path
import pandas as pd
import numpy as np


def load_data(data_path: Path = None) -> pd.DataFrame:
    """Laedt die Rohdaten der Titanic."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "titanic.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden unter: {data_path}")
    return pd.read_csv(data_path)


def print_section(title: str) -> None:
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")


def analyze_dataset(df: pd.DataFrame) -> None:
    """Fuehrt eine vollstaendige explorative Datenanalyse durch."""
    print_section("1. DATEN-ÜBERSICHT & TYPEN")
    print(f"Zeilen: {df.shape[0]} | Spalten: {df.shape[1]}")
    print("\nSpaltenübersicht:")
    for col, dtype in df.dtypes.items():
        print(f" - {col:<12} : {str(dtype):<10} ({df[col].nunique()} eindeutige Werte)")

    print_section("2. MISSING VALUES (FEHLWERT-ANALYSE)")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({"Fehlend (Absolut)": missing, "Fehlend (%)": missing_pct})
    missing_df = missing_df[missing_df["Fehlend (Absolut)"] > 0].sort_values("Fehlend (Absolut)", ascending=False)
    
    for idx, row in missing_df.iterrows():
        print(f" - {idx:<12}: {int(row['Fehlend (Absolut)']):>3} Werte fehlen ({row['Fehlend (%)']:>5.1f}%)")

    print_section("3. ZIELVARIABLE (SURVIVED)")
    survived_counts = df["Survived"].value_counts()
    survived_pct = df["Survived"].value_counts(normalize=True) * 100
    print(f" - Umgekommen (0): {survived_counts.get(0, 0)} ({survived_pct.get(0, 0):.1f}%)")
    print(f" - Überlebt   (1): {survived_counts.get(1, 0)} ({survived_pct.get(1, 0):.1f}%)")

    print_section("4. BIVARIATE ANALYSE: WER HAT ÜBERLEBT?")
    
    # 4.1 Geschlecht
    print("\n[A] Nach Geschlecht (Sex):")
    sex_survival = df.groupby("Sex")["Survived"].agg(["count", "mean"])
    sex_survival.columns = ["Anzahl", "Überlebensrate"]
    sex_survival["Überlebensrate"] = (sex_survival["Überlebensrate"] * 100).round(1).astype(str) + "%"
    print(sex_survival.to_string())

    # 4.2 Passagierklasse
    print("\n[B] Nach Ticketklasse (Pclass):")
    class_survival = df.groupby("Pclass")["Survived"].agg(["count", "mean"])
    class_survival.columns = ["Anzahl", "Überlebensrate"]
    class_survival["Überlebensrate"] = (class_survival["Überlebensrate"] * 100).round(1).astype(str) + "%"
    print(class_survival.to_string())

    # 4.3 Kabine vorhanden (HasCabin)
    df_temp = df.copy()
    df_temp["HasCabin"] = df_temp["Cabin"].notna()
    print("\n[C] Nach Kabinen-Nachweis (HasCabin):")
    cabin_survival = df_temp.groupby("HasCabin")["Survived"].agg(["count", "mean"])
    cabin_survival.columns = ["Anzahl", "Überlebensrate"]
    cabin_survival["Überlebensrate"] = (cabin_survival["Überlebensrate"] * 100).round(1).astype(str) + "%"
    print(cabin_survival.to_string())

    # 4.4 Titel-Extraktion
    df_temp["Title"] = df_temp["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    # Seltene Titel gruppieren
    rare_titles = ["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"]
    df_temp["Title_Clean"] = df_temp["Title"].replace(rare_titles, "Rare")
    df_temp["Title_Clean"] = df_temp["Title_Clean"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})

    print("\n[D] Nach extrahiertem Titel (Title_Clean):")
    title_survival = df_temp.groupby("Title_Clean")["Survived"].agg(["count", "mean"])
    title_survival.columns = ["Anzahl", "Überlebensrate"]
    title_survival["Überlebensrate"] = (title_survival["Überlebensrate"] * 100).round(1).astype(str) + "%"
    print(title_survival.to_string())

    # 4.5 Familiengroesse
    df_temp["FamilySize"] = df_temp["SibSp"] + df_temp["Parch"] + 1
    print("\n[E] Nach Familiengröße (FamilySize):")
    family_survival = df_temp.groupby("FamilySize")["Survived"].agg(["count", "mean"])
    family_survival.columns = ["Anzahl", "Überlebensrate"]
    family_survival["Überlebensrate"] = (family_survival["Überlebensrate"] * 100).round(1).astype(str) + "%"
    print(family_survival.to_string())

    print_section("5. NUMERISCHE FEATURES: VERTEILUNGEN & OUTLIER")
    print("\nStatistische Kennzahlen von Fare und Age:")
    stats_df = df[["Fare", "Age"]].describe().T[["mean", "std", "min", "50%", "max"]]
    stats_df.rename(columns={"50%": "median"}, inplace=True)
    stats_df["skewness"] = [df["Fare"].skew(), df["Age"].skew()]
    print(stats_df.round(2).to_string())

    print("\nMedian-Alter pro bereinigtem Titel:")
    title_age = df_temp.groupby("Title_Clean")["Age"].agg(["count", "median"]).round(1)
    print(title_age.to_string())


if __name__ == "__main__":
    df_raw = load_data()
    analyze_dataset(df_raw)
