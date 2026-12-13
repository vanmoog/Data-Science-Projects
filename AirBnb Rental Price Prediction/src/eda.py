"""
Exploratory Data Analysis (EDA) fuer AirBnb Rental Price Prediction (NYC).
Untersucht Preisverteilung, Rechtsschiefe (Skewness), kategoriale Treiber
und methodische Herausforderungen fuer Regressionsmodelle.
"""

from pathlib import Path
import pandas as pd
import numpy as np


def load_data(data_path: Path = None) -> pd.DataFrame:
    """Laedt die AirBnB-Listings."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "dataSP23.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden: {data_path}")
    return pd.read_csv(data_path)


def print_section(title: str) -> None:
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")


def analyze_airbnb_data(df: pd.DataFrame) -> None:
    """Fuehrt eine fundierte EDA fuer das NYC AirBnB Regressionsproblem durch."""
    print_section("1. DATENSATZ-ÜBERSICHT & STRUKTUR")
    print(f"Anzahl Unterkünfte: {df.shape[0]:,} | Merkmale: {df.shape[1]}")
    print("\nSpaltenübersicht & Datentypen:")
    for col, dtype in df.dtypes.items():
        null_count = df[col].isnull().sum()
        null_pct = (null_count / len(df)) * 100
        null_str = f" | {null_count} NaNs ({null_pct:.1f}%)" if null_count > 0 else ""
        print(f" - {col:<32} : {str(dtype):<8}{null_str}")

    print_section("2. ZIELVARIABLE (PRICE) VERTEILUNGSANALYSE")
    p = df["price"]
    print(f" - Minimum:     ${p.min():.2f}")
    print(f" - 25% Quartil: ${p.quantile(0.25):.2f}")
    print(f" - Median (50%):${p.median():.2f}")
    print(f" - Mittelwert:  ${p.mean():.2f}")
    print(f" - 75% Quartil: ${p.quantile(0.75):.2f}")
    print(f" - 99% Perzentil: ${p.quantile(0.99):.2f}")
    print(f" - Maximum:     ${p.max():.2f}")
    print(f" - Schiefe (Skewness): {p.skew():.2f} (Extreme Rechtsschiefe!)")

    zero_prices = (p <= 0).sum()
    print(f"\n--> Ungültige Preise (<= $0): {zero_prices} Unterkünfte.")

    print_section("3. EINFLUSS DER STADTBEZIRKE (NEIGHBOURHOOD_GROUP)")
    borough_stat = df[df["price"] > 0].groupby("neighbourhood_group")["price"].agg(
        Anzahl="count",
        Median_Preis="median",
        Mittelwert="mean",
        Std="std"
    ).round(1).sort_values(by="Median_Preis", ascending=False)
    print(borough_stat.to_string())

    print_section("4. EINFLUSS DES ZIMMERTYPS (ROOM_TYPE)")
    room_stat = df[df["price"] > 0].groupby("room_type")["price"].agg(
        Anzahl="count",
        Median_Preis="median",
        Mittelwert="mean"
    ).round(1).sort_values(by="Median_Preis", ascending=False)
    print(room_stat.to_string())

    print_section("5. KOMBINATIONS-ANALYSE (STADTTEIL x ZIMMERTYP)")
    pivot = df[df["price"] > 0].pivot_table(
        index="neighbourhood_group",
        columns="room_type",
        values="price",
        aggfunc="median"
    ).round(1)
    print(pivot.to_string())

    print_section("6. KORRELATIONEN NUMERISCHER MERKMALE MIT DEM PREIS")
    num_cols = [
        "price", "latitude", "longitude", "minimum_nights",
        "number_of_reviews", "reviews_per_month",
        "calculated_host_listings_count", "availability_365"
    ]
    corrs = df[num_cols].corr()["price"].sort_values(ascending=False)
    corr_df = pd.DataFrame({"Korrelation mit Price": corrs.round(3)})
    print(corr_df.to_string())


if __name__ == "__main__":
    df = load_data()
    analyze_airbnb_data(df)
