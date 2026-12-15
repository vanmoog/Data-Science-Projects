"""
Exploratory Data Analysis (EDA) fuer Cyber-Bullying Prediction (Formspring Q&A).
Analysiert extremes Klassenungleichgewicht (93.5% zu 6.5%),
HTML-Artefakte im Text, Laengenverteilung und toxische Vokabulare.
"""

from pathlib import Path
import html
import re
import pandas as pd
import numpy as np


def load_data(data_path: Path = None) -> pd.DataFrame:
    """Laedt die Formspring-Daten."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "Formspring.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden: {data_path}")
    return pd.read_csv(data_path)


def print_section(title: str) -> None:
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")


def analyze_cyberbullying(df: pd.DataFrame) -> None:
    """Fuehrt eine fundierte EDA auf den Cyber-Bullying Daten durch."""
    print_section("1. DATENSATZ-ÜBERSICHT & EXTREME IMBALANCE")
    print(f"Gesamtanzahl Beiträge: {len(df):,}")
    
    counts = df["answer"].value_counts()
    pcts = df["answer"].value_counts(normalize=True) * 100
    print(f" - Kein Mobbing (No) : {counts.get('No', 0):,} ({pcts.get('No', 0):.1f}%)")
    print(f" - Cyber-Bullying (Yes): {counts.get('Yes', 0):,} ({pcts.get('Yes', 0):.1f}%)")
    print(f"--> Extremes Imbalance-Verhältnis: {counts['No'] // counts['Yes']} : 1 !")
    print(f"    ACHTUNG (Accuracy Paradoxon): Ein stumpfes Dummy-Modell, das IMMER 'No'")
    print(f"    vorhersagt, erzielt bereits {pcts['No']:.1f}% Accuracy, erkennt aber NULL Mobbing!")

    print_section("2. TEXT-QUALITÄT & HTML-ARTEFAKTE")
    sample_texts = df["text"].head(5)
    print("Beispielhafte Rohtexte aus Formspring:")
    for i, t in enumerate(sample_texts, 1):
        print(f" [{i}] {t[:80]}...")

    html_tags_count = df["text"].apply(lambda t: bool(re.search(r"<[^>]+>|&#?\w+;", str(t)))).sum()
    print(f"\n--> {html_tags_count:,} von {len(df):,} Texten ({html_tags_count/len(df)*100:.1f}%) enthalten")
    print("    HTML-Codes wie '<br>', '&#039;' oder '&quot;'. Eine HTML-Bereinigung ist zwingend!")

    print_section("3. TEXTLÄNGE: HARMLOS VS. CYBER-BULLYING")
    clean_lens = df["text"].apply(lambda t: len(html.unescape(re.sub(r"<[^>]+>", " ", str(t)))))
    df["clean_length"] = clean_lens
    
    len_stats = df.groupby("answer")["clean_length"].agg(["mean", "median", "std"]).round(1)
    len_stats.index = ["Harmlos (No)", "Cyber-Bullying (Yes)"]
    print(len_stats.to_string())

    print_section("4. BEISPIELE FÜR ECHTE CYBER-BULLYING BEITRÄGE")
    bullying_samples = df[df["answer"] == "Yes"]["text"].head(3)
    for i, s in enumerate(bullying_samples, 1):
        cleaned = html.unescape(re.sub(r"<[^>]+>", " ", s)).strip()
        print(f" [Bullying #{i}] \"{cleaned[:100]}...\"")


if __name__ == "__main__":
    df = load_data()
    analyze_cyberbullying(df)
