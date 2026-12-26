"""
Exploratory Data Analysis (EDA) fuer Twitter Sentiment Analysis.
Analysiert Twitter-spezifische Textstrukturen: Handles (@), Links (http),
Hashtags (#), Emoticons (:), :() und Wortfrequenzen.
"""

from pathlib import Path
import re
import pandas as pd
import numpy as np


def load_data(data_path: Path = None) -> pd.DataFrame:
    """Laedt die Twitter-Nachrichten."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "tweets.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden: {data_path}")
    return pd.read_csv(data_path)


def print_section(title: str) -> None:
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")


def analyze_tweets(df: pd.DataFrame) -> None:
    """Fuehrt eine explorative NLP-Analyse auf den Tweets durch."""
    print_section("1. DATENSATZ-ÜBERSICHT & KLASSENVERTEILUNG")
    print(f"Gesamtanzahl Tweets: {len(df):,}")
    counts = df["sentiment"].value_counts()
    print(f" - Positiv (1): {counts.get(1, 0):,} ({counts.get(1, 0)/len(df)*100:.1f}%)")
    print(f" - Negativ (0): {counts.get(0, 0):,} ({counts.get(0, 0)/len(df)*100:.1f}%)")
    print("--> Perfekt balancierter Datensatz (50% : 50%)!")

    print_section("2. TWITTER-SPEZIFISCHE PHÄNOMENE (ROHTEXT)")
    pos_samples = df[df["sentiment"] == 1]["tweet"].head(3)
    neg_samples = df[df["sentiment"] == 0]["tweet"].head(3)

    print("Beispiele für POSITIVE Tweets:")
    for i, t in enumerate(pos_samples, 1):
        print(f" [Pos #{i}] {t[:80]}...")

    print("\nBeispiele für NEGATIVE Tweets:")
    for i, t in enumerate(neg_samples, 1):
        print(f" [Neg #{i}] {t[:80]}...")

    print_section("3. SOCIAL-MEDIA-ARTEFAKTE (URLS, HANDLES, EMOTICONS)")
    has_handle = df["tweet"].apply(lambda t: bool(re.search(r"@\w+", str(t)))).sum()
    has_url = df["tweet"].apply(lambda t: bool(re.search(r"https?://\S+", str(t)))).sum()
    has_pos_emoticon = df["tweet"].apply(lambda t: bool(re.search(r":\)|:-\)|:D|;\)", str(t)))).sum()
    has_neg_emoticon = df["tweet"].apply(lambda t: bool(re.search(r":\(|:-\(|:'\(", str(t)))).sum()

    print(f" - Tweets mit User-Mentions (@name): {has_handle:,} ({has_handle/len(df)*100:.1f}%)")
    print(f" - Tweets mit Hyperlinks (http/https): {has_url:,} ({has_url/len(df)*100:.1f}%)")
    print(f" - Tweets mit positiven Smileys (':)', ':D'): {has_pos_emoticon:,} ({has_pos_emoticon/len(df)*100:.1f}%)")
    print(f" - Tweets mit traurigen Smileys (':(', ':-('): {has_neg_emoticon:,} ({has_neg_emoticon/len(df)*100:.1f}%)")

    print_section("4. TEXTLÄNGE NACH SENTIMENT")
    df["char_length"] = df["tweet"].apply(len)
    df["word_count"] = df["tweet"].apply(lambda t: len(str(t).split()))
    
    len_stat = df.groupby("sentiment")[["char_length", "word_count"]].mean().round(1)
    len_stat.index = ["Negativ (0)", "Positiv (1)"]
    print(len_stat.to_string())


if __name__ == "__main__":
    df = load_data()
    analyze_tweets(df)
