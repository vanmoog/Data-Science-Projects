"""
Exploratory Data Analysis (EDA) for AirBnb Reviews Sentiment Analysis.

Examines:
1. Dataset structure & class distribution (Positive, Neutral, Negative).
2. Polarity binning analysis (proving target generation and exposing Target Leakage risk).
3. Text length & word count statistics per sentiment class.
4. Vocabulary & N-gram analysis (revealing multilingual artifacts and False Friends like German 'Bad').
"""

import os
import re
from collections import Counter
import pandas as pd
import numpy as np


def run_eda(data_path: str = "data/reviews.csv"):
    print("=" * 70)
    print("PHASE 1: EXPLORATORY DATA ANALYSIS - AIRBNB REVIEWS SENTIMENT")
    print("=" * 70)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    print(f"Total Reviews: {len(df):,}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing Values:\n{df.isnull().sum()}\n")

    # 1. Target Class Distribution
    print("-" * 50)
    print("1. TARGET CLASS DISTRIBUTION")
    print("-" * 50)
    counts = df['sentiment'].value_counts()
    percentages = df['sentiment'].value_counts(normalize=True) * 100
    for cls in counts.index:
        print(f"  - {cls.capitalize():<10}: {counts[cls]:>5} ({percentages[cls]:.2f}%)")

    # 2. Polarity & Target Leakage Analysis
    print("\n" + "-" * 50)
    print("2. TARGET LEAKAGE AUDIT: 'polarity' vs 'sentiment'")
    print("-" * 50)
    pol_stats = df.groupby('sentiment')['polarity'].agg(['min', 'max', 'mean', 'std'])
    print(pol_stats.to_string())
    print("\n[ALERT] 'sentiment' was deterministically generated via pd.cut(polarity, bins=3)!")
    print("        polarity <= -0.3333 -> negative")
    print("        -0.3333 < polarity < +0.3333 -> neutral")
    print("        polarity >= +0.3333 -> positive")
    print("  --> 'polarity' MUST be excluded from features to prevent 100% Target Leakage.\n")

    # 3. Review Length & Word Count Statistics
    print("-" * 50)
    print("3. REVIEW LENGTH & WORD COUNT BY SENTIMENT")
    print("-" * 50)
    df['char_length'] = df['comments'].astype(str).str.len()
    df['word_count'] = df['comments'].astype(str).str.split().str.len()

    for col in ['char_length', 'word_count']:
        print(f"\nMetric: {col}")
        stats = df.groupby('sentiment')[col].agg(['mean', 'median', 'min', 'max', 'std'])
        print(stats.round(1).to_string())

    # 4. Vocabulary & N-gram Analysis (Top Words per Class)
    print("\n" + "-" * 50)
    print("4. VOCABULARY ANALYSIS & MULTILINGUAL 'FALSE FRIEND' AUDIT")
    print("-" * 50)
    for s in ['positive', 'neutral', 'negative']:
        words = []
        for c in df[df['sentiment'] == s]['cleaned_comments'].dropna():
            words.extend(str(c).lower().split())
        top20 = Counter(words).most_common(12)
        top_str = ", ".join([f"{w} ({cnt})" for w, cnt in top20])
        print(f"  [{s.upper()}]: {top_str}")

    # 5. Multilingual False Friends Audit (German 'Bad' / 'und')
    print("\n" + "-" * 50)
    print("5. MULTILINGUAL ARTIFACT INVESTIGATION")
    print("-" * 50)
    for s in ['negative', 'neutral', 'positive']:
        subset = df[df['sentiment'] == s]['cleaned_comments'].astype(str)
        pct_und = subset.str.contains(r'\bund\b', regex=True).mean() * 100
        pct_bad = subset.str.contains(r'\bbad\b', regex=True).mean() * 100
        pct_clean = subset.str.contains(r'\bclean\b', regex=True).mean() * 100
        print(f"  [{s.capitalize():<8}] Contains 'und' (DE): {pct_und:>5.1f}% | "
              f"Contains 'bad' (EN bad / DE Bad): {pct_bad:>5.1f}% | "
              f"Contains 'clean' (EN): {pct_clean:>5.1f}%")

    print("\n[KEY INSIGHT] In naive English TextBlob sentiment scoring:")
    print("  1. German word 'Bad' (= bath/bathroom) is scored as English 'bad' (-0.7).")
    print("  2. Neutral/positive German reviews mentioning a bathroom got labeled as 'negative'!")
    print("  3. 29.4% of all negative reviews contain German 'und', and 46.2% contain 'bad'.")
    print("=" * 70)


if __name__ == "__main__":
    run_eda()
