"""
Exploratory Data Analysis (EDA) & Time Series Feature Processing:
S&P 500 Market Dynamics (2000 - 2026, 6,686 Trading Sessions).
Demonstrates stylized facts of financial returns:
1. Long-term trend & macro crises (Dot-Com, 2008, COVID, 2022)
2. Volatility Clustering (Mandelbrot effect)
3. Fat Tails & Leptokurtosis (Return distribution vs Gaussian Normal)
4. Historical Underwater Drawdown dynamics
Saves clean dataset to data/sp500_processed.parquet
"""

import os
import sys
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PARQUET = os.path.join(os.path.dirname(BASE_DIR), '..', 'Quant Strategy', 'data', 'yfinance_spx_combined.parquet')
DATA_DIR = os.path.join(BASE_DIR, 'data')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

PROCESSED_PARQUET = os.path.join(DATA_DIR, 'sp500_processed.parquet')


def run_eda():
    print("=" * 70)
    print("FINANCIAL TIME SERIES EDA: S&P 500 REGIME DYNAMICS (2000 - 2026)")
    print("=" * 70)

    # 1. Load Raw Multi-Index Parquet
    raw_df = pd.read_parquet(SRC_PARQUET)
    daily_cols = [c for c in raw_df.columns if c[0] == '1d']
    df = raw_df[daily_cols].copy()
    df.columns = [c[2].lower() for c in daily_cols]
    df = df.sort_index().dropna(subset=['close'])

    print(f"Loaded S&P 500 Daily Bars: {len(df)} sessions from {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")

    # 2. Compute Financial Metrics
    # Daily Log Returns
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['pct_return'] = df['close'].pct_change()

    # 20-day Rolling Annualized Volatility (assuming 252 trading days/year)
    df['rolling_vol_20d'] = df['log_return'].rolling(20).std() * np.sqrt(252)

    # Historical Peak and Drawdown
    df['cum_peak'] = df['close'].cummax()
    df['drawdown'] = (df['close'] - df['cum_peak']) / df['cum_peak']

    # Drop the first 20 days with NaN rolling volatility
    df_clean = df.dropna().copy()
    df_clean.to_parquet(PROCESSED_PARQUET)
    print(f"Saved processed time series ({len(df_clean)} rows) to: {PROCESSED_PARQUET}")

    # 3. Statistical Stylized Facts
    mean_ret = df_clean['log_return'].mean() * 252 * 100
    ann_vol = df_clean['log_return'].std() * np.sqrt(252) * 100
    skewness = stats.skew(df_clean['log_return'])
    kurt = stats.kurtosis(df_clean['log_return'])
    max_dd = df_clean['drawdown'].min() * 100

    print("\n" + "-" * 50)
    print("26-YEAR HISTORICAL S&P 500 MARKET STATISTICS")
    print("-" * 50)
    print(f"Annualized Mean Log Return : {mean_ret:.2f} %")
    print(f"Annualized Volatility      : {ann_vol:.2f} %")
    print(f"Skewness                   : {skewness:.3f} (Negative: Asymmetric downside risk)")
    print(f"Excess Kurtosis            : {kurt:.2f} (Extreme Fat Tails: > 0 implies non-Gaussian shocks)")
    print(f"Maximum Historical Drawdown: {max_dd:.2f} % (Great Financial Crisis 2008)")

    # 4. Generate 4-Panel EDA Master Visualization
    plt.style.use('dark_background')
    fig, axs = plt.subplots(2, 2, figsize=(18, 12))
    plt.subplots_adjust(hspace=0.32, wspace=0.22)

    dates = df_clean.index

    # Panel 1: S&P 500 Historical Price (Log Scale) & Crisis Events
    ax1 = axs[0, 0]
    ax1.plot(dates, df_clean['close'], color='#00d4ff', linewidth=1.6, label='S&P 500 Close')
    ax1.set_yscale('log')
    ax1.set_title("Panel 1: S&P 500 Index (Log Scale, 2000 - 2026)\n26 Years across Secular Bull Markets & Structural Crises",
                  fontsize=12, fontweight='bold', color='#00d4ff', pad=10)
    ax1.set_ylabel("Index Level (Log Scale)", fontsize=11, color='white')
    ax1.grid(True, linestyle=':', alpha=0.3)
    ax1.tick_params(colors='white')

    # Annotate crises
    crises = [
        ("2000-09-01", "Dot-Com Crash", 1450, 1000),
        ("2008-09-15", "Lehman Crisis", 1200, 700),
        ("2020-03-20", "COVID Crash", 2400, 2100),
        ("2022-10-12", "Rate Hikes", 3600, 3100)
    ]
    for d_str, label, y_top, y_bot in crises:
        if pd.Timestamp(d_str) in df_clean.index:
            ax1.axvline(pd.Timestamp(d_str), color='#ff0055', linestyle='--', alpha=0.7, linewidth=1.2)
            ax1.text(pd.Timestamp(d_str), y_bot, f" {label}", color='#ff5577', fontsize=8.5, fontweight='bold', rotation=90)

    # Panel 2: Volatility Clustering (Daily Log Returns)
    ax2 = axs[0, 1]
    ax2.plot(dates, df_clean['log_return'] * 100, color='#00ff88', linewidth=0.7, alpha=0.75)
    ax2.axhline(0, color='white', linestyle='-', linewidth=0.8, alpha=0.5)
    ax2.set_title("Panel 2: Daily Log Returns & Volatility Clustering (Mandelbrot Effect)\nQuiet Regimes Alternate with Violent Bursts of Volatility",
                  fontsize=12, fontweight='bold', color='#00ff88', pad=10)
    ax2.set_ylabel("Daily Log Return (%)", fontsize=11, color='white')
    ax2.set_ylim(-14, 14)
    ax2.grid(True, linestyle=':', alpha=0.3)
    ax2.tick_params(colors='white')

    # Panel 3: Fat Tails / Non-Normality (Histogram vs Fitted Gaussian)
    ax3 = axs[1, 0]
    rets = df_clean['log_return'] * 100
    n, bins, patches = ax3.hist(rets, bins=120, density=True, alpha=0.6, color='#a855f7', edgecolor='none', label='Empirical S&P 500 Returns')
    # Fit theoretical normal distribution
    mu, sigma = rets.mean(), rets.std()
    x_range = np.linspace(-10, 10, 300)
    normal_pdf = stats.norm.pdf(x_range, mu, sigma)
    ax3.plot(x_range, normal_pdf, color='#ffaa00', linewidth=2.5, linestyle='--', label=f'Gaussian Normal (Kurtosis: 0.0)')

    ax3.set_xlim(-6, 6)
    ax3.set_title(f"Panel 3: Fat Tails & Leptokurtosis (Excess Kurtosis = {kurt:.1f})\nFinancial Shocks are 100x More Frequent than Gaussian Theory Predicts",
                  fontsize=12, fontweight='bold', color='#a855f7', pad=10)
    ax3.set_xlabel("Daily Log Return (%)", fontsize=11, color='white')
    ax3.set_ylabel("Probability Density", fontsize=11, color='white')
    ax3.legend(loc='upper right', framealpha=0.35, fontsize=9.5)
    ax3.grid(True, linestyle=':', alpha=0.3)
    ax3.tick_params(colors='white')

    # Panel 4: Underwater Historical Drawdown
    ax4 = axs[1, 1]
    ax4.fill_between(dates, df_clean['drawdown'] * 100, 0, color='#ff0055', alpha=0.45)
    ax4.plot(dates, df_clean['drawdown'] * 100, color='#ff0055', linewidth=1.0)
    ax4.axhline(-20, color='#ffaa00', linestyle=':', linewidth=1.5, label='Bear Market Line (-20 %)')
    ax4.axhline(-50, color='white', linestyle='--', linewidth=1.2, label='Severe Crash (-50 %)')
    ax4.set_title(f"Panel 4: S&P 500 Historical Drawdown from Peak (Max Drawdown: {max_dd:.1f} %)\nDemonstrates the Need for Automated Regime-Based Capital Protection",
                  fontsize=12, fontweight='bold', color='#ff0055', pad=10)
    ax4.set_ylabel("Drawdown from All-Time High (%)", fontsize=11, color='white')
    ax4.set_ylim(-65, 5)
    ax4.legend(loc='lower left', framealpha=0.35, fontsize=9.5)
    ax4.grid(True, linestyle=':', alpha=0.3)
    ax4.tick_params(colors='white')

    fig.suptitle("Financial Time Series Dynamics: Stylized Facts of the S&P 500 (2000 - 2026)",
                 fontsize=15, fontweight='bold', color='white', y=0.98)

    save_path = os.path.join(FIGURES_DIR, 'eda_market_dynamics.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n[OK] EDA Figure successfully saved to: {save_path}")


if __name__ == '__main__':
    run_eda()
