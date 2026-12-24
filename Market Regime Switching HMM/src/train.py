"""
Training, Latent State Estimation & Quantitative Backtesting:
1. Trains Gaussian HMM on 26 years of S&P 500 data.
2. Decodes latent market states (Bull vs Crisis) via Viterbi algorithm.
3. Quantifies transition probabilities and persistence.
4. Simulates a realistic Dynamic Risk-Management Strategy vs. Buy & Hold benchmark.
5. Saves results to data/hmm_benchmark.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, 'data', 'sp500_processed.parquet')
BENCHMARK_PATH = os.path.join(BASE_DIR, 'data', 'hmm_benchmark.json')

from pipeline import MarketRegimeHMM


def compute_performance_metrics(daily_returns, risk_free_annual=0.02):
    """Computes CAGR, Annualized Volatility, Sharpe Ratio, and Max Drawdown."""
    n_days = len(daily_returns)
    cum_returns = np.cumprod(1.0 + daily_returns)
    total_return = float(cum_returns[-1] - 1.0)
    cagr = float((cum_returns[-1] ** (252.0 / n_days)) - 1.0) * 100.0

    ann_vol = float(np.std(daily_returns) * np.sqrt(252.0) * 100.0)
    daily_rf = (1.0 + risk_free_annual) ** (1.0 / 252.0) - 1.0
    excess_returns = daily_returns - daily_rf
    sharpe = float(np.mean(excess_returns) / (np.std(daily_returns) + 1e-10) * np.sqrt(252.0))

    cum_max = np.maximum.accumulate(cum_returns)
    drawdowns = (cum_returns - cum_max) / cum_max
    max_dd = float(np.min(drawdowns) * 100.0)

    return {
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr,
        "annualized_volatility_pct": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_dd,
        "equity_curve": cum_returns.tolist(),
        "drawdown_curve": drawdowns.tolist()
    }


def run_training():
    print("=" * 70)
    print("GAUSSIAN HMM TRAINING & QUANTITATIVE REGIME STRATEGY BACKTEST")
    print("=" * 70)

    # 1. Load Data
    df = pd.read_parquet(PROCESSED_PATH)
    print(f"Loaded time series: {len(df)} trading sessions ({df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')})")

    # 2. Fit Gaussian HMM
    hmm = MarketRegimeHMM(n_regimes=2, n_iter=1000, random_state=42)
    hmm.fit(df)

    states = hmm.predict(df)
    probs = hmm.predict_proba(df)
    trans_mat = hmm.get_transition_matrix()
    regime_stats = hmm.get_regime_statistics(df, states)

    print("\n" + "-" * 50)
    print("DECODED LATENT MARKET REGIMES (26-YEAR SUMMARY)")
    print("-" * 50)
    for r_key, r_info in regime_stats.items():
        print(f"{r_info['name']} ({r_key}):")
        print(f"  - Trading Days        : {r_info['days']} days ({r_info['frequency_pct']:.1f}% of market time)")
        print(f"  - Annualized Return   : {r_info['ann_return_pct']:+.2f}%")
        print(f"  - Annualized Volatility: {r_info['ann_volatility_pct']:.2f}%")
        print(f"  - Daily Persistence   : {r_info['persistence_prob'] * 100:.1f}% probability of staying in state")
        print(f"  - Expected Duration   : {r_info['expected_duration_days']:.1f} consecutive trading days")

    print("\nTransition Probability Matrix:")
    print(f"  P(Bull -> Bull): {trans_mat[0, 0] * 100:.2f}%   |   P(Bull -> Crisis): {trans_mat[0, 1] * 100:.2f}%")
    print(f"  P(Crisis -> Bull): {trans_mat[1, 0] * 100:.2f}% |   P(Crisis -> Crisis): {trans_mat[1, 1] * 100:.2f}%")

    # 3. Quantitative Backtest (Dynamic Risk Management Strategy)
    # Strategy Rule:
    # We observe state at day t-1, allocate position for day t:
    # State 0 (Bull)   -> 100% S&P 500
    # State 1 (Crisis) -> 100% Cash at 2.0% risk-free rate (or 0% drawdown risk)
    rf_daily = (1.0 + 0.02) ** (1.0 / 252.0) - 1.0

    # Shift state by 1 to strictly prevent look-ahead bias
    position = np.zeros(len(df))
    # Invest when previous day was classified as Regime 0
    position[1:] = (states[:-1] == 0).astype(float)
    # First day defaulted to 1
    position[0] = 1.0

    benchmark_returns = df['pct_return'].values
    strategy_returns = position * benchmark_returns + (1.0 - position) * rf_daily

    # Performance
    perf_bh = compute_performance_metrics(benchmark_returns, risk_free_annual=0.02)
    perf_hmm = compute_performance_metrics(strategy_returns, risk_free_annual=0.02)

    print("\n" + "=" * 50)
    print("26-YEAR BACKTEST PERFORMANCE COMPARISON (2000 - 2026)")
    print("=" * 50)
    print(f"{'Performance Metric':30s} | {'Buy & Hold (S&P 500)':20s} | {'HMM Regime Strategy':20s}")
    print("-" * 76)
    print(f"{'Annualized Return (CAGR)':30s} | {perf_bh['cagr_pct']:19.2f}% | {perf_hmm['cagr_pct']:19.2f}%")
    print(f"{'Annualized Volatility':30s} | {perf_bh['annualized_volatility_pct']:19.2f}% | {perf_hmm['annualized_volatility_pct']:19.2f}%")
    print(f"{'Sharpe Ratio (Rf=2%)':30s} | {perf_bh['sharpe_ratio']:19.2f}  | {perf_hmm['sharpe_ratio']:19.2f} ")
    print(f"{'Maximum Drawdown (Peak-to-Trough)':30s} | {perf_bh['max_drawdown_pct']:19.2f}% | {perf_hmm['max_drawdown_pct']:19.2f}%")
    print(f"{'Total Cumulative Return':30s} | {perf_bh['total_return_pct']:19.1f}% | {perf_hmm['total_return_pct']:19.1f}%")

    # 4. Save Benchmark Payload
    dates_str = [d.strftime('%Y-%m-%d') for d in df.index]
    payload = {
        "dates": dates_str,
        "n_days": len(df),
        "regime_stats": regime_stats,
        "transition_matrix": trans_mat.tolist(),
        "states": states.tolist(),
        "posterior_probs": probs.tolist(),
        "close_prices": df['close'].tolist(),
        "performance": {
            "buy_and_hold": {
                "cagr_pct": perf_bh['cagr_pct'],
                "volatility_pct": perf_bh['annualized_volatility_pct'],
                "sharpe_ratio": perf_bh['sharpe_ratio'],
                "max_drawdown_pct": perf_bh['max_drawdown_pct'],
                "total_return_pct": perf_bh['total_return_pct']
            },
            "hmm_regime_strategy": {
                "cagr_pct": perf_hmm['cagr_pct'],
                "volatility_pct": perf_hmm['annualized_volatility_pct'],
                "sharpe_ratio": perf_hmm['sharpe_ratio'],
                "max_drawdown_pct": perf_hmm['max_drawdown_pct'],
                "total_return_pct": perf_hmm['total_return_pct']
            }
        },
        "equity_curves": {
            "buy_and_hold": perf_bh['equity_curve'],
            "hmm_strategy": perf_hmm['equity_curve']
        },
        "drawdown_curves": {
            "buy_and_hold": perf_bh['drawdown_curve'],
            "hmm_strategy": perf_hmm['drawdown_curve']
        }
    }

    with open(BENCHMARK_PATH, 'w', encoding='utf-8') as f:
        json.dump(payload, f)

    print(f"\n[OK] Benchmark successfully saved to: {BENCHMARK_PATH}")


if __name__ == '__main__':
    run_training()
