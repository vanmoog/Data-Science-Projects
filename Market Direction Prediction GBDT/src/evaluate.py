"""
Quantitative Evaluation & Edge Analysis for GBDT S&P 500 Predictor.
Implements:
1. Decile Edge Analysis (Monotonicity of forward returns vs model conviction)
2. Information Coefficient (Spearman Rank IC)
3. Calibration & Reliability Curve analysis
4. Realistic Trading Backtest with 5 bps transaction costs vs Buy & Hold
5. Benchmark JSON export.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve


def run_evaluation(predictions_path: str, benchmark_path: str):
    print(f"[Evaluate] Loading predictions from: {predictions_path}")
    df = pd.read_parquet(predictions_path)
    
    y_true = df["target"].values
    fwd_ret = df["forward_return"].values
    probs = df["prob_ens"].values
    
    # 1. Decile Edge Analysis
    # Group probabilities into 10 quantiles
    df["prob_decile"] = pd.qcut(df["prob_ens"], q=10, labels=False) + 1
    
    decile_stats = []
    for d in range(1, 11):
        mask = df["prob_decile"] == d
        sub = df[mask]
        n_days = len(sub)
        avg_prob = sub["prob_ens"].mean()
        empirical_win_rate = sub["target"].mean()
        avg_fwd_return = sub["forward_return"].mean()
        ann_fwd_return = avg_fwd_return * 252.0
        
        decile_stats.append({
            "decile": int(d),
            "n_days": int(n_days),
            "avg_predicted_prob": float(avg_prob),
            "empirical_win_rate": float(empirical_win_rate),
            "avg_forward_return_bps": float(avg_fwd_return * 10000.0),
            "ann_forward_return_pct": float(ann_fwd_return * 100.0)
        })
        
    decile_df = pd.DataFrame(decile_stats)
    print("\n" + "=" * 65)
    print("DECILE EDGE ANALYSIS (Out-of-Sample 2015-2026)")
    print("=" * 65)
    print(f"{'Decile':<8} {'Avg Prob':<10} {'Emp WinRate':<14} {'Avg Fwd Ret':<14} {'Ann Return':<12}")
    print("-" * 65)
    for row in decile_stats:
        print(f"Decile {row['decile']:<2} {row['avg_predicted_prob']*100:>7.2f}%   {row['empirical_win_rate']*100:>10.2f}%   {row['avg_forward_return_bps']:>10.2f} bps  {row['ann_forward_return_pct']:>9.2f}%")
    print("=" * 65)
    
    # 2. Information Coefficient (IC)
    overall_rank_ic, p_val = spearmanr(probs, fwd_ret)
    print(f"\n[Evaluate] Overall Spearman Rank IC: {overall_rank_ic:.4f} (p-value: {p_val:.4f})")
    
    # Rolling 252-day IC
    rolling_ics = []
    window = 252
    for i in range(window, len(df)):
        sub_p = probs[i - window : i]
        sub_r = fwd_ret[i - window : i]
        ic_val, _ = spearmanr(sub_p, sub_r)
        rolling_ics.append(ic_val)
    rolling_ic_series = pd.Series(rolling_ics, index=df.index[window:])
    
    # 3. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_true, probs, n_bins=10)
    
    # 4. Realistic Trading Backtests
    # Cost: 5 basis points per side (0.05% = 0.0005)
    cost_per_trade = 0.0005
    
    def simulate_strategy(signal_series: pd.Series, fwd_returns: pd.Series, name: str):
        # signal: 1 = Long, 0 = Cash
        pos = signal_series.shift(0).fillna(0.0)  # Signal known at t close, return earned t+1
        trades = (pos.diff().abs() > 0).astype(float)
        # First entry costs
        trades.iloc[0] = 1.0 if pos.iloc[0] > 0 else 0.0
        
        gross_return = pos * fwd_returns
        costs = trades * cost_per_trade
        net_return = gross_return - costs
        
        equity = (1.0 + net_return).cumprod()
        cum_peak = equity.cummax()
        drawdown = (equity - cum_peak) / cum_peak
        
        n_years = len(net_return) / 252.0
        total_return = equity.iloc[-1] - 1.0
        cagr = (equity.iloc[-1] ** (1.0 / n_years)) - 1.0
        ann_vol = net_return.std() * np.sqrt(252.0)
        sharpe = (cagr / ann_vol) if ann_vol > 0 else 0.0
        max_dd = drawdown.min()
        calmar = abs(cagr / max_dd) if max_dd != 0 else 0.0
        
        # Trade statistics
        pos_returns = net_return[pos > 0]
        win_days = (pos_returns > 0).sum()
        total_pos_days = len(pos_returns)
        win_rate = (win_days / total_pos_days) if total_pos_days > 0 else 0.0
        
        gains = pos_returns[pos_returns > 0].sum()
        losses = abs(pos_returns[pos_returns < 0].sum())
        profit_factor = (gains / losses) if losses > 0 else 0.0
        n_trades = int(trades.sum())
        
        return {
            "name": name,
            "total_return_pct": float(total_return * 100.0),
            "cagr_pct": float(cagr * 100.0),
            "ann_volatility_pct": float(ann_vol * 100.0),
            "sharpe_ratio": float(sharpe),
            "max_drawdown_pct": float(max_dd * 100.0),
            "calmar_ratio": float(calmar),
            "win_rate_pct": float(win_rate * 100.0),
            "profit_factor": float(profit_factor),
            "n_trades": n_trades,
            "exposure_pct": float((pos > 0).mean() * 100.0),
            "equity_curve": equity.tolist(),
            "drawdown_curve": drawdown.tolist(),
        }
        
    fwd_ret_series = pd.Series(fwd_ret, index=df.index)
    
    # Strategy 0: Buy & Hold S&P 500
    bnh_signal = pd.Series(1.0, index=df.index)
    res_bnh = simulate_strategy(bnh_signal, fwd_ret_series, "Buy & Hold (S&P 500)")
    
    # Strategy 1: Standard GBDT Directional (P(Up) >= 0.50)
    std_signal = (df["prob_ens"] >= 0.50).astype(float)
    res_std = simulate_strategy(std_signal, fwd_ret_series, "GBDT Raw (P >= 0.50)")
    
    # Strategy 2: High Conviction GBDT (P(Up) >= 0.525)
    conv_signal = (df["prob_ens"] >= 0.525).astype(float)
    res_conv = simulate_strategy(conv_signal, fwd_ret_series, "GBDT Conviction (P >= 0.525)")
    
    # Strategy 3: Hysteresis Filtered (Turnover Reduction: Enter > 0.53, Exit < 0.49)
    probs_arr = df["prob_ens"].values
    pos_hyst = np.zeros(len(probs_arr))
    curr_state = 1.0  # start long
    for idx, p in enumerate(probs_arr):
        if p > 0.53:
            curr_state = 1.0
        elif p < 0.49:
            curr_state = 0.0
        pos_hyst[idx] = curr_state
    hyst_signal = pd.Series(pos_hyst, index=df.index)
    res_hyst = simulate_strategy(hyst_signal, fwd_ret_series, "GBDT Hysteresis (Low-Turnover)")
    
    print("\n" + "=" * 75)
    print("OUT-OF-SAMPLE BACKTEST COMPARISON (2015 - 2026, 5 bps Cost/Trade)")
    print("=" * 75)
    for r in [res_bnh, res_std, res_conv, res_hyst]:
        print(f"[{r['name']}]")
        print(f"  Total Return:    {r['total_return_pct']:>8.2f}%  | CAGR:          {r['cagr_pct']:>6.2f}%")
        print(f"  Volatility:      {r['ann_volatility_pct']:>8.2f}%  | Sharpe Ratio:  {r['sharpe_ratio']:>6.2f}")
        print(f"  Max Drawdown:    {r['max_drawdown_pct']:>8.2f}%  | Calmar Ratio:  {r['calmar_ratio']:>6.2f}")
        print(f"  Win Rate:        {r['win_rate_pct']:>8.2f}%  | Profit Factor: {r['profit_factor']:>6.2f}")
        print(f"  Exposure:        {r['exposure_pct']:>8.2f}%  | Trades:        {r['n_trades']:>6d}")
        print("-" * 75)
        
    # Compile benchmark JSON
    benchmark_data = {
        "dates": [d.strftime("%Y-%m-%d") for d in df.index],
        "n_test_days": len(df),
        "rank_ic_overall": float(overall_rank_ic),
        "rank_ic_pval": float(p_val),
        "rolling_ic_dates": [d.strftime("%Y-%m-%d") for d in rolling_ic_series.index],
        "rolling_ic_values": rolling_ic_series.tolist(),
        "decile_stats": decile_stats,
        "calibration": {
            "prob_pred": prob_pred.tolist(),
            "prob_true": prob_true.tolist()
        },
        "strategies": {
            "buy_and_hold": {k: v for k, v in res_bnh.items() if k not in ["equity_curve", "drawdown_curve"]},
            "gbdt_raw": {k: v for k, v in res_std.items() if k not in ["equity_curve", "drawdown_curve"]},
            "gbdt_conviction": {k: v for k, v in res_conv.items() if k not in ["equity_curve", "drawdown_curve"]},
            "gbdt_hysteresis": {k: v for k, v in res_hyst.items() if k not in ["equity_curve", "drawdown_curve"]},
        },
        "equity_curves": {
            "buy_and_hold": res_bnh["equity_curve"],
            "gbdt_raw": res_std["equity_curve"],
            "gbdt_conviction": res_conv["equity_curve"],
            "gbdt_hysteresis": res_hyst["equity_curve"]
        }
    }
    
    Path(benchmark_path).parent.mkdir(parents=True, exist_ok=True)
    with open(benchmark_path, "w") as f:
        json.dump(benchmark_data, f, indent=2)
    print(f"\n[Evaluate] Saved benchmark metrics to: {benchmark_path}")
    return benchmark_data


if __name__ == "__main__":
    pred_p = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/data/predictions.parquet"
    bench_p = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/data/gbdt_benchmark.json"
    run_evaluation(pred_p, bench_p)
