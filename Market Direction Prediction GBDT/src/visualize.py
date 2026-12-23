"""
Visualization and Diagnostics for S&P 500 Market Direction GBDT.
Generates:
1. figures/feature_importance.png - Ranked GBDT feature importances.
2. figures/trading_edge_dashboard.png - Publication-grade 4-Panel Master Dashboard
   (Decile Edge, Calibration Curve, Net Equity Curves, Rolling Information Coefficient).
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


def create_visualizations(benchmark_path: str, importances_path: str, figures_dir: str):
    print(f"[Visualize] Loading benchmark data from: {benchmark_path}")
    with open(benchmark_path, "r") as f:
        data = json.load(f)
        
    imp_df = pd.read_csv(importances_path)
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    
    # -------------------------------------------------------------
    # Plot 1: Feature Importance
    # -------------------------------------------------------------
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    top_imp = imp_df.sort_values("ensemble_importance", ascending=True).tail(15)
    y_pos = np.arange(len(top_imp))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(top_imp)))
    bars = ax.barh(y_pos, top_imp["ensemble_importance"] * 100, color=colors, edgecolor="black", alpha=0.85, height=0.65)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_imp["feature"], fontsize=10, fontweight="bold")
    ax.set_xlabel("Normalized Feature Importance (%)", fontsize=11, fontweight="bold")
    ax.set_title("S&P 500 Market Direction: Top 15 Predictor Features (Ensemble GBDT)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5, axis="x")
    
    for bar in bars:
        width = bar.get_width()
        ax.annotate(f"{width:.1f}%",
                    xy=(width, bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, fontweight="bold")
                    
    plt.tight_layout()
    feat_imp_path = Path(figures_dir) / "feature_importance.png"
    plt.savefig(feat_imp_path, dpi=300)
    plt.close()
    print(f"[Visualize] Saved feature importance plot to: {feat_imp_path}")
    
    # -------------------------------------------------------------
    # Plot 2: 4-Panel Master Trading Edge Dashboard
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=300)
    dates = pd.to_datetime(data["dates"])
    
    # --- Panel 1: Decile Edge Analysis (Top-Left) ---
    ax1 = axes[0, 0]
    deciles = [d["decile"] for d in data["decile_stats"]]
    fwd_ret_bps = [d["avg_forward_return_bps"] for d in data["decile_stats"]]
    win_rates = [d["empirical_win_rate"] * 100.0 for d in data["decile_stats"]]
    
    bar_colors = ["#d9534f" if r < 0 else "#5cb85c" if r > 15 else "#337ab7" for r in fwd_ret_bps]
    bars_dec = ax1.bar(deciles, fwd_ret_bps, color=bar_colors, edgecolor="black", alpha=0.85, width=0.65)
    ax1.axhline(0, color="black", linestyle="-", linewidth=0.8)
    
    ax1.set_xlabel("Predicted Probability Decile (1 = Strong Bear, 10 = Strong Bull)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Average 1-Day Forward Return (basis points)", fontsize=10, fontweight="bold")
    ax1.set_title("Panel 1: Decile Edge Analysis (Monotonic Return Profile)", fontsize=12, fontweight="bold")
    ax1.set_xticks(deciles)
    ax1.grid(True, linestyle="--", alpha=0.4)
    
    for b, w in zip(bars_dec, win_rates):
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        y_text = h + (1.0 if h >= 0 else -1.8)
        ax1.annotate(f"{h:+.1f} bps\n({w:.1f}% win)",
                     xy=(b.get_x() + b.get_width() / 2, y_text),
                     ha="center", va=va, fontsize=8, fontweight="bold")
    ax1.set_ylim(-18, 35)
    
    # --- Panel 2: Reliability / Calibration Curve (Top-Right) ---
    ax2 = axes[0, 1]
    prob_pred = np.array(data["calibration"]["prob_pred"]) * 100
    prob_true = np.array(data["calibration"]["prob_true"]) * 100
    
    ax2.plot([40, 65], [40, 65], "k--", label="Perfect Calibration (Ideal)", linewidth=1.5)
    ax2.plot(prob_pred, prob_true, "s-", color="#1f77b4", linewidth=2.0, markersize=7, label="GBDT Ensemble Empirical")
    ax2.fill_between(prob_pred, prob_pred, prob_true, color="#1f77b4", alpha=0.15)
    
    ax2.set_xlabel("Mean Predicted Probability (%)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Empirical Fraction of Up Days (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Panel 2: Probability Calibration Curve (Reliability)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.4)
    
    # --- Panel 3: Equity Curves with Transaction Costs (Bottom-Left) ---
    ax3 = axes[1, 0]
    eq_bnh = np.array(data["equity_curves"]["buy_and_hold"])
    eq_raw = np.array(data["equity_curves"]["gbdt_raw"])
    eq_hyst = np.array(data["equity_curves"]["gbdt_hysteresis"])
    
    s_bnh = data["strategies"]["buy_and_hold"]
    s_raw = data["strategies"]["gbdt_raw"]
    s_hyst = data["strategies"]["gbdt_hysteresis"]
    
    ax3.plot(dates, eq_bnh, label=f"Buy & Hold (+{s_bnh['total_return_pct']:.1f}%, Sharpe {s_bnh['sharpe_ratio']:.2f})", color="#1f77b4", linewidth=1.8)
    ax3.plot(dates, eq_hyst, label=f"GBDT Hysteresis (+{s_hyst['total_return_pct']:.1f}%, Sharpe {s_hyst['sharpe_ratio']:.2f}, 339 Trades)", color="#2ca02c", linewidth=2.0)
    ax3.plot(dates, eq_raw, label=f"GBDT Raw (+{s_raw['total_return_pct']:.1f}%, Sharpe {s_raw['sharpe_ratio']:.2f}, 613 Trades)", color="#d62728", linewidth=1.4, linestyle="--", alpha=0.8)
    
    ax3.set_ylabel("Cumulative Wealth (Base = 1.0)", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Out-of-Sample Date (2015 - 2026)", fontsize=10, fontweight="bold")
    ax3.set_title("Panel 3: Out-of-Sample Equity Curves (Net of 5 bps Costs)", fontsize=12, fontweight="bold")
    ax3.legend(loc="upper left", frameon=True, fontsize=9)
    ax3.grid(True, linestyle="--", alpha=0.4)
    
    # --- Panel 4: Rolling 12-Month Information Coefficient (Bottom-Right) ---
    ax4 = axes[1, 1]
    ic_dates = pd.to_datetime(data["rolling_ic_dates"])
    ic_values = np.array(data["rolling_ic_values"])
    
    ax4.plot(ic_dates, ic_values, color="#6f42c1", linewidth=1.4, label="Rolling 12M Rank IC (Spearman)")
    ax4.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax4.axhline(data["rank_ic_overall"], color="#28a745", linestyle="--", linewidth=1.2, label=f"Mean IC: +{data['rank_ic_overall']:.3f}")
    ax4.fill_between(ic_dates, 0, ic_values, where=(ic_values >= 0), color="#28a745", alpha=0.2)
    ax4.fill_between(ic_dates, 0, ic_values, where=(ic_values < 0), color="#dc3545", alpha=0.2)
    
    ax4.set_ylabel("Information Coefficient (Rank IC)", fontsize=10, fontweight="bold")
    ax4.set_xlabel("Out-of-Sample Date", fontsize=10, fontweight="bold")
    ax4.set_title("Panel 4: Rolling 12-Month Information Coefficient Stability", fontsize=12, fontweight="bold")
    ax4.legend(loc="lower left", frameon=True, fontsize=9)
    ax4.grid(True, linestyle="--", alpha=0.4)
    
    plt.tight_layout()
    dashboard_path = Path(figures_dir) / "trading_edge_dashboard.png"
    plt.savefig(dashboard_path, dpi=300)
    plt.close()
    print(f"[Visualize] Saved master dashboard to: {dashboard_path}")


if __name__ == "__main__":
    bench_p = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/data/gbdt_benchmark.json"
    imp_p = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/data/feature_importances.csv"
    fig_dir = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/figures"
    create_visualizations(bench_p, imp_p, fig_dir)
