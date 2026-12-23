# S&P 500 Market Direction Prediction with GBDT (LightGBM & XGBoost)

## Overview
This quantitative machine learning project implements an end-to-end framework to predict the next-day direction (Up vs. Down) of the S&P 500 index using Gradient Boosted Decision Trees (LightGBM and XGBoost).

## Pipeline Components
1. **Leakage-Free Feature Engineering (`src/features.py`)**: Computes 18 stationary indicators across momentum, trend distance, normalized volatility, volume dynamics, and calendar seasonality.
2. **Purged Walk-Forward Training (`src/train.py`)**: Strict chronological out-of-sample validation to prevent lookahead bias.
3. **Decile Edge Analysis & Trading Backtest (`src/evaluate.py`)**: Validates predictive monotonicity across probability deciles and simulates a realistic trading strategy with transaction costs (5 bps).
4. **Diagnostic Master Dashboard (`src/visualize.py`)**: Generates publication-grade visual diagnostics.
