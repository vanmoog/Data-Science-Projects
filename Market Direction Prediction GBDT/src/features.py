"""
Feature Engineering for S&P 500 Market Direction Prediction.
Strictly leakage-free and stationary: computes momentum, trend distances,
volatility estimators, volume dynamics, and calendar indicators.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = (delta.where(delta > 0, 0.0))
    loss = (-delta.where(delta < 0, 0.0))
    
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    
    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def build_features(input_path: str, output_path: str) -> pd.DataFrame:
    print(f"[Features] Loading raw data from: {input_path}")
    raw_df = pd.read_parquet(input_path)
    
    # Normalize columns (handle MultiIndex or tuple columns from yfinance)
    if isinstance(raw_df.columns, pd.MultiIndex) or (len(raw_df.columns) > 0 and isinstance(raw_df.columns[0], tuple)):
        daily_cols = [c for c in raw_df.columns if c[0] == '1d']
        if not daily_cols:
            daily_cols = raw_df.columns
        df = raw_df[daily_cols].copy()
        df.columns = [c[-1].lower() for c in daily_cols]
    else:
        df = raw_df.copy()
        df.columns = [str(c).lower() for c in df.columns]
    
    # Ensure datetime index
    df = df.sort_index().dropna(subset=['close'])
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
    elif not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    
    feat = pd.DataFrame(index=df.index)
    feat["open"] = df["open"]
    feat["high"] = df["high"]
    feat["low"] = df["low"]
    feat["close"] = df["close"]
    feat["volume"] = df["volume"]
    
    # 1. Stationary Returns & Momentum
    feat["return_1d"] = close.pct_change(1)
    feat["return_3d"] = close.pct_change(3)
    feat["return_5d"] = close.pct_change(5)
    feat["return_10d"] = close.pct_change(10)
    feat["return_21d"] = close.pct_change(21)
    
    # 2. Moving Average Distances
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    sma_200 = close.rolling(200).mean()
    
    feat["dist_sma_20d"] = (close - sma_20) / sma_20
    feat["dist_sma_50d"] = (close - sma_50) / sma_50
    feat["dist_sma_200d"] = (close - sma_200) / sma_200
    feat["sma_50_200_ratio"] = (sma_50 - sma_200) / sma_200
    
    # 3. Oscillators
    feat["rsi_14"] = compute_rsi(close, 14)
    
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    feat["macd_hist_norm"] = (macd_line - signal_line) / close
    
    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    feat["stoch_k_14"] = (close - low_14) / (high_14 - low_14 + 1e-9)
    
    # 4. Volatility & Price Ranges
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_14 = true_range.rolling(14).mean()
    feat["atr_14_norm"] = atr_14 / close
    
    # Parkinson Volatility (High-Low estimator)
    hl_ratio = np.log(high / low)
    parkinson = np.sqrt((1.0 / (4.0 * np.log(2.0))) * (hl_ratio ** 2).rolling(20).mean()) * np.sqrt(252)
    feat["parkinson_vol_20d"] = parkinson
    
    # Bollinger Bands %B
    std_20 = close.rolling(20).std()
    upper_bb = sma_20 + 2.0 * std_20
    lower_bb = sma_20 - 2.0 * std_20
    feat["bb_pct_b"] = (close - lower_bb) / (upper_bb - lower_bb + 1e-9)
    
    # 5. Volume Dynamics
    vol_sma_20 = volume.rolling(20).mean()
    vol_std_20 = volume.rolling(20).std()
    feat["volume_zscore_20d"] = (volume - vol_sma_20) / (vol_std_20 + 1e-9)
    
    up_day_mask = feat["return_1d"] > 0
    up_volume = volume.where(up_day_mask, 0.0)
    feat["volume_up_ratio_10d"] = up_volume.rolling(10).sum() / (volume.rolling(10).sum() + 1e-9)
    
    # 6. Calendar Seasonality
    feat["day_of_week"] = feat.index.dayofweek
    # Month turn: first 3 days or last 2 days of month
    day = feat.index.day
    is_month_start = day <= 3
    is_month_end = feat.index.is_month_end | (feat.index + pd.Timedelta(days=1)).is_month_end | (feat.index + pd.Timedelta(days=2)).is_month_end
    feat["is_month_turn"] = (is_month_start | is_month_end).astype(int)
    
    # 7. Targets (Strictly forward-looking without leak into features)
    feat["forward_return_1d"] = (close.shift(-1) - close) / close
    feat["target_up_1d"] = (feat["forward_return_1d"] > 0).astype(int)
    
    # Drop rows with NaN (warmup period of 200 days + last row with NaN target)
    initial_len = len(feat)
    feat_clean = feat.dropna().copy()
    print(f"[Features] Filtered NaNs: {initial_len} -> {len(feat_clean)} valid trading days.")
    
    # Save output
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_clean.to_parquet(output_path)
    print(f"[Features] Successfully saved features dataset to: {output_path}")
    
    feature_cols = [
        "return_1d", "return_3d", "return_5d", "return_10d", "return_21d",
        "dist_sma_20d", "dist_sma_50d", "dist_sma_200d", "sma_50_200_ratio",
        "rsi_14", "macd_hist_norm", "stoch_k_14",
        "atr_14_norm", "parkinson_vol_20d", "bb_pct_b",
        "volume_zscore_20d", "volume_up_ratio_10d",
        "day_of_week", "is_month_turn"
    ]
    print(f"[Features] Total {len(feature_cols)} predictor features engineered.")
    return feat_clean


if __name__ == "__main__":
    raw_file = "c:/Users/iamva/Desktop/antigravity/Quant Strategy/data/yfinance_spx_combined.parquet"
    out_file = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/data/sp500_features.parquet"
    build_features(raw_file, out_file)
