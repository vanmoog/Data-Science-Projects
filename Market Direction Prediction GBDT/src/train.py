"""
Purged Walk-Forward Time Series Training with LightGBM and XGBoost.
Implements an expanding-window walk-forward validation (2015-2026 Out-of-Sample):
- Prevents lookahead bias
- Enforces shallow depth & regularization against market noise
- Compares LightGBM, XGBoost, and an Ensemble
- Exports out-of-sample predictions & feature importances.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score, brier_score_loss
import lightgbm as lgb
import xgboost as xgb


def train_walk_forward(features_path: str, predictions_path: str, importances_path: str):
    print(f"[Train] Loading features from {features_path}")
    df = pd.read_parquet(features_path)
    
    feature_cols = [
        "return_1d", "return_3d", "return_5d", "return_10d", "return_21d",
        "dist_sma_20d", "dist_sma_50d", "dist_sma_200d", "sma_50_200_ratio",
        "rsi_14", "macd_hist_norm", "stoch_k_14",
        "atr_14_norm", "parkinson_vol_20d", "bb_pct_b",
        "volume_zscore_20d", "volume_up_ratio_10d",
        "day_of_week", "is_month_turn"
    ]
    
    target_col = "target_up_1d"
    forward_ret_col = "forward_return_1d"
    
    print(f"[Train] Dataset size: {len(df)} rows from {df.index.min().date()} to {df.index.max().date()}")
    print(f"[Train] Overall Up-day baseline: {df[target_col].mean()*100:.2f}%")
    
    # We define expanding walk-forward splits by calendar year starting from 2015
    test_years = sorted(list(set(df.index[df.index.year >= 2015].year)))
    print(f"[Train] Walk-forward testing over {len(test_years)} years: {test_years}")
    
    oos_preds = []
    lgb_importances = []
    xgb_importances = []
    
    for yr in test_years:
        train_mask = df.index.year < yr
        test_mask = df.index.year == yr
        
        X_train, y_train = df.loc[train_mask, feature_cols], df.loc[train_mask, target_col]
        X_test, y_test = df.loc[test_mask, feature_cols], df.loc[test_mask, target_col]
        
        if len(X_test) == 0:
            continue
            
        # LightGBM configuration: shallow trees, leaf-wise with heavy regularization
        model_lgb = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42 + yr,
            verbose=-1
        )
        model_lgb.fit(X_train, y_train)
        preds_lgb = model_lgb.predict_proba(X_test)[:, 1]
        lgb_importances.append(model_lgb.feature_importances_)
        
        # XGBoost configuration: depth-wise with L2 regularization
        model_xgb = xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=30,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42 + yr,
            eval_metric="logloss"
        )
        model_xgb.fit(X_train, y_train)
        preds_xgb = model_xgb.predict_proba(X_test)[:, 1]
        xgb_importances.append(model_xgb.feature_importances_)
        
        # Ensemble prediction (50/50 blend)
        preds_ens = 0.5 * preds_lgb + 0.5 * preds_xgb
        
        fold_df = pd.DataFrame({
            "target": y_test.values,
            "forward_return": df.loc[test_mask, forward_ret_col].values,
            "close": df.loc[test_mask, "close"].values,
            "prob_lgb": preds_lgb,
            "prob_xgb": preds_xgb,
            "prob_ens": preds_ens,
        }, index=X_test.index)
        
        oos_preds.append(fold_df)
        
        acc_ens = accuracy_score(y_test, (preds_ens >= 0.5).astype(int))
        auc_ens = roc_auc_score(y_test, preds_ens)
        print(f"  Year {yr}: Train={len(X_train)}d, Test={len(X_test)}d | Acc={acc_ens*100:.1f}%, AUC={auc_ens:.3f}")
        
    all_oos = pd.concat(oos_preds).sort_index()
    print(f"\n[Train] Total Out-of-Sample test days: {len(all_oos)} ({all_oos.index.min().date()} to {all_oos.index.max().date()})")
    
    # Evaluate Out-of-Sample Metrics
    for name, col in [("LightGBM", "prob_lgb"), ("XGBoost", "prob_xgb"), ("Ensemble GBDT", "prob_ens")]:
        y_true = all_oos["target"]
        probs = all_oos[col]
        preds_bin = (probs >= 0.5).astype(int)
        
        acc = accuracy_score(y_true, preds_bin)
        auc = roc_auc_score(y_true, probs)
        brier = brier_score_loss(y_true, probs)
        loss = log_loss(y_true, probs)
        print(f"  [{name} OOS]: Accuracy={acc*100:.2f}%, ROC-AUC={auc:.4f}, Brier={brier:.4f}, LogLoss={loss:.4f}")
        
    # Save OOS Predictions
    Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
    all_oos.to_parquet(predictions_path)
    print(f"[Train] Saved predictions to {predictions_path}")
    
    # Save Feature Importances
    avg_lgb_imp = np.mean(lgb_importances, axis=0)
    avg_xgb_imp = np.mean(xgb_importances, axis=0)
    
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "lgb_importance": avg_lgb_imp,
        "xgb_importance": avg_xgb_imp,
    })
    imp_df["ensemble_importance"] = (imp_df["lgb_importance"] / imp_df["lgb_importance"].sum() +
                                     imp_df["xgb_importance"] / imp_df["xgb_importance"].sum()) / 2.0
    imp_df = imp_df.sort_values("ensemble_importance", ascending=False)
    imp_df.to_csv(importances_path, index=False)
    print(f"[Train] Saved feature importances to {importances_path}")
    
    return all_oos, imp_df


if __name__ == "__main__":
    feat_p = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/data/sp500_features.parquet"
    pred_p = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/data/predictions.parquet"
    imp_p = "c:/Users/iamva/Desktop/antigravity/Data Science Projects/Market Direction Prediction GBDT/data/feature_importances.csv"
    train_walk_forward(feat_p, pred_p, imp_p)
