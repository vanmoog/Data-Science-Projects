"""
Pipeline & Model Architecture for Market Regime Switching:
1. Feature Extraction: Daily Log Returns & 20-Day Rolling Annualized Volatility.
2. MarketRegimeHMM: Gaussian Hidden Markov Model wrapper with deterministic state ordering,
   Baum-Welch parameter estimation, Viterbi state sequence decoding, and transition dynamics.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


class MarketRegimeHMM:
    """
    Gaussian Hidden Markov Model for financial regime detection.
    Enforces deterministic state assignment:
    State 0 = Low Volatility / Bull Regime (Steady positive drift, tight dispersion)
    State 1 = High Volatility / Bear & Crisis Regime (Negative drift, severe swings)
    """
    def __init__(self, n_regimes=2, n_iter=1000, random_state=42):
        self.n_regimes = n_regimes
        self.n_iter = n_iter
        self.random_state = random_state
        self.model = GaussianHMM(
            n_components=n_regimes,
            covariance_type="full",
            n_iter=n_iter,
            random_state=random_state
        )
        self.state_map = {}
        self.inv_state_map = {}
        self.is_fitted = False

    def _prepare_features(self, df):
        """Builds 2D array [Log_Returns, Rolling_Vol_20d]."""
        return np.column_stack([
            df['log_return'].values,
            df['rolling_vol_20d'].values
        ])

    def fit(self, df):
        X = self._prepare_features(df)
        self.model.fit(X)

        # Reorder states deterministically by return variance (volatility)
        # In full covariance, covars_[k, 0, 0] is the return variance
        variances = [self.model.covars_[i, 0, 0] for i in range(self.n_regimes)]
        sorted_indices = np.argsort(variances)  # index 0: lowest vola, index 1: highest vola

        self.state_map = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)}
        self.inv_state_map = {new_idx: old_idx for new_idx, old_idx in enumerate(sorted_indices)}
        self.is_fitted = True
        return self

    def predict(self, df):
        """Decodes the global maximum a posteriori (MAP) regime sequence using the Viterbi algorithm."""
        X = self._prepare_features(df)
        raw_states = self.model.predict(X)
        mapped_states = np.array([self.state_map[s] for s in raw_states], dtype=int)
        return mapped_states

    def predict_proba(self, df):
        """Calculates smoothed posterior state probabilities P(State_t = k | Data)."""
        X = self._prepare_features(df)
        raw_probs = self.model.predict_proba(X)
        mapped_probs = np.zeros_like(raw_probs)
        for old_idx, new_idx in self.state_map.items():
            mapped_probs[:, new_idx] = raw_probs[:, old_idx]
        return mapped_probs

    def get_transition_matrix(self):
        """Returns the reordered transition matrix [P_00, P_01; P_10, P_11]."""
        raw_trans = self.model.transmat_
        mapped_trans = np.zeros((self.n_regimes, self.n_regimes))
        for i in range(self.n_regimes):
            for j in range(self.n_regimes):
                mapped_trans[i, j] = raw_trans[self.inv_state_map[i], self.inv_state_map[j]]
        return mapped_trans

    def get_regime_statistics(self, df, states):
        """
        Calculates empirical statistics for each decoded market regime:
        - Annualized Return
        - Annualized Volatility
        - Frequency (% of days)
        - Expected Regime Duration in trading days: 1 / (1 - P_ii)
        """
        trans_mat = self.get_transition_matrix()
        stats = {}
        total_days = len(states)

        for r in range(self.n_regimes):
            mask = (states == r)
            r_days = int(np.sum(mask))
            r_returns = df.loc[mask, 'log_return']

            ann_return = float(r_returns.mean() * 252 * 100.0)
            ann_vol = float(r_returns.std() * np.sqrt(252) * 100.0)
            freq_pct = float(r_days / total_days * 100.0)
            persistence_prob = float(trans_mat[r, r])
            # Expected duration = 1 / (1 - P_ii)
            exp_duration = float(1.0 / (1.0 - persistence_prob)) if persistence_prob < 1.0 else 999.0

            stats[f"regime_{r}"] = {
                "name": "Bull / Low Volatility" if r == 0 else "Bear / High Volatility Crisis",
                "days": r_days,
                "frequency_pct": freq_pct,
                "ann_return_pct": ann_return,
                "ann_volatility_pct": ann_vol,
                "persistence_prob": persistence_prob,
                "expected_duration_days": exp_duration
            }
        return stats
