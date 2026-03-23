"""
Market Regime Detector - GMM-based Market State Classification
===============================================================

Uses Gaussian Mixture Model to detect market regime (trending vs choppy).
"""

import numpy as np
import pandas as pd
import logging
from sklearn.mixture import GaussianMixture
from collections import deque

logger = logging.getLogger("RegimeDetector")


class MarketRegimeDetector:
    def __init__(self, history_size: int = 1000):
        """
        GMM-based Market Regime Classifier.
        Detects whether market is TRENDING or CHOPPY/RANGING.
        """
        self.history_size = history_size
        self.prices = deque(maxlen=history_size)

        # GMM Model (n_components=2: choppy vs trending)
        self.gmm = GaussianMixture(n_components=2, covariance_type='full', random_state=42)
        self.is_trained = False
        self.current_regime = "TRAINING"

        self.regime_map = {0: "UNKNOWN", 1: "UNKNOWN"}

        # Stability tracking to prevent oscillation warnings
        self._regime_history = deque(maxlen=5)
        self._stable_regime = None

    def load_global_weights(self, filepath: str = "regime_model_weights.pkl"):
        """Load pre-trained GMM weights for inference-only mode."""
        import joblib
        import os
        if os.path.exists(filepath):
            try:
                self.gmm = joblib.load(filepath)
                self.is_trained = True
                self._map_clusters_from_loaded_gmm()
                logger.info(f"[Regime Detector] Loaded Global Anchored GMM from {filepath}")
            except Exception as e:
                logger.error(f"Failed to load GMM weights: {e}")

    def save_global_weights(self, filepath: str = "regime_model_weights.pkl"):
        """Save trained GMM configuration."""
        import joblib
        if self.is_trained:
            joblib.dump(self.gmm, filepath)
            logger.info(f"[Regime Detector] Saved GMM weights to {filepath}")

    def _map_clusters_from_loaded_gmm(self):
        """Map cluster indices to regime names based on feature means."""
        means = self.gmm.means_
        cluster_0_ret_abs = abs(means[0][0])
        cluster_1_ret_abs = abs(means[1][0])

        if cluster_0_ret_abs > cluster_1_ret_abs:
            self.regime_map[0] = "TRENDING"
            self.regime_map[1] = "CHOPPY"
        else:
            self.regime_map[0] = "CHOPPY"
            self.regime_map[1] = "TRENDING"

    def add_price(self, price: float):
        """Add price to history queue."""
        self.prices.append(price)

    def _extract_features(self) -> np.ndarray:
        """Extract features for regime classification: returns and volatility."""
        prices = pd.Series(list(self.prices))
        returns = prices.pct_change().dropna()

        # Feature 1: 14-period rolling return (momentum)
        roll_ret = returns.rolling(14).sum()
        # Feature 2: 14-period volatility
        roll_vol = returns.rolling(14).std()

        df = pd.DataFrame({'ret': roll_ret, 'vol': roll_vol}).dropna()
        return df.values

    def train(self):
        """Train GMM classifier when enough history is available."""
        if len(self.prices) < 200:
            return  # Not enough data

        features = self._extract_features()
        if len(features) < 100:
            return

        try:
            self.gmm.fit(features)
            self.is_trained = True
            self._map_clusters_from_loaded_gmm()
            logger.info("[Regime Detector] GMM classifier training complete.")
        except Exception as e:
            logger.error(f"GMM Train Error: {e}")

    def detect_regime(self) -> str:
        """
        Infer current market state.
        """
        if not self.is_trained:
            self.train()
            return "UNKNOWN (TRAINING)"

        features = self._extract_features()
        if len(features) < 1:
            return self.current_regime

        # Get last window as current feature vector
        current_feature = features[-1].reshape(1, -1)
        cluster_idx = self.gmm.predict(current_feature)[0]

        new_regime = self.regime_map[cluster_idx]

        # Track regime history for stability
        self._regime_history.append(new_regime)

        # Require 5 consecutive same readings before confirming regime change
        # This prevents oscillation noise
        if len(self._regime_history) >= 5:
            recent = list(self._regime_history)[-5:]
            if all(r == new_regime for r in recent) and new_regime != self._stable_regime:
                # State transition confirmed after 5 stable readings
                if self._stable_regime is not None and self._stable_regime != "TRAINING":
                    logger.info(f"[Regime Shift] Market state: {new_regime}")
                self._stable_regime = new_regime
                self.current_regime = new_regime

        return self.current_regime

    def get_dynamic_weights(self) -> list:
        """
        Return dynamic multi-factor weights based on current regime.
        11 dimensions: [Trend, RSI, OIB, CVD, BB, VWAP, AI, Microprice, Liq_Pressure, Funding_Delta, Whale_Conc]
        """
        # Default base weights (11 items)
        w = [
            0.15, -0.05, 0.15, 0.10, -0.05, 0.05, 0.10, 0.05,
            0.10, 0.10, 0.10
        ]

        if "TRENDING" in self.current_regime:
            # Trending market: emphasize trend following and momentum
            w[0] = 0.35
            w[9], w[10] = 0.15, 0.15
            w[1], w[4] = -0.02, -0.02
        elif "CHOPPY" in self.current_regime:
            # Choppy market: emphasize mean reversion and microstructure
            w[0] = 0.0
            w[1], w[4] = -0.15, -0.15
            w[7] = 0.15
            w[10] = 0.15
            w[8] = 0.15

        return w


# Test
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    detector = MarketRegimeDetector()

    logger.info("Injecting random walk data as choppy market...")
    base_price = 60000
    for _ in range(500):
        base_price += np.random.normal(0, 10)
        detector.add_price(base_price)

    logger.info(f"Detection result: {detector.detect_regime()}")

    logger.info("Injecting sharp uptrend data...")
    for _ in range(50):
        base_price += np.random.normal(50, 10)
        detector.add_price(base_price)

    logger.info(f"Detection result: {detector.detect_regime()}")
    logger.info(f"Dynamic weights: {detector.get_dynamic_weights()}")
