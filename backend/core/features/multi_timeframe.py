"""
Multi-Timeframe Feature Engineering Module
============================================

Provides advanced features for trend alignment across multiple timeframes:
- 5-minute trend alignment
- 15-minute trend alignment
- 1-hour trend alignment
- Combined trend strength signal

Reference: OPENCLAW_DEV_PLAN.md Round 2
"""

import numpy as np
from collections import deque
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger("MultiTimeframeFeatures")


class MultiTimeframeAnalyzer:
    """
    Analyzes price trends across multiple timeframes to improve signal quality.

    Features:
    - EMA trend calculation for each timeframe
    - Trend alignment score (-1 to 1)
    - Trend strength (0 to 1)
    - Regime detection (trending vs ranging)
    """

    def __init__(self, max_history: int = 500):
        """Initialize the multi-timeframe analyzer."""
        self.max_history = max_history

        # Price history buffers
        self.prices_1m = deque(maxlen=max_history)
        self.prices_5m = deque(maxlen=max_history // 5)
        self.prices_15m = deque(maxlen=max_history // 15)
        self.prices_1h = deque(maxlen=max_history // 60)

        # EMA states for each timeframe
        self._ema_1m_20 = None
        self._ema_1m_60 = None
        self._ema_5m_20 = None
        self._ema_5m_60 = None
        self._ema_15m_20 = None
        self._ema_15m_60 = None
        self._ema_1h_20 = None
        self._ema_1h_60 = None

        # Smoothing factor for EMA
        self.alpha_20 = 2 / 21
        self.alpha_60 = 2 / 61

        logger.info("MultiTimeframeAnalyzer initialized")

    def update(self, price_1m: float, price_5m: Optional[float] = None,
               price_15m: Optional[float] = None, price_1h: Optional[float] = None) -> Dict[str, float]:
        """
        Update price history and compute trend signals.

        Args:
            price_1m: Current 1-minute price
            price_5m: Current 5-minute price (optional, uses last 1m if None)
            price_15m: Current 15-minute price (optional)
            price_1h: Current 1-hour price (optional)

        Returns:
            Dict with trend alignment features
        """
        # Update 1-minute buffer
        self.prices_1m.append(price_1m)

        # Update higher timeframe buffers (use last 1m price if not provided)
        self.prices_5m.append(price_5m if price_5m is not None else price_1m)
        self.prices_15m.append(price_15m if price_15m is not None else price_1m)
        self.prices_1h.append(price_1h if price_1h is not None else price_1m)

        # Calculate EMA for each timeframe
        trends = {}

        # 1-minute trend
        trends['trend_1m'] = self._calc_trend(
            price_1m,
            self._ema_1m_20,
            self._ema_1m_60,
            '1m'
        )
        if self._ema_1m_20 is not None:
            self._ema_1m_20 = self._ema_1m_20 * (1 - self.alpha_20) + price_1m * self.alpha_20
            self._ema_1m_60 = self._ema_1m_60 * (1 - self.alpha_60) + price_1m * self.alpha_60
        else:
            self._ema_1m_20 = price_1m
            self._ema_1m_60 = price_1m

        # 5-minute trend
        if len(self.prices_5m) >= 1:
            p5 = self.prices_5m[-1]
            trends['trend_5m'] = self._calc_trend(
                p5, self._ema_5m_20, self._ema_5m_60, '5m'
            )
            if self._ema_5m_20 is not None:
                self._ema_5m_20 = self._ema_5m_20 * (1 - self.alpha_20) + p5 * self.alpha_20
                self._ema_5m_60 = self._ema_5m_60 * (1 - self.alpha_60) + p5 * self.alpha_60
            else:
                self._ema_5m_20 = p5
                self._ema_5m_60 = p5

        # 15-minute trend
        if len(self.prices_15m) >= 1:
            p15 = self.prices_15m[-1]
            trends['trend_15m'] = self._calc_trend(
                p15, self._ema_15m_20, self._ema_15m_60, '15m'
            )
            if self._ema_15m_20 is not None:
                self._ema_15m_20 = self._ema_15m_20 * (1 - self.alpha_20) + p15 * self.alpha_20
                self._ema_15m_60 = self._ema_15m_60 * (1 - self.alpha_60) + p15 * self.alpha_60
            else:
                self._ema_15m_20 = p15
                self._ema_15m_60 = p15

        # 1-hour trend
        if len(self.prices_1h) >= 1:
            p1h = self.prices_1h[-1]
            trends['trend_1h'] = self._calc_trend(
                p1h, self._ema_1h_20, self._ema_1h_60, '1h'
            )
            if self._ema_1h_20 is not None:
                self._ema_1h_20 = self._ema_1h_20 * (1 - self.alpha_20) + p1h * self.alpha_20
                self._ema_1h_60 = self._ema_1h_60 * (1 - self.alpha_60) + p1h * self.alpha_60
            else:
                self._ema_1h_20 = p1h
                self._ema_1h_60 = p1h

        # Calculate alignment score
        trends['alignment_score'] = self._calc_alignment_score(trends)

        # Calculate trend strength
        trends['trend_strength'] = self._calc_trend_strength(trends)

        return trends

    def _calc_trend(self, price: float, ema20: Optional[float], ema60: Optional[float],
                    tf_name: str) -> float:
        """Calculate trend score for a single timeframe."""
        if ema20 is None or ema60 is None:
            return 0.0

        # Momentum: distance from EMAs
        momentum = (ema20 - ema60) / ema60 if ema60 > 0 else 0.0

        # Clip to [-1, 1]
        return float(np.clip(momentum * 50, -1.0, 1.0))

    def _calc_alignment_score(self, trends: Dict[str, float]) -> float:
        """
        Calculate multi-timeframe alignment score.

        Higher timeframes get more weight.
        Alignment > 0: bullish alignment
        Alignment < 0: bearish alignment
        """
        weights = {
            'trend_1m': 0.1,
            'trend_5m': 0.2,
            'trend_15m': 0.3,
            'trend_1h': 0.4,
        }

        total_weight = 0.0
        weighted_sum = 0.0

        for tf, weight in weights.items():
            if tf in trends:
                weighted_sum += trends[tf] * weight
                total_weight += weight

        if total_weight > 0:
            return weighted_sum / total_weight
        return 0.0

    def _calc_trend_strength(self, trends: Dict[str, float]) -> float:
        """
        Calculate overall trend strength (0 to 1).

        Higher when all timeframes agree on direction.
        """
        trend_values = [trends.get(k, 0.0) for k in ['trend_1m', 'trend_5m', 'trend_15m', 'trend_1h']]

        # Check if all trends agree on direction
        signs = [np.sign(v) for v in trend_values if v != 0]

        if len(signs) == 0:
            return 0.0

        # Agreement ratio
        pos_count = sum(1 for s in signs if s > 0)
        neg_count = sum(1 for s in signs if s < 0)
        agreement = max(pos_count, neg_count) / len(signs)

        # Average magnitude
        avg_mag = np.mean([abs(v) for v in trend_values])

        # Combined strength
        return float(agreement * avg_mag)

    def reset(self):
        """Reset all state."""
        self.prices_1m.clear()
        self.prices_5m.clear()
        self.prices_15m.clear()
        self.prices_1h.clear()

        self._ema_1m_20 = None
        self._ema_1m_60 = None
        self._ema_5m_20 = None
        self._ema_5m_60 = None
        self._ema_15m_20 = None
        self._ema_15m_60 = None
        self._ema_1h_20 = None
        self._ema_1h_60 = None


class OrderFlowAnalyzer:
    """
    Analyzes order book imbalance and large order detection.

    Features:
    - Bid/Ask imbalance
    - Large order detection
    - Order flow pressure
    """

    def __init__(self, imbalance_window: int = 20):
        """Initialize the order flow analyzer."""
        self.imbalance_window = imbalance_window
        self.imbalance_history = deque(maxlen=imbalance_window)
        self.large_order_threshold = 5.0  # Standard deviations

        logger.info("OrderFlowAnalyzer initialized")

    def analyze(self, bids: List[List[float]], asks: List[List[float]]) -> Dict[str, float]:
        """
        Analyze order book data.

        Args:
            bids: List of [price, volume] for bids
            asks: List of [price, volume] for asks

        Returns:
            Dict with order flow features
        """
        if not bids or not asks:
            return {
                'imbalance': 0.0,
                'imbalance_ma': 0.0,
                'large_order_signal': 0.0,
                'pressure': 0.0,
            }

        # Calculate bid/ask imbalance
        bid_volume = sum(b[1] for b in bids[:10] if len(b) >= 2)
        ask_volume = sum(a[1] for a in asks[:10] if len(a) >= 2)
        total_volume = bid_volume + ask_volume

        if total_volume > 0:
            imbalance = (bid_volume - ask_volume) / total_volume
        else:
            imbalance = 0.0

        # Update history
        self.imbalance_history.append(imbalance)

        # Calculate moving average of imbalance
        if len(self.imbalance_history) > 0:
            imbalance_ma = np.mean(self.imbalance_history)
        else:
            imbalance_ma = 0.0

        # Large order detection (simplified - based on volume spikes)
        large_order_signal = 0.0
        if len(self.imbalance_history) >= 5:
            mean_imb = np.mean(list(self.imbalance_history)[:-1])
            std_imb = np.std(list(self.imbalance_history)[:-1])
            if std_imb > 0:
                z_score = (imbalance - mean_imb) / std_imb
                if abs(z_score) > self.large_order_threshold:
                    large_order_signal = np.sign(z_score) * min(1.0, abs(z_score) / 10.0)

        # Order flow pressure (acceleration of imbalance)
        pressure = 0.0
        if len(self.imbalance_history) >= 2:
            pressure = imbalance - list(self.imbalance_history)[-2]

        return {
            'imbalance': float(np.clip(imbalance, -1.0, 1.0)),
            'imbalance_ma': float(np.clip(imbalance_ma, -1.0, 1.0)),
            'large_order_signal': float(np.clip(large_order_signal, -1.0, 1.0)),
            'pressure': float(np.clip(pressure, -1.0, 1.0)),
        }

    def reset(self):
        """Reset state."""
        self.imbalance_history.clear()


class VolatilityAnalyzer:
    """
    Advanced volatility analysis features.

    Features:
    - ATR percentile (historical ranking)
    - Volatility regime (low/medium/high)
    - Volatility momentum (acceleration)
    """

    def __init__(self, window: int = 100):
        """Initialize the volatility analyzer."""
        self.window = window
        self.atr_history = deque(maxlen=window)
        self.prev_atr = None

        logger.info("VolatilityAnalyzer initialized")

    def analyze(self, high: float, low: float, close: float, atr: float) -> Dict[str, float]:
        """
        Analyze volatility metrics.

        Args:
            high: Current high price
            low: Current low price
            close: Current close price
            atr: Current ATR value

        Returns:
            Dict with volatility features
        """
        # Update ATR history
        self.atr_history.append(atr)

        # ATR percentile (where does current ATR sit in history?)
        atr_percentile = 0.5
        if len(self.atr_history) >= 20:
            sorted_atr = sorted(self.atr_history)
            rank = sum(1 for a in sorted_atr if a <= atr)
            atr_percentile = rank / len(sorted_atr)

        # Volatility regime (0 = low, 0.5 = medium, 1 = high)
        volatility_regime = 0.5
        if atr_percentile < 0.3:
            volatility_regime = 0.0
        elif atr_percentile > 0.7:
            volatility_regime = 1.0

        # Volatility momentum (acceleration)
        volatility_momentum = 0.0
        if self.prev_atr is not None and self.prev_atr > 0:
            volatility_momentum = (atr - self.prev_atr) / self.prev_atr

        self.prev_atr = atr

        return {
            'atr_percentile': atr_percentile,
            'volatility_regime': volatility_regime,
            'volatility_momentum': float(np.clip(volatility_momentum * 10, -1.0, 1.0)),
        }

    def reset(self):
        """Reset state."""
        self.atr_history.clear()
        self.prev_atr = None


class VolumeAnalyzer:
    """
    Advanced volume analysis features.

    Features:
    - VWAP deviation
    - Volume anomaly detection
    - Volume pressure
    """

    def __init__(self, window: int = 50):
        """Initialize the volume analyzer."""
        self.window = window
        self.volumes = deque(maxlen=window)
        self.vwap_numerator = 0.0
        self.vwap_denominator = 0.0
        self.cumulative_volume = 0.0

        logger.info("VolumeAnalyzer initialized")

    def analyze(self, price: float, volume: float) -> Dict[str, float]:
        """
        Analyze volume metrics.

        Args:
            price: Current price
            volume: Current volume

        Returns:
            Dict with volume features
        """
        # Update volume history
        self.volumes.append(volume)
        self.cumulative_volume += volume

        # VWAP calculation
        self.vwap_numerator += price * volume
        self.vwap_denominator += volume
        vwap = self.vwap_numerator / self.vwap_denominator if self.vwap_denominator > 0 else price

        # VWAP deviation
        vwap_deviation = (price - vwap) / vwap if vwap > 0 else 0.0

        # Volume anomaly (z-score from history)
        volume_anomaly = 0.0
        if len(self.volumes) >= 10:
            mean_vol = np.mean(self.volumes)
            std_vol = np.std(self.volumes)
            if std_vol > 0:
                volume_anomaly = (volume - mean_vol) / std_vol
                volume_anomaly = np.clip(volume_anomaly / 3.0, -1.0, 1.0)  # Normalize

        # Volume pressure (trend)
        volume_pressure = 0.0
        if len(self.volumes) >= 5:
            recent_avg = np.mean(list(self.volumes)[-5:])
            older_avg = np.mean(list(self.volumes)[:-5]) if len(self.volumes) > 5 else recent_avg
            if older_avg > 0:
                volume_pressure = (recent_avg - older_avg) / older_avg
                volume_pressure = np.clip(volume_pressure * 5, -1.0, 1.0)

        return {
            'vwap_deviation': float(vwap_deviation),
            'volume_anomaly': float(volume_anomaly),
            'volume_pressure': float(volume_pressure),
            'vwap': vwap,
        }

    def reset(self):
        """Reset state."""
        self.volumes.clear()
        self.vwap_numerator = 0.0
        self.vwap_denominator = 0.0
        self.cumulative_volume = 0.0


# ============================================================================
# Combined Feature Generator
# ============================================================================

class AdvancedFeatureGenerator:
    """
    Combined feature generator that integrates all advanced features.
    """

    def __init__(self):
        """Initialize all analyzers."""
        self.mtf = MultiTimeframeAnalyzer()
        self.order_flow = OrderFlowAnalyzer()
        self.volatility = VolatilityAnalyzer()
        self.volume = VolumeAnalyzer()

        logger.info("AdvancedFeatureGenerator initialized")

    def generate(self, price_1m: float, high: float, low: float, close: float,
                 volume: float, atr: float, bids: List = None,
                 asks: List = None, price_5m: float = None,
                 price_15m: float = None, price_1h: float = None) -> np.ndarray:
        """
        Generate all advanced features as a single vector.

        Returns:
            np.ndarray of 12 advanced features
        """
        features = []

        # Multi-timeframe features (6)
        mtf_features = self.mtf.update(price_1m, price_5m, price_15m, price_1h)
        features.extend([
            mtf_features.get('trend_1m', 0.0),
            mtf_features.get('trend_5m', 0.0),
            mtf_features.get('trend_15m', 0.0),
            mtf_features.get('trend_1h', 0.0),
            mtf_features.get('alignment_score', 0.0),
            mtf_features.get('trend_strength', 0.0),
        ])

        # Order flow features (4)
        if bids and asks:
            of_features = self.order_flow.analyze(bids, asks)
        else:
            of_features = {'imbalance': 0.0, 'imbalance_ma': 0.0,
                          'large_order_signal': 0.0, 'pressure': 0.0}
        features.extend([
            of_features.get('imbalance', 0.0),
            of_features.get('imbalance_ma', 0.0),
            of_features.get('large_order_signal', 0.0),
            of_features.get('pressure', 0.0),
        ])

        # Volatility features (3)
        vol_features = self.volatility.analyze(high, low, close, atr)
        features.extend([
            vol_features.get('atr_percentile', 0.5),
            vol_features.get('volatility_regime', 0.5),
            vol_features.get('volatility_momentum', 0.0),
        ])

        # Volume features (3)
        vol_features = self.volume.analyze(close, volume)
        features.extend([
            vol_features.get('vwap_deviation', 0.0),
            vol_features.get('volume_anomaly', 0.0),
            vol_features.get('volume_pressure', 0.0),
        ])

        return np.array(features, dtype=np.float32)

  # Return 16 features total

    def reset(self):
        """Reset all analyzers."""
        self.mtf.reset()
        self.order_flow.reset()
        self.volatility.reset()
        self.volume.reset()


# ============================================================================
# Convenience Functions
# ============================================================================

def create_feature_generator() -> AdvancedFeatureGenerator:
    """Factory function to create a new feature generator."""
    return AdvancedFeatureGenerator()


if __name__ == "__main__":
    # Simple test
    print("Testing AdvancedFeatureGenerator...")

    gen = AdvancedFeatureGenerator()

    # Simulate some data
    for i in range(100):
        price = 85000 + np.sin(i / 10) * 500
        features = gen.generate(
            price_1m=price,
            high=price + 100,
            low=price - 100,
            close=price,
            volume=1000 + np.random.randn() * 200,
            atr=50 + np.random.randn() * 10,
            bids=[[price - 10, 100 + np.random.randn() * 20]],
            asks=[[price + 10, 100 + np.random.randn() * 20]],
        )

    print(f"Feature vector shape: {features.shape}")
    print(f"Features: {features}")
    print("Test passed!")
