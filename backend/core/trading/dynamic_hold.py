"""
Dynamic Hold Time & Signal Filtering Module
============================================

Round 3 Optimization: Trading Frequency Control

Features:
- Dynamic hold time based on volatility regime
- Signal confidence filtering
- Trend strength validation
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass
from collections import deque


@dataclass
class HoldTimeConfig:
    """Configuration for dynamic hold time calculation."""
    base_hold_steps: int = 3
    high_vol_multiplier: float = 3.0
    medium_vol_multiplier: float = 2.0
    low_vol_threshold: float = 0.01  # 1% ATR/Price
    high_vol_threshold: float = 0.02  # 2% ATR/Price
    min_hold: int = 2
    max_hold: int = 20


@dataclass
class SignalFilterConfig:
    """Configuration for signal filtering."""
    min_confidence: float = 0.3
    min_trend_strength: float = 0.2
    rsi_overbought: float = 75.0
    rsi_oversold: float = 25.0
    require_mtf_alignment: bool = True


class DynamicHoldManager:
    """
    Manages dynamic hold time based on market conditions.

    High volatility → Longer hold times (ride the trend)
    Low volatility → Shorter hold times (quick scalps)
    """

    def __init__(self, config: Optional[HoldTimeConfig] = None):
        self.config = config or HoldTimeConfig()
        self.atr_history = deque(maxlen=100)
        self.current_hold_time = self.config.base_hold_steps
        self.steps_in_position = 0

    def update_atr(self, atr: float, price: float) -> None:
        """Update ATR history and recalculate hold time."""
        if price > 0:
            normalized_atr = atr / price
            self.atr_history.append(normalized_atr)

    def calc_dynamic_hold_time(self, volatility: Optional[float] = None) -> int:
        """
        Calculate dynamic hold time based on current volatility.

        Args:
            volatility: Current ATR as % of price (0.01 = 1%)
                       If None, uses average of recent history

        Returns:
            Recommended hold time in steps
        """
        if volatility is None:
            if len(self.atr_history) > 0:
                volatility = np.mean(list(self.atr_history)[-20:])
            else:
                volatility = 0.01  # Default to medium

        # High volatility: hold longer to ride the trend
        if volatility > self.config.high_vol_threshold:
            hold = int(self.config.base_hold_steps * self.config.high_vol_multiplier)
        # Medium volatility: moderate hold
        elif volatility > self.config.low_vol_threshold:
            hold = int(self.config.base_hold_steps * self.config.medium_vol_multiplier)
        # Low volatility: quick scalp
        else:
            hold = self.config.base_hold_steps

        # Clamp to bounds
        hold = max(self.config.min_hold, min(hold, self.config.max_hold))
        self.current_hold_time = hold
        return hold

    def get_volatility_regime(self) -> str:
        """Get current volatility regime classification."""
        if len(self.atr_history) < 10:
            return "unknown"

        recent_vol = np.mean(list(self.atr_history)[-20:])

        if recent_vol > self.config.high_vol_threshold:
            return "high"
        elif recent_vol > self.config.low_vol_threshold:
            return "medium"
        else:
            return "low"

    def should_exit_early(self, unrealized_pnl_pct: float,
                          max_unrealized_pct: float,
                          trailing_stop_triggered: bool) -> bool:
        """
        Determine if position should exit early based on PnL dynamics.

        Args:
            unrealized_pnl_pct: Current unrealized P&L as %
            max_unrealized_pct: Maximum unrealized P&L reached
            trailing_stop_triggered: Whether trailing stop was hit

        Returns:
            True if should exit early
        """
        # Trailing stop always triggers exit
        if trailing_stop_triggered:
            return True

        # Quick profit taking in low volatility
        if self.get_volatility_regime() == "low":
            if unrealized_pnl_pct > 0.005:  # 0.5% profit
                return True

        return False


class SignalFilter:
    """
    Filters trading signals based on confidence and market conditions.

    Prevents overtrading by requiring minimum signal quality.
    """

    def __init__(self, config: Optional[SignalFilterConfig] = None):
        self.config = config or SignalFilterConfig()
        self.signal_history = deque(maxlen=50)

    def should_enter_trade(self,
                          signal_strength: float,
                          trend_alignment: float,
                          rsi: Optional[float] = None,
                          volume_ratio: Optional[float] = None) -> Tuple[bool, float]:
        """
        Determine if trade should be entered based on signal quality.

        Args:
            signal_strength: Primary signal strength (-1 to 1)
            trend_alignment: Multi-timeframe trend alignment (-1 to 1)
            rsi: Current RSI value (0-100)
            volume_ratio: Volume relative to average

        Returns:
            (should_enter, confidence_score)
        """
        confidence = abs(signal_strength)

        # Check minimum confidence
        if confidence < self.config.min_confidence:
            return False, 0.0

        # Check trend alignment
        if self.config.require_mtf_alignment:
            if np.sign(signal_strength) != np.sign(trend_alignment):
                # Signal against trend - reduce confidence
                confidence *= 0.5
            elif abs(trend_alignment) > self.config.min_trend_strength:
                # Signal with strong trend - boost confidence
                confidence *= 1.3

        # RSI filtering
        if rsi is not None:
            if rsi > self.config.rsi_overbought and signal_strength > 0:
                # Buying in overbought - reduce confidence
                confidence *= 0.6
            elif rsi < self.config.rsi_oversold and signal_strength < 0:
                # Selling in oversold - reduce confidence
                confidence *= 0.6

        # Volume confirmation
        if volume_ratio is not None and volume_ratio < 0.7:
            # Low volume - reduce confidence
            confidence *= 0.7

        # Clamp confidence
        confidence = min(1.0, confidence)

        # Record signal
        self.signal_history.append({
            'strength': signal_strength,
            'confidence': confidence,
            'passed': confidence >= self.config.min_confidence
        })

        return confidence >= self.config.min_confidence, confidence

    def get_signal_quality_score(self) -> float:
        """Get average quality of recent signals."""
        if len(self.signal_history) == 0:
            return 0.0

        passed = sum(1 for s in self.signal_history if s['passed'])
        return passed / len(self.signal_history)

    def adjust_position_size(self,
                            base_size: float,
                            confidence: float,
                            volatility_regime: str) -> float:
        """
        Adjust position size based on signal confidence and volatility.

        Args:
            base_size: Base position size (0-1)
            confidence: Signal confidence score
            volatility_regime: Current volatility regime

        Returns:
            Adjusted position size
        """
        # Scale by confidence
        size = base_size * confidence

        # Reduce in high volatility
        if volatility_regime == "high":
            size *= 0.7
        elif volatility_regime == "low":
            size *= 0.9

        return min(1.0, max(0.1, size))


class TradingFrequencyController:
    """
    Main controller for managing trading frequency.

    Combines dynamic hold time and signal filtering.
    """

    def __init__(self,
                 hold_config: Optional[HoldTimeConfig] = None,
                 filter_config: Optional[SignalFilterConfig] = None):
        self.hold_manager = DynamicHoldManager(hold_config)
        self.signal_filter = SignalFilter(filter_config)

        # Statistics
        self.total_signals = 0
        self.filtered_signals = 0
        self.trades_taken = 0

    def process_signal(self,
                      signal_strength: float,
                      atr: float,
                      price: float,
                      trend_alignment: float = 0.0,
                      rsi: Optional[float] = None,
                      volume_ratio: Optional[float] = None) -> Tuple[bool, int, float]:
        """
        Process incoming signal and decide whether to trade.

        Args:
            signal_strength: Primary signal (-1 to 1)
            atr: Current ATR value
            price: Current price
            trend_alignment: MTF trend alignment (-1 to 1)
            rsi: RSI value
            volume_ratio: Volume vs average

        Returns:
            (should_trade, recommended_hold_time, position_size_multiplier)
        """
        self.total_signals += 1

        # Update volatility
        self.hold_manager.update_atr(atr, price)

        # Check signal quality
        should_enter, confidence = self.signal_filter.should_enter_trade(
            signal_strength=signal_strength,
            trend_alignment=trend_alignment,
            rsi=rsi,
            volume_ratio=volume_ratio
        )

        if not should_enter:
            self.filtered_signals += 1
            return False, 0, 0.0

        # Calculate dynamic hold time
        volatility = atr / price if price > 0 else 0.01
        hold_time = self.hold_manager.calc_dynamic_hold_time(volatility)

        # Adjust position size
        vol_regime = self.hold_manager.get_volatility_regime()
        size_mult = self.signal_filter.adjust_position_size(
            base_size=1.0,
            confidence=confidence,
            volatility_regime=vol_regime
        )

        self.trades_taken += 1
        return True, hold_time, size_mult

    def get_stats(self) -> dict:
        """Get trading frequency statistics."""
        return {
            'total_signals': self.total_signals,
            'filtered_signals': self.filtered_signals,
            'trades_taken': self.trades_taken,
            'filter_rate': self.filtered_signals / max(1, self.total_signals),
            'avg_hold_time': self.hold_manager.current_hold_time,
            'signal_quality': self.signal_filter.get_signal_quality_score(),
            'volatility_regime': self.hold_manager.get_volatility_regime(),
        }

    def reset(self) -> None:
        """Reset controller state."""
        self.hold_manager = DynamicHoldManager()
        self.signal_filter = SignalFilter()
        self.total_signals = 0
        self.filtered_signals = 0
        self.trades_taken = 0


# Integration helper for V13 environment
def integrate_with_env_v13(env) -> TradingFrequencyController:
    """
    Create and configure a TradingFrequencyController for V13 environment.

    Usage:
        controller = integrate_with_env_v13(env)
        should_trade, hold_time, size_mult = controller.process_signal(...)
    """
    # Use Round 1 optimal parameters
    hold_config = HoldTimeConfig(
        base_hold_steps=4,  # From Round 1: min_hold_steps=4
        high_vol_multiplier=2.5,
        medium_vol_multiplier=1.5,
        low_vol_threshold=0.008,
        high_vol_threshold=0.018,
    )

    filter_config = SignalFilterConfig(
        min_confidence=0.25,
        min_trend_strength=0.15,
        require_mtf_alignment=True,
    )

    return TradingFrequencyController(hold_config, filter_config)


if __name__ == "__main__":
    # Quick test
    controller = TradingFrequencyController()

    # Simulate signals
    test_signals = [
        (0.8, 0.01, 85000, 0.6, 50, 1.2),   # Strong signal, aligned trend
        (0.2, 0.008, 85000, 0.1, 70, 0.5),  # Weak signal
        (-0.7, 0.025, 84000, -0.5, 30, 1.5), # Strong short, high vol
    ]

    print("Trading Frequency Controller Test")
    print("=" * 50)

    for i, (sig, atr, price, trend, rsi, vol) in enumerate(test_signals):
        should_trade, hold, size = controller.process_signal(
            signal_strength=sig,
            atr=atr,
            price=price,
            trend_alignment=trend,
            rsi=rsi,
            volume_ratio=vol
        )
        print(f"\nSignal {i+1}: strength={sig:.2f}, trend={trend:.2f}")
        print(f"  Should Trade: {should_trade}")
        print(f"  Hold Time: {hold} steps")
        print(f"  Size Multiplier: {size:.2f}")

    print("\n" + "=" * 50)
    print("Statistics:", controller.get_stats())
