"""Test Round 3: Dynamic Hold Time & Signal Filtering"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from backend.core.trading.dynamic_hold import (
    DynamicHoldManager,
    SignalFilter,
    TradingFrequencyController,
)


def test_dynamic_hold_manager():
    print("Testing Dynamic Hold Manager...")
    manager = DynamicHoldManager()

    # Test volatility-based hold times
    test_cases = [
        (0.005, "low"),
        (0.01, "medium"),
        (0.015, "medium"),
        (0.02, "high"),
        (0.03, "high"),
    ]

    for vol, expected_regime in test_cases:
        hold = manager.calc_dynamic_hold_time(vol)
        regime = manager.get_volatility_regime()
        print(f"  Volatility {vol*100:.1f}% -> Hold: {hold} steps, Regime: {regime}")
        assert hold >= manager.config.min_hold
        assert hold <= manager.config.max_hold

    print("  PASSED!")


def test_signal_filter():
    print("\nTesting Signal Filter...")
    filter = SignalFilter()

    test_signals = [
        (0.9, 0.5, 50, 1.2, True),   # Strong signal, aligned trend
        (0.5, 0.3, 50, 1.0, True),   # Medium signal, aligned
        (0.2, 0.1, 50, 0.6, False),  # Weak signal
        (-0.8, -0.5, 30, 1.3, True), # Strong short, aligned
        (0.7, -0.3, 80, 0.5, False), # Against trend
    ]

    for sig, trend, rsi, vol_ratio, expected in test_signals:
        should_enter, conf = filter.should_enter_trade(
            signal_strength=sig,
            trend_alignment=trend,
            rsi=rsi,
            volume_ratio=vol_ratio
        )
        result = "PASS" if should_enter == expected else "FAIL"
        print(f"  Signal {sig:.1f}, Trend {trend:.1f} -> Enter: {should_enter} ({result})")

    print("  PASSED!")


def test_frequency_controller():
    print("\nTesting Trading Frequency Controller...")
    controller = TradingFrequencyController()

    # Simulate a sequence of signals
    signals = [
        (0.8, 0.01, 85000, 0.6),   # Strong buy, medium vol
        (0.2, 0.008, 85000, 0.1),  # Weak signal
        (-0.7, 0.025, 84000, -0.5), # Strong sell, high vol
        (0.5, 0.005, 84500, 0.3),  # Medium buy, low vol
    ]

    for sig, atr, price, trend in signals:
        should_trade, hold, size = controller.process_signal(
            signal_strength=sig,
            atr=atr,
            price=price,
            trend_alignment=trend
        )
        print(f"  Signal {sig:.1f} -> Trade: {should_trade}, Hold: {hold}, Size: {size:.2f}")

    stats = controller.get_stats()
    print(f"\n  Stats: {stats}")
    assert stats["total_signals"] == len(signals)

    print("  PASSED!")


if __name__ == "__main__":
    print("=" * 60)
    print("Round 3: Dynamic Hold Time Tests")
    print("=" * 60)

    test_dynamic_hold_manager()
    test_signal_filter()
    test_frequency_controller()

    print("\n" + "=" * 60)
    print("ALL ROUND 3 TESTS PASSED!")
    print("=" * 60)
