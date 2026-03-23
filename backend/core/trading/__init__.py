"""
Trading Module
==============

Dynamic hold time and signal filtering for trading frequency optimization.
"""

from .dynamic_hold import (
    HoldTimeConfig,
    SignalFilterConfig,
    DynamicHoldManager,
    SignalFilter,
    TradingFrequencyController,
    integrate_with_env_v13,
)

__all__ = [
    'HoldTimeConfig',
    'SignalFilterConfig',
    'DynamicHoldManager',
    'SignalFilter',
    'TradingFrequencyController',
    'integrate_with_env_v13',
]
