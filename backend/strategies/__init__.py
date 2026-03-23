"""
Strategies Package - Freqtrade-style Trading Strategies

This package contains trading strategy implementations compatible with the IStrategy interface.
Strategies support hot-reload, independent backtesting, and parameter tuning.

Available Strategies:
- SniperV12Strategy: Wrapper for the V12 PPO Sniper model
"""

from backend.strategies.base_strategy import (
    IStrategy,
    StrategyConfig,
    SignalType,
    ExitReason,
    TimeFrame,
    TradeSignal,
    IndicatorSet,
    IndicatorHelper,
    register_strategy,
    create_strategy,
    list_strategies,
)

from backend.strategies.sniper_v12 import (
    SniperV12Strategy,
    SniperV12Config,
    create_sniper_v12_strategy,
)

from backend.strategies.hot_reload import (
    HotReloadManager,
    FileWatcherHotReload,
    ReloadConfig,
    ReloadEvent,
    create_hot_reload_manager,
)

__all__ = [
    # Base Strategy
    "IStrategy",
    "StrategyConfig",
    "SignalType",
    "ExitReason",
    "TimeFrame",
    "TradeSignal",
    "IndicatorSet",
    "IndicatorHelper",
    "register_strategy",
    "create_strategy",
    "list_strategies",
    # Sniper V12
    "SniperV12Strategy",
    "SniperV12Config",
    "create_sniper_v12_strategy",
    # Hot Reload
    "HotReloadManager",
    "FileWatcherHotReload",
    "ReloadConfig",
    "ReloadEvent",
    "create_hot_reload_manager",
]
