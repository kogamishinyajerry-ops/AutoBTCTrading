"""
Advanced Feature Engineering Module
==================================

Provides multi-timeframe analysis, order flow, volatility, and volume features.

Usage:
    from backend.core.features import AdvancedFeatureGenerator

    generator = AdvancedFeatureGenerator()
    features = generator.generate(price_1m, high, low, close, volume, atr, bids, asks)
"""

from .multi_timeframe import (
    MultiTimeframeAnalyzer,
    OrderFlowAnalyzer,
    VolatilityAnalyzer,
    VolumeAnalyzer,
    AdvancedFeatureGenerator,
)

__all__ = [
    'MultiTimeframeAnalyzer',
    'OrderFlowAnalyzer',
    'VolatilityAnalyzer',
    'VolumeAnalyzer',
    'AdvancedFeatureGenerator',
]


def create_feature_generator() -> AdvancedFeatureGenerator:
    """Factory function to create a new feature generator."""
    return AdvancedFeatureGenerator()
