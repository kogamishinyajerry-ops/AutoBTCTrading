"""
Data Mining Module
==================

External data source integrations for enhanced trading signals.
"""

from .crypto_panic_fetcher import (
    NewsItem,
    CryptoPanicFetcher,
    CryptoPanicFetcherSync,
)

from .coinglass_fetcher import (
    LiquidationData,
    FundingRate,
    OpenInterestData,
    CoinglassFetcher,
    FearGreedFetcher,
    AggregatedMarketSentiment,
)

__all__ = [
    'NewsItem',
    'CryptoPanicFetcher',
    'CryptoPanicFetcherSync',
    'LiquidationData',
    'FundingRate',
    'OpenInterestData',
    'CoinglassFetcher',
    'FearGreedFetcher',
    'AggregatedMarketSentiment',
]
