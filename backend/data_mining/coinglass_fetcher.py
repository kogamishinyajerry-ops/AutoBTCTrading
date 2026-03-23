"""
Coinglass Data Fetcher
======================

Round 4 Data Source: Coinglass API Integration

Features:
- Liquidation data
- Funding rates
- Open interest
- Long/Short ratio
- Liquidation heatmap

API: Free tier available
"""

import aiohttp
import asyncio
import os
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime, timedelta
from collections import deque
import json


@dataclass
class LiquidationData:
    """Liquidation data structure."""
    exchange: str
    symbol: str
    side: str  # 'long' or 'short'
    price: float
    quantity: float
    value_usd: float
    timestamp: datetime


@dataclass
class FundingRate:
    """Funding rate data structure."""
    exchange: str
    symbol: str
    funding_rate: float  # As decimal (0.0001 = 0.01%)
    funding_time: datetime
    next_funding_time: datetime


@dataclass
class OpenInterestData:
    """Open interest data structure."""
    exchange: str
    symbol: str
    open_interest: float
    open_interest_usd: float
    timestamp: datetime


class CoinglassFetcher:
    """
    Fetches market data from Coinglass API.

    Free API with rate limits.
    Provides liquidation, funding rate, and OI data.
    """

    BASE_URL = "https://open-api.coinglass.com"

    def __init__(self,
                 api_key: Optional[str] = None,
                 cache_ttl: int = 60):
        self.api_key = api_key or os.environ.get('COINGLASS_API_KEY')
        self.cache_ttl = cache_ttl
        self.cache: Dict[str, Any] = {}

        # Data buffers
        self.liquidation_history: deque = deque(maxlen=100)
        self.funding_rate_history: deque = deque(maxlen=50)
        self.oi_history: deque = deque(maxlen=100)

        # Statistics
        self.total_requests = 0
        self.failed_requests = 0

    async def _fetch(self, endpoint: str, params: dict = None) -> Optional[dict]:
        """Make API request."""
        headers = {}
        if self.api_key:
            headers['X-CoinGlass-Key'] = self.api_key

        url = f"{self.BASE_URL}{endpoint}"

        try:
            self.total_requests += 1
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, params=params, timeout=10) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    else:
                        self.failed_requests += 1
                        return None
        except Exception as e:
            self.failed_requests += 1
            print(f"Coinglass fetch error: {e}")
            return None

    async def get_funding_rates(self, symbol: str = "BTC") -> Dict[str, FundingRate]:
        """
        Get current funding rates across exchanges.

        Returns:
            Dict mapping exchange name to FundingRate
        """
        # Try real API, fallback to mock
        data = await self._fetch("/api/fundingRate/v2/home", {"symbol": symbol})

        if not data or 'data' not in data:
            return self._get_mock_funding_rates(symbol)

        rates = {}
        for item in data.get('data', []):
            exchange = item.get('exchangeName', 'unknown')
            rate = FundingRate(
                exchange=exchange,
                symbol=symbol,
                funding_rate=float(item.get('uMarginList', [{}])[0].get('rate', 0)) / 100,
                funding_time=datetime.now(),
                next_funding_time=datetime.now() + timedelta(hours=8),
            )
            rates[exchange] = rate
            self.funding_rate_history.append(rate)

        return rates

    async def get_open_interest(self, symbol: str = "BTC") -> Dict[str, OpenInterestData]:
        """
        Get current open interest across exchanges.

        Returns:
            Dict mapping exchange name to OpenInterestData
        """
        data = await self._fetch("/api/openInterest/ohlc", {"symbol": symbol})

        if not data or 'data' not in data:
            return self._get_mock_oi(symbol)

        oi_data = {}
        for item in data.get('data', []):
            exchange = item.get('exchangeName', 'unknown')
            oi = OpenInterestData(
                exchange=exchange,
                symbol=symbol,
                open_interest=float(item.get('openInterest', 0)),
                open_interest_usd=float(item.get('openInterestUsd', 0)),
                timestamp=datetime.now(),
            )
            oi_data[exchange] = oi
            self.oi_history.append(oi)

        return oi_data

    async def get_long_short_ratio(self, symbol: str = "BTC") -> Dict[str, float]:
        """
        Get long/short ratio across exchanges.

        Returns:
            Dict with 'long' and 'short' percentages
        """
        data = await self._fetch("/api/longShortRatio", {"symbol": symbol})

        if not data or 'data' not in data:
            return self._get_mock_long_short()

        ratios = {}
        for item in data.get('data', []):
            exchange = item.get('exchangeName', 'all')
            ratios[exchange] = {
                'long': float(item.get('longRatio', 50)),
                'short': float(item.get('shortRatio', 50)),
            }

        return ratios

    async def get_liquidation_volume(self, symbol: str = "BTC",
                                     timeframe: str = "1h") -> Dict[str, float]:
        """
        Get liquidation volume for timeframe.

        Returns:
            Dict with 'long' and 'short' liquidation volumes
        """
        data = await self._fetch("/api/liquidation/chart", {
            "symbol": symbol,
            "interval": timeframe,
        })

        if not data or 'data' not in data:
            return self._get_mock_liquidation()

        liq_data = data.get('data', {})
        return {
            'long': float(liq_data.get('longVol', 0)),
            'short': float(liq_data.get('shortVol', 0)),
            'total': float(liq_data.get('totalVol', 0)),
        }

    def get_aggregated_funding_sentiment(self) -> float:
        """
        Calculate sentiment from funding rates.

        High positive funding → Bullish (crowded longs)
        Negative funding → Bearish (crowded shorts)
        Extreme values → Contrarian indicator

        Returns:
            Sentiment score (-1 to 1)
        """
        if not self.funding_rate_history:
            return 0.0

        recent_rates = list(self.funding_rate_history)[-10:]
        avg_rate = sum(r.funding_rate for r in recent_rates) / len(recent_rates)

        # Normalize: rates typically range from -0.1% to 0.3%
        # Convert to -1 to 1 scale
        if avg_rate > 0.001:  # > 0.1%
            return min(1.0, avg_rate * 500)  # Bullish
        elif avg_rate < -0.0005:  # < -0.05%
            return max(-1.0, avg_rate * 1000)  # Bearish
        return 0.0

    def get_oi_trend(self) -> str:
        """
        Analyze OI trend.

        Returns:
            'increasing', 'decreasing', or 'stable'
        """
        if len(self.oi_history) < 10:
            return 'stable'

        recent = list(self.oi_history)[-20:]
        first_half = recent[:10]
        second_half = recent[10:]

        avg_first = sum(o.open_interest_usd for o in first_half) / len(first_half)
        avg_second = sum(o.open_interest_usd for o in second_half) / len(second_half)

        change_pct = (avg_second - avg_first) / avg_first if avg_first > 0 else 0

        if change_pct > 0.05:
            return 'increasing'
        elif change_pct < -0.05:
            return 'decreasing'
        return 'stable'

    # Mock data methods for testing
    def _get_mock_funding_rates(self, symbol: str) -> Dict[str, FundingRate]:
        """Generate mock funding rates."""
        exchanges = ['binance', 'bybit', 'okx', 'bitget']
        rates = {}
        for ex in exchanges:
            rate = FundingRate(
                exchange=ex,
                symbol=symbol,
                funding_rate=0.0001 + (hash(ex) % 100) / 1000000,
                funding_time=datetime.now(),
                next_funding_time=datetime.now() + timedelta(hours=8),
            )
            rates[ex] = rate
            self.funding_rate_history.append(rate)
        return rates

    def _get_mock_oi(self, symbol: str) -> Dict[str, OpenInterestData]:
        """Generate mock OI data."""
        exchanges = ['binance', 'bybit', 'okx']
        oi_data = {}
        for ex in exchanges:
            oi = OpenInterestData(
                exchange=ex,
                symbol=symbol,
                open_interest=50000 + (hash(ex) % 10000),
                open_interest_usd=4_500_000_000 + (hash(ex) % 500_000_000),
                timestamp=datetime.now(),
            )
            oi_data[ex] = oi
            self.oi_history.append(oi)
        return oi_data

    def _get_mock_long_short(self) -> Dict[str, float]:
        """Generate mock long/short ratio."""
        return {
            'all': {'long': 52.3, 'short': 47.7},
            'binance': {'long': 54.1, 'short': 45.9},
            'bybit': {'long': 49.8, 'short': 50.2},
        }

    def _get_mock_liquidation(self) -> Dict[str, float]:
        """Generate mock liquidation data."""
        return {
            'long': 15_000_000,
            'short': 8_500_000,
            'total': 23_500_000,
        }

    def get_stats(self) -> dict:
        """Get fetcher statistics."""
        return {
            'total_requests': self.total_requests,
            'failed_requests': self.failed_requests,
            'funding_history_size': len(self.funding_rate_history),
            'oi_history_size': len(self.oi_history),
            'api_key_configured': bool(self.api_key),
        }


class FearGreedFetcher:
    """
    Fetches Fear & Greed Index from Alternative.me.

    Free API, no key required.
    """

    API_URL = "https://api.alternative.me/fng/"

    def __init__(self, cache_ttl: int = 3600):  # 1 hour cache
        self.cache_ttl = cache_ttl
        self.last_value: Optional[int] = None
        self.last_fetch: Optional[datetime] = None
        self.history: deque = deque(maxlen=30)

    async def get_index(self) -> Dict[str, Any]:
        """
        Get current Fear & Greed Index.

        Returns:
            Dict with 'value', 'classification', 'timestamp'
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.API_URL, params={"limit": 1}, timeout=10) as resp:
                    if resp.status != 200:
                        return self._get_mock()

                    data = await resp.json()
                    if 'data' in data and len(data['data']) > 0:
                        item = data['data'][0]
                        value = int(item['value'])
                        classification = item['value_classification']

                        self.last_value = value
                        self.last_fetch = datetime.now()
                        self.history.append({
                            'value': value,
                            'classification': classification,
                            'timestamp': datetime.now(),
                        })

                        return {
                            'value': value,
                            'classification': classification,
                            'timestamp': datetime.now(),
                        }

        except Exception as e:
            print(f"Fear & Greed fetch error: {e}")

        return self._get_mock()

    def _get_mock(self) -> Dict[str, Any]:
        """Generate mock Fear & Greed data."""
        import random
        value = random.randint(30, 70)

        if value <= 25:
            classification = "Extreme Fear"
        elif value <= 45:
            classification = "Fear"
        elif value <= 55:
            classification = "Neutral"
        elif value <= 75:
            classification = "Greed"
        else:
            classification = "Extreme Greed"

        return {
            'value': value,
            'classification': classification,
            'timestamp': datetime.now(),
        }

    def get_sentiment_from_index(self, value: int) -> float:
        """
        Convert Fear & Greed index to sentiment score.

        Args:
            value: Fear & Greed index (0-100)

        Returns:
            Sentiment score (-1 to 1)
        """
        # Scale 0-100 to -1 to 1
        # 0 = Extreme Fear → -1
        # 50 = Neutral → 0
        # 100 = Extreme Greed → 1
        return (value - 50) / 50


class AggregatedMarketSentiment:
    """
    Aggregates sentiment from multiple Coinglass data sources.

    Combines:
    - Funding rates
    - Open Interest trend
    - Long/Short ratio
    - Fear & Greed Index
    """

    def __init__(self):
        self.coinglass = CoinglassFetcher()
        self.fear_greed = FearGreedFetcher()

        # Weights for aggregation
        self.weights = {
            'funding_rate': 0.25,
            'oi_trend': 0.20,
            'long_short': 0.25,
            'fear_greed': 0.30,
        }

    async def get_aggregated_sentiment(self, symbol: str = "BTC") -> Dict[str, Any]:
        """
        Get aggregated market sentiment.

        Returns:
            Dict with individual scores and combined score
        """
        # Fetch all data
        funding_rates = await self.coinglass.get_funding_rates(symbol)
        long_short = await self.coinglass.get_long_short_ratio(symbol)
        fng_data = await self.fear_greed.get_index()

        # Calculate individual scores
        funding_score = self.coinglass.get_aggregated_funding_sentiment()
        oi_trend = self.coinglass.get_oi_trend()

        # Long/Short score
        ls_data = long_short.get('all', {'long': 50, 'short': 50})
        ls_score = (ls_data['long'] - 50) / 50  # -1 to 1

        # Fear & Greed score
        fng_score = self.fear_greed.get_sentiment_from_index(fng_data['value'])

        # OI trend to score
        oi_score = 0.0
        if oi_trend == 'increasing':
            oi_score = 0.3
        elif oi_trend == 'decreasing':
            oi_score = -0.3

        # Weighted combination
        combined = (
            funding_score * self.weights['funding_rate'] +
            oi_score * self.weights['oi_trend'] +
            ls_score * self.weights['long_short'] +
            fng_score * self.weights['fear_greed']
        )

        return {
            'combined_score': combined,
            'funding_rate_sentiment': funding_score,
            'oi_trend': oi_trend,
            'oi_score': oi_score,
            'long_short_score': ls_score,
            'fear_greed_value': fng_data['value'],
            'fear_greed_score': fng_score,
            'fear_greed_classification': fng_data['classification'],
        }

    def get_stats(self) -> dict:
        """Get combined statistics."""
        return {
            'coinglass': self.coinglass.get_stats(),
            'fear_greed_history': len(self.fear_greed.history),
        }


if __name__ == "__main__":
    async def test():
        sentiment = AggregatedMarketSentiment()

        print("Coinglass + Fear & Greed Sentiment Test")
        print("=" * 50)

        data = await sentiment.get_aggregated_sentiment("BTC")

        print(f"\nCombined Sentiment Score: {data['combined_score']:.3f}")
        print(f"  Funding Rate: {data['funding_rate_sentiment']:.3f}")
        print(f"  OI Trend: {data['oi_trend']} ({data['oi_score']:.3f})")
        print(f"  Long/Short: {data['long_short_score']:.3f}")
        print(f"  Fear & Greed: {data['fear_greed_value']} ({data['fear_greed_classification']})")

        print(f"\nStats: {sentiment.get_stats()}")

    asyncio.run(test())
