"""
CryptoPanic News Aggregator Fetcher
===================================

Round 4 Data Source: CryptoPanic API Integration

Features:
- Real-time crypto news aggregation
- Sentiment scoring
- Trending topics detection
- Currency filtering (BTC-focused)

API Documentation: https://cryptopanic.com/developers/api/
"""

import aiohttp
import asyncio
import os
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
from collections import deque
import json


@dataclass
class NewsItem:
    """Represents a single news item from CryptoPanic."""
    id: int
    title: str
    url: str
    source: str
    published_at: datetime
    currency: Optional[str] = None
    sentiment: Optional[str] = None  # 'positive', 'negative', 'neutral'
    votes: int = 0

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'title': self.title,
            'url': self.url,
            'source': self.source,
            'published_at': self.published_at.isoformat(),
            'currency': self.currency,
            'sentiment': self.sentiment,
            'votes': self.votes,
        }


class CryptoPanicFetcher:
    """
    Fetches cryptocurrency news from CryptoPanic API.

    Rate Limits:
    - Free: 10 requests/hour
    - Pro ($49/mo): Unlimited

    Note: Requires API key from https://cryptopanic.com/developers/api/
    """

    BASE_URL = "https://cryptopanic.com/api/v1"

    def __init__(self,
                 api_key: Optional[str] = None,
                 cache_ttl: int = 300,  # 5 minutes
                 max_cache_size: int = 100):
        self.api_key = api_key or os.environ.get('CRYPTOPANIC_API_KEY')
        self.cache_ttl = cache_ttl
        self.news_cache: deque = deque(maxlen=max_cache_size)
        self.last_fetch_time: Optional[datetime] = None
        self.session: Optional[aiohttp.ClientSession] = None

        # Statistics
        self.total_requests = 0
        self.failed_requests = 0

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30)
            )
        return self.session

    async def close(self) -> None:
        """Close the HTTP session."""
        if self.session and not self.session.closed:
            await self.session.close()

    async def fetch_news(self,
                        currency: str = "BTC",
                        filter_kind: str = "rising",
                        limit: int = 20) -> List[NewsItem]:
        """
        Fetch latest news from CryptoPanic.

        Args:
            currency: Filter by currency (BTC, ETH, etc.)
            filter_kind: 'rising', 'hot', 'bullish', 'bearish', 'important'
            limit: Number of items to fetch (max 50)

        Returns:
            List of NewsItem objects
        """
        if not self.api_key:
            # Return mock data if no API key
            return self._get_mock_news(limit)

        session = await self._get_session()

        params = {
            'auth_token': self.api_key,
            'currencies': currency,
            'kind': filter_kind,
            'public': 'true',
        }

        url = f"{self.BASE_URL}/posts/"

        try:
            self.total_requests += 1
            async with session.get(url, params=params) as response:
                if response.status != 200:
                    self.failed_requests += 1
                    return []

                data = await response.json()
                self.last_fetch_time = datetime.now()

                news_items = []
                for item in data.get('results', [])[:limit]:
                    news = NewsItem(
                        id=item.get('id', 0),
                        title=item.get('title', ''),
                        url=item.get('url', ''),
                        source=item.get('domain', 'unknown'),
                        published_at=datetime.fromisoformat(
                            item.get('published_at', datetime.now().isoformat()).replace('Z', '+00:00')
                        ),
                        currency=currency,
                        sentiment=self._extract_sentiment(item),
                        votes=item.get('votes', {}).get('positive', 0) - item.get('votes', {}).get('negative', 0),
                    )
                    news_items.append(news)
                    self.news_cache.append(news)

                return news_items

        except Exception as e:
            self.failed_requests += 1
            print(f"CryptoPanic fetch error: {e}")
            return []

    def _extract_sentiment(self, item: dict) -> str:
        """Extract sentiment from news item."""
        # Check if item has explicit sentiment
        if 'kind' in item:
            if item['kind'] == 'bullish':
                return 'positive'
            elif item['kind'] == 'bearish':
                return 'negative'

        # Analyze title for keywords
        title_lower = item.get('title', '').lower()
        positive_words = ['surge', 'rally', 'gain', 'bull', 'rise', 'high', 'record', 'breakout']
        negative_words = ['crash', 'drop', 'fall', 'bear', 'low', 'loss', 'dump', 'sell']

        pos_count = sum(1 for w in positive_words if w in title_lower)
        neg_count = sum(1 for w in negative_words if w in title_lower)

        if pos_count > neg_count:
            return 'positive'
        elif neg_count > pos_count:
            return 'negative'
        return 'neutral'

    async def fetch_trending(self, limit: int = 10) -> List[NewsItem]:
        """Fetch trending/hot news."""
        return await self.fetch_news(filter_kind="hot", limit=limit)

    async def fetch_bullish(self, limit: int = 10) -> List[NewsItem]:
        """Fetch bullish sentiment news."""
        return await self.fetch_news(filter_kind="bullish", limit=limit)

    async def fetch_bearish(self, limit: int = 10) -> List[NewsItem]:
        """Fetch bearish sentiment news."""
        return await self.fetch_news(filter_kind="bearish", limit=limit)

    def get_sentiment_score(self, news_items: List[NewsItem]) -> float:
        """
        Calculate overall sentiment score from news items.

        Returns:
            Score from -1 (very bearish) to 1 (very bullish)
        """
        if not news_items:
            return 0.0

        scores = []
        for item in news_items:
            if item.sentiment == 'positive':
                scores.append(1.0)
            elif item.sentiment == 'negative':
                scores.append(-1.0)
            else:
                scores.append(0.0)

            # Weight by votes
            if item.votes > 0:
                scores[-1] *= min(2.0, 1 + item.votes / 10)
            elif item.votes < 0:
                scores[-1] *= min(2.0, 1 + abs(item.votes) / 10)

        return sum(scores) / len(scores) if scores else 0.0

    def get_recent_headlines(self, limit: int = 5) -> List[str]:
        """Get recent news headlines from cache."""
        return [item.title for item in list(self.news_cache)[-limit:]]

    def _get_mock_news(self, limit: int) -> List[NewsItem]:
        """Generate mock news for testing without API key."""
        mock_data = [
            {"title": "Bitcoin surges past key resistance level", "sentiment": "positive"},
            {"title": "Institutional investors increase BTC holdings", "sentiment": "positive"},
            {"title": "Market analysis: BTC consolidation phase", "sentiment": "neutral"},
            {"title": "Whale alert: Large BTC transfer detected", "sentiment": "neutral"},
            {"title": "Fed policy impact on crypto markets", "sentiment": "neutral"},
        ]

        news_items = []
        for i, data in enumerate(mock_data[:limit]):
            news = NewsItem(
                id=i,
                title=data['title'],
                url=f"https://example.com/news/{i}",
                source="mock_source",
                published_at=datetime.now() - timedelta(minutes=i*5),
                currency="BTC",
                sentiment=data['sentiment'],
                votes=i,
            )
            news_items.append(news)

        return news_items

    def get_stats(self) -> dict:
        """Get fetcher statistics."""
        return {
            'total_requests': self.total_requests,
            'failed_requests': self.failed_requests,
            'cache_size': len(self.news_cache),
            'last_fetch': self.last_fetch_time.isoformat() if self.last_fetch_time else None,
            'api_key_configured': bool(self.api_key),
        }


# Synchronous wrapper for non-async code
class CryptoPanicFetcherSync:
    """Synchronous wrapper for CryptoPanicFetcher."""

    def __init__(self, api_key: Optional[str] = None):
        self._async_fetcher = CryptoPanicFetcher(api_key)

    def fetch_news(self, currency: str = "BTC", limit: int = 20) -> List[NewsItem]:
        """Fetch news synchronously."""
        return asyncio.run(self._async_fetcher.fetch_news(currency=currency, limit=limit))

    def get_sentiment_score(self, news_items: List[NewsItem]) -> float:
        return self._async_fetcher.get_sentiment_score(news_items)

    def get_stats(self) -> dict:
        return self._async_fetcher.get_stats()


if __name__ == "__main__":
    # Test the fetcher
    async def test():
        fetcher = CryptoPanicFetcher()  # Will use mock data

        print("CryptoPanic Fetcher Test")
        print("=" * 50)

        news = await fetcher.fetch_news(limit=5)
        print(f"\nFetched {len(news)} news items:")

        for item in news:
            print(f"  [{item.sentiment.upper()}] {item.title}")

        score = fetcher.get_sentiment_score(news)
        print(f"\nOverall Sentiment Score: {score:.2f}")
        print(f"Stats: {fetcher.get_stats()}")

        await fetcher.close()

    asyncio.run(test())
