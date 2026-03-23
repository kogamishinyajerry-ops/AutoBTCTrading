"""Test Round 4: Data Source Integration"""
import sys
import os
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.data_mining.crypto_panic_fetcher import CryptoPanicFetcher, NewsItem
from backend.data_mining.coinglass_fetcher import (
    CoinglassFetcher,
    FearGreedFetcher,
    AggregatedMarketSentiment,
)


async def test_crypto_panic():
    print("Testing CryptoPanic Fetcher...")
    fetcher = CryptoPanicFetcher()  # No API key, uses mock

    news = await fetcher.fetch_news(limit=5)
    print(f"  Fetched {len(news)} news items:")
    for item in news:
        print(f"    [{item.sentiment}] {item.title}")

    score = fetcher.get_sentiment_score(news)
    print(f"  Sentiment Score: {score:.3f}")

    headlines = fetcher.get_recent_headlines(3)
    print(f"  Recent Headlines: {headlines}")

    stats = fetcher.get_stats()
    print(f"  Stats: {stats}")

    await fetcher.close()
    print("  PASSED!")


async def test_coinglass():
    print("\nTesting Coinglass Fetcher...")
    fetcher = CoinglassFetcher()  # No API key, uses mock

    # Test funding rates
    funding = await fetcher.get_funding_rates("BTC")
    print(f"  Funding rates from {len(funding)} exchanges:")
    for ex, rate in list(funding.items())[:3]:
        print(f"    {ex}: {rate.funding_rate*100:.4f}%")

    # Test long/short ratio
    ls = await fetcher.get_long_short_ratio("BTC")
    print(f"  Long/Short: {ls}")

    # Test liquidation
    liq = await fetcher.get_liquidation_volume("BTC")
    print(f"  Liquidation: Long ${liq['long']/1e6:.1f}M, Short {liq['short']/1e6:.1f}M")

    # Test aggregated sentiment
    sentiment = fetcher.get_aggregated_funding_sentiment()
    print(f"  Funding Sentiment: {sentiment:.3f}")

    print("  PASSED!")


async def test_fear_greed():
    print("\nTesting Fear & Greed Index...")
    fetcher = FearGreedFetcher()

    data = await fetcher.get_index()
    print(f"  Value: {data['value']} ({data['classification']})")

    score = fetcher.get_sentiment_from_index(data['value'])
    print(f"  Sentiment Score: {score:.2f}")

    print("  PASSED!")


async def test_aggregated_sentiment():
    print("\nTesting Aggregated Market Sentiment...")
    sentiment = AggregatedMarketSentiment()

    data = await sentiment.get_aggregated_sentiment("BTC")
    print(f"  Combined Score: {data['combined_score']:.3f}")
    print(f"  Funding: {data['funding_rate_sentiment']:.3f}")
    print(f"  OI Trend: {data['oi_trend']}")
    print(f"  Long/Short: {data['long_short_score']:.3f}")
    print(f"  Fear & Greed: {data['fear_greed_value']} ({data['fear_greed_classification']})")

    stats = sentiment.get_stats()
    print(f"  Stats: {stats}")

    print("  PASSED!")


async def main():
    print("=" * 60)
    print("Round 4: Data Source Integration Tests")
    print("=" * 60)

    await test_crypto_panic()
    await test_coinglass()
    await test_fear_greed()
    await test_aggregated_sentiment()

    print("\n" + "=" * 60)
    print("ALL ROUND 4 TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
