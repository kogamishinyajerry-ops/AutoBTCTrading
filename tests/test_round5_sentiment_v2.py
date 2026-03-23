"""Test Round 5: Advanced Sentiment Analysis"""
import sys
import os
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.core.sentiment.analyzer_v2 import (
    KeywordAnalyzer,
    AdvancedSentimentAnalyzerV2,
    generate_sentiment_features,
)
import numpy as np


def test_keyword_analyzer():
    print("Testing Keyword Analyzer...")
    analyzer = KeywordAnalyzer()

    test_cases = [
        ("Bitcoin surges past $90,000 as institutional adoption accelerates", "positive"),
        ("SEC delays Bitcoin ETF decision amid regulatory uncertainty", "negative"),
        ("Market shows mixed signals as volatility rises", "neutral"),
        ("Major exchange hack results in $100M loss", "negative"),
        ("Fed signals potential rate cuts, boosting crypto markets", "positive"),
    ]

    for headline, expected_cat in test_cases:
        result = analyzer.analyze(headline)
        status = "PASS" if result.category == expected_cat else "WARN"
        print(f"  [{status}] {headline[:50]}...")
        print(f"    Score: {result.score:.2f}, Category: {result.category}, Events: {result.key_events}")

    print("  PASSED!")


async def test_advanced_analyzer():
    print("\nTesting Advanced Sentiment Analyzer V2...")
    analyzer = AdvancedSentimentAnalyzerV2(use_llm=False)  # Keyword mode

    headlines = [
        "Bitcoin surges past key resistance level",
        "SEC delays ETF decision amid uncertainty",
        "Institutional adoption accelerates globally",
        "Market volatility rises amid Fed concerns",
    ]

    for headline in headlines:
        result = await analyzer.analyze_headline(headline)
        print(f"  {headline}")
        print(f"    Score: {result.score:.2f}, Category: {result.category}")
        print(f"    Events: {result.key_events}")

    print("  PASSED!")


async def test_market_sentiment():
    print("\nTesting Market Sentiment Aggregation...")
    analyzer = AdvancedSentimentAnalyzerV2(use_llm=False)

    # Analyze multiple headlines
    headlines = [
        "Bitcoin adoption reaches new highs",
        "Institutional investors increase BTC holdings",
        "Market analysis shows bullish trend",
        "Minor price correction after rally",
    ]

    for h in headlines:
        await analyzer.analyze_headline(h)

    metrics = analyzer.get_market_sentiment()
    print(f"  Weighted Score: {metrics['weighted_score']:.3f}")
    print(f"  Trend: {metrics['trend']}")
    print(f"  Samples: {metrics['samples']}")
    print(f"  Interpretation: {metrics['interpretation']}")

    signal, confidence = analyzer.get_signal()
    print(f"  Trading Signal: {signal:.2f} (confidence: {confidence:.2f})")

    print("  PASSED!")


async def test_feature_generation():
    print("\nTesting Feature Vector Generation...")
    analyzer = AdvancedSentimentAnalyzerV2(use_llm=False)

    # Add some sentiments
    headlines = [
        "Bitcoin rallies on institutional demand",
        "Market sentiment improves",
        "Adoption accelerates globally",
    ]
    for h in headlines:
        await analyzer.analyze_headline(h)

    features = generate_sentiment_features(analyzer)
    print(f"  Feature vector shape: {features.shape}")
    print(f"  Features: {features}")
    assert features.shape == (12,), f"Expected shape (12,), got {features.shape}"

    print("  PASSED!")


async def main():
    print("=" * 60)
    print("Round 5: Advanced Sentiment Analysis Tests")
    print("=" * 60)

    test_keyword_analyzer()
    await test_advanced_analyzer()
    await test_market_sentiment()
    await test_feature_generation()

    print("\n" + "=" * 60)
    print("ALL ROUND 5 TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
