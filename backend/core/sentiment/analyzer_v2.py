"""
Advanced Sentiment Analyzer V2
==============================

Round 5: LLM-Enhanced News Analysis

Features:
- Multi-source sentiment aggregation
- Key event detection
- Market impact prediction
- Contextual analysis with price data
"""

import os
import asyncio
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import deque
import json
import re
import numpy as np


@dataclass
class SentimentResult:
    """Result of sentiment analysis."""
    score: float  # -1 to 1
    confidence: float  # 0 to 1
    category: str  # 'positive', 'negative', 'neutral', 'mixed'
    key_events: List[str] = field(default_factory=list)
    market_impact: Optional[str] = None  # 'high', 'medium', 'low'
    reasoning: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            'score': self.score,
            'confidence': self.confidence,
            'category': self.category,
            'key_events': self.key_events,
            'market_impact': self.market_impact,
            'reasoning': self.reasoning,
            'timestamp': self.timestamp.isoformat(),
        }


@dataclass
class NewsEvent:
    """Represents a detected news event."""
    title: str
    description: str
    event_type: str  # 'regulatory', 'adoption', 'technical', 'macro', 'exchange'
    importance: float  # 0 to 1
    sentiment: float  # -1 to 1
    timestamp: datetime
    sources: List[str] = field(default_factory=list)


class KeywordAnalyzer:
    """
    Fast keyword-based sentiment analysis.

    Used as baseline and for quick analysis without LLM.
    """

    # Sentiment lexicons
    POSITIVE_WORDS = {
        'surge': 0.8, 'rally': 0.7, 'bull': 0.8, 'gain': 0.6,
        'rise': 0.5, 'high': 0.4, 'record': 0.7, 'breakout': 0.6,
        'adoption': 0.7, 'approval': 0.8, 'launch': 0.5, 'partnership': 0.6,
        'upgrade': 0.5, 'growth': 0.6, 'buy': 0.4, 'accumulate': 0.5,
        'institutional': 0.6, 'etf': 0.7, 'support': 0.4,
    }

    NEGATIVE_WORDS = {
        'crash': -0.9, 'dump': -0.8, 'bear': -0.7, 'loss': -0.6,
        'fall': -0.5, 'drop': -0.6, 'low': -0.4, 'sell': -0.4,
        'ban': -0.8, 'regulation': -0.3, 'hack': -0.9, 'fraud': -0.9,
        'scam': -0.9, 'collapse': -0.8, 'warning': -0.5, 'risk': -0.4,
        'uncertainty': -0.4, 'volatility': -0.2, 'liquidation': -0.6,
    }

    # Event type keywords
    EVENT_KEYWORDS = {
        'regulatory': ['sec', 'regulation', 'ban', 'approval', 'law', 'government', 'policy'],
        'adoption': ['adoption', 'accept', 'payment', 'merchant', 'country', 'el salvador'],
        'technical': ['upgrade', 'fork', 'halving', 'difficulty', 'hashrate', 'network'],
        'macro': ['fed', 'inflation', 'interest rate', 'recession', 'gdp', 'employment'],
        'exchange': ['binance', 'coinbase', 'ftx', 'listing', 'delisting', 'hack'],
    }

    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze text for sentiment using keywords.

        Args:
            text: Text to analyze

        Returns:
            SentimentResult with score and category
        """
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)

        # Calculate sentiment score
        score = 0.0
        matched_words = 0

        for word in words:
            if word in self.POSITIVE_WORDS:
                score += self.POSITIVE_WORDS[word]
                matched_words += 1
            elif word in self.NEGATIVE_WORDS:
                score += self.NEGATIVE_WORDS[word]
                matched_words += 1

        # Normalize
        if matched_words > 0:
            score = score / matched_words

        # Clamp to -1 to 1
        score = max(-1, min(1, score))

        # Determine category
        if score > 0.2:
            category = 'positive'
        elif score < -0.2:
            category = 'negative'
        else:
            category = 'neutral'

        # Confidence based on number of matched words
        confidence = min(1.0, matched_words / 5)

        # Detect events
        key_events = self._detect_events(text_lower)

        return SentimentResult(
            score=score,
            confidence=confidence,
            category=category,
            key_events=key_events,
        )

    def _detect_events(self, text: str) -> List[str]:
        """Detect event types from text."""
        events = []
        for event_type, keywords in self.EVENT_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                events.append(event_type)
        return events


class LLMEnhancedAnalyzer:
    """
    LLM-enhanced sentiment analysis.

    Uses Claude API for deep analysis of complex news.
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307"):
        self.api_key = api_key or os.environ.get('ANTHROPIC_API_KEY')
        self.model = model
        self.keyword_analyzer = KeywordAnalyzer()

        # Rate limiting
        self.request_count = 0
        self.last_request_time = None

    async def analyze(self,
                     text: str,
                     context: Optional[Dict[str, Any]] = None,
                     use_llm: bool = True) -> SentimentResult:
        """
        Analyze text with optional LLM enhancement.

        Args:
            text: Text to analyze
            context: Additional context (price, volume, etc.)
            use_llm: Whether to use LLM (falls back to keyword if False)

        Returns:
            SentimentResult with detailed analysis
        """
        # Always do keyword analysis first
        keyword_result = self.keyword_analyzer.analyze(text)

        if not use_llm or not self.api_key:
            return keyword_result

        # Use LLM for complex analysis
        try:
            llm_result = await self._analyze_with_llm(text, context, keyword_result)
            return llm_result
        except Exception as e:
            print(f"LLM analysis failed: {e}")
            return keyword_result

    async def _analyze_with_llm(self,
                               text: str,
                               context: Optional[Dict[str, Any]],
                               keyword_result: SentimentResult) -> SentimentResult:
        """Perform LLM-based analysis."""
        try:
            import anthropic
        except ImportError:
            return keyword_result

        client = anthropic.AsyncAnthropic(api_key=self.api_key)

        # Build prompt
        prompt = f"""Analyze the following cryptocurrency news headline and provide sentiment analysis.

News: {text}

{f"Context: Current BTC price: ${context.get('price', 'unknown')}, 24h change: {context.get('change_24h', 'unknown')}%" if context else ""}

Provide:
1. Sentiment score (-1 to 1, where -1 is very bearish, 1 is very bullish)
2. Confidence (0 to 1)
3. Category: positive, negative, neutral, or mixed
4. Key events detected (list any of: regulatory, adoption, technical, macro, exchange)
5. Market impact prediction (high, medium, low)
6. Brief reasoning (one sentence)

Respond in JSON format only."""

        self.request_count += 1
        self.last_request_time = datetime.now()

        try:
            response = await client.messages.create(
                model=self.model,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}]
            )

            # Parse response
            content = response.content[0].text
            # Try to extract JSON
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                return SentimentResult(
                    score=float(data.get('sentiment_score', keyword_result.score)),
                    confidence=float(data.get('confidence', keyword_result.confidence)),
                    category=data.get('category', keyword_result.category),
                    key_events=data.get('key_events', keyword_result.key_events),
                    market_impact=data.get('market_impact'),
                    reasoning=data.get('reasoning'),
                )
        except Exception as e:
            print(f"LLM parsing error: {e}")

        return keyword_result


class SentimentAggregator:
    """
    Aggregates sentiment from multiple sources with temporal weighting.
    """

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.sentiment_history: deque = deque(maxlen=window_size)
        self.event_history: deque = deque(maxlen=50)

    def add_sentiment(self, result: SentimentResult, source: str = "unknown") -> None:
        """Add a sentiment result to history."""
        self.sentiment_history.append({
            'result': result,
            'source': source,
            'timestamp': datetime.now(),
        })

    def add_event(self, event: NewsEvent) -> None:
        """Add a detected event."""
        self.event_history.append(event)

    def get_weighted_score(self,
                          decay_factor: float = 0.95,
                          min_samples: int = 3) -> float:
        """
        Calculate time-weighted sentiment score.

        More recent sentiments have higher weight.

        Args:
            decay_factor: Weight decay per position (0.95 = 5% decay)
            min_samples: Minimum samples needed

        Returns:
            Weighted sentiment score (-1 to 1)
        """
        if len(self.sentiment_history) < min_samples:
            return 0.0

        weighted_sum = 0.0
        weight_sum = 0.0

        for i, entry in enumerate(self.sentiment_history):
            # More recent = higher weight
            weight = decay_factor ** (len(self.sentiment_history) - i - 1)
            weighted_sum += entry['result'].score * weight * entry['result'].confidence
            weight_sum += weight

        return weighted_sum / weight_sum if weight_sum > 0 else 0.0

    def get_trend(self, lookback: int = 20) -> str:
        """
        Determine sentiment trend direction.

        Returns:
            'improving', 'deteriorating', or 'stable'
        """
        if len(self.sentiment_history) < lookback:
            return 'stable'

        recent = list(self.sentiment_history)[-lookback:]
        first_half = recent[:lookback//2]
        second_half = recent[lookback//2:]

        avg_first = sum(e['result'].score for e in first_half) / len(first_half)
        avg_second = sum(e['result'].score for e in second_half) / len(second_half)

        diff = avg_second - avg_first

        if diff > 0.1:
            return 'improving'
        elif diff < -0.1:
            return 'deteriorating'
        return 'stable'

    def get_recent_events(self, hours: int = 24) -> List[NewsEvent]:
        """Get events from the last N hours."""
        cutoff = datetime.now() - timedelta(hours=hours)
        return [e for e in self.event_history if e.timestamp > cutoff]


class AdvancedSentimentAnalyzerV2:
    """
    Main sentiment analyzer combining all components.

    Round 5 optimization: LLM-enhanced news analysis
    """

    def __init__(self,
                 use_llm: bool = True,
                 llm_model: str = "claude-3-haiku-20240307"):
        self.keyword_analyzer = KeywordAnalyzer()
        self.llm_analyzer = LLMEnhancedAnalyzer(model=llm_model) if use_llm else None
        self.aggregator = SentimentAggregator()

        self.use_llm = use_llm and bool(os.environ.get('ANTHROPIC_API_KEY'))

        # Configuration
        self.llm_threshold = 0.3  # Use LLM for low-confidence keyword results
        self.min_confidence = 0.3

    async def analyze_headline(self,
                              headline: str,
                              context: Optional[Dict[str, Any]] = None,
                              force_llm: bool = False) -> SentimentResult:
        """
        Analyze a news headline.

        Args:
            headline: News headline text
            context: Additional context (price, volume, etc.)
            force_llm: Force LLM analysis regardless of confidence

        Returns:
            SentimentResult with analysis
        """
        # Start with keyword analysis
        result = self.keyword_analyzer.analyze(headline)

        # Use LLM if confidence is low or forced
        if self.llm_analyzer and (force_llm or result.confidence < self.llm_threshold):
            result = await self.llm_analyzer.analyze(headline, context, use_llm=True)

        # Add to aggregator
        self.aggregator.add_sentiment(result, source="news")

        return result

    async def analyze_batch(self,
                           headlines: List[str],
                           context: Optional[Dict[str, Any]] = None) -> List[SentimentResult]:
        """
        Analyze multiple headlines.

        Args:
            headlines: List of headlines
            context: Shared context for all

        Returns:
            List of SentimentResults
        """
        results = []
        for headline in headlines:
            result = await self.analyze_headline(headline, context)
            results.append(result)
        return results

    def get_market_sentiment(self) -> Dict[str, Any]:
        """
        Get aggregated market sentiment.

        Returns:
            Dict with overall sentiment metrics
        """
        weighted_score = self.aggregator.get_weighted_score()
        trend = self.aggregator.get_trend()
        recent_events = self.aggregator.get_recent_events(hours=24)

        # Calculate event impact
        high_impact_events = [e for e in recent_events if e.importance > 0.7]

        return {
            'weighted_score': weighted_score,
            'trend': trend,
            'recent_events_count': len(recent_events),
            'high_impact_events_count': len(high_impact_events),
            'samples': len(self.aggregator.sentiment_history),
            'interpretation': self._interpret_score(weighted_score),
        }

    def _interpret_score(self, score: float) -> str:
        """Interpret sentiment score."""
        if score > 0.5:
            return "Strongly bullish sentiment"
        elif score > 0.2:
            return "Moderately bullish sentiment"
        elif score < -0.5:
            return "Strongly bearish sentiment"
        elif score < -0.2:
            return "Moderately bearish sentiment"
        else:
            return "Neutral sentiment"

    def get_signal(self) -> tuple:
        """
        Get trading signal from sentiment.

        Returns:
            (signal, confidence) where signal is -1 to 1
        """
        metrics = self.get_market_sentiment()
        score = metrics['weighted_score']

        # Adjust confidence based on sample size and trend
        base_confidence = min(1.0, metrics['samples'] / 20)

        # Reduce confidence if trend is opposite to score
        if (score > 0 and metrics['trend'] == 'deteriorating') or \
           (score < 0 and metrics['trend'] == 'improving'):
            base_confidence *= 0.7

        # Increase confidence for high-impact events
        if metrics['high_impact_events_count'] > 0:
            base_confidence = min(1.0, base_confidence * 1.2)

        return score, base_confidence


# Feature vector generation for V13 environment
def generate_sentiment_features(analyzer: AdvancedSentimentAnalyzerV2):
    """
    Generate 12-dimensional sentiment feature vector for V13 environment.

    Features:
    0: Weighted sentiment score (-1 to 1)
    1: Sentiment trend (-1 deteriorating to 1 improving)
    2: Sample confidence (0 to 1)
    3: Recent events count (normalized)
    4: High impact events (normalized)
    5-10: Event type presence (one-hot)
    11: Market interpretation (categorical encoded)
    """
    import numpy as np

    metrics = analyzer.get_market_sentiment()

    # Base features
    features = np.zeros(12, dtype=np.float32)
    features[0] = metrics['weighted_score']

    # Trend encoding
    trend_map = {'improving': 1.0, 'stable': 0.0, 'deteriorating': -1.0}
    features[1] = trend_map.get(metrics['trend'], 0.0)

    # Confidence
    features[2] = min(1.0, metrics['samples'] / 20)

    # Events (normalized)
    features[3] = min(1.0, metrics['recent_events_count'] / 10)
    features[4] = min(1.0, metrics['high_impact_events_count'] / 3)

    # Event type one-hot (5 types: regulatory, adoption, technical, macro, exchange)
    event_types = ['regulatory', 'adoption', 'technical', 'macro', 'exchange']
    recent_events = analyzer.aggregator.get_recent_events(hours=24)

    for event in recent_events:
        if event.event_type in event_types:
            features[5 + event_types.index(event.event_type)] = 1.0

    # Interpretation encoding
    interpretation = metrics['interpretation']
    if 'Strongly bullish' in interpretation:
        features[11] = 1.0
    elif 'Moderately bullish' in interpretation:
        features[11] = 0.5
    elif 'Strongly bearish' in interpretation:
        features[11] = -1.0
    elif 'Moderately bearish' in interpretation:
        features[11] = -0.5
    else:
        features[11] = 0.0

    return features


if __name__ == "__main__":
    async def test():
        analyzer = AdvancedSentimentAnalyzerV2(use_llm=False)  # Use keyword mode for test

        print("Advanced Sentiment Analyzer V2 Test")
        print("=" * 50)

        test_headlines = [
            "Bitcoin surges past $90,000 as institutional adoption accelerates",
            "SEC delays Bitcoin ETF decision amid regulatory uncertainty",
            "Binance reports record trading volume as market sentiment improves",
            "Fed signals potential rate cuts, boosting crypto markets",
        ]

        for headline in test_headlines:
            result = await analyzer.analyze_headline(headline)
            print(f"\n{headline}")
            print(f"  Score: {result.score:.2f}")
            print(f"  Category: {result.category}")
            print(f"  Confidence: {result.confidence:.2f}")
            print(f"  Events: {result.key_events}")

        print("\n" + "=" * 50)
        print("Market Sentiment:", analyzer.get_market_sentiment())

        signal, confidence = analyzer.get_signal()
        print(f"Trading Signal: {signal:.2f} (confidence: {confidence:.2f})")

    asyncio.run(test())
