"""
AutoBTCTrading - Enhanced Sentiment & Cross-Asset Aggregator V2
Sources:
  1. Alternative.me Fear & Greed Index
  2. CryptoCompare News + VADER NLP
  3. CoinGecko BTC Dominance
  4. [NEW] Reddit r/Bitcoin sentiment (public JSON API + VADER)
  5. [NEW] Cross-asset cointegration (ETH/SOL lead-lag vs BTC)

Produces a 12-dimensional macro feature vector for RL observation.
"""
import time
import requests
import numpy as np
import ccxt
from datetime import datetime
from nltk.sentiment.vader import SentimentIntensityAnalyzer

_vader = None
def get_vader():
    global _vader
    if _vader is None:
        _vader = SentimentIntensityAnalyzer()
    return _vader

class SentimentFetcher:
    """Enhanced multi-source sentiment + cross-asset aggregator."""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'AutoBTCTrading/3.0 sentiment-bot'})
        self.timeout = 15
        self._cache = {}
        self._cache_ttl = {}
        self._exchange = None
        self._price_history = {'BTC': [], 'ETH': [], 'SOL': []}
    
    def _get_exchange(self):
        if self._exchange is None:
            self._exchange = ccxt.kraken({'enableRateLimit': True})
        return self._exchange

    def _cached_get(self, url, cache_key, ttl_seconds=300):
        now = time.time()
        if cache_key in self._cache and now - self._cache_ttl.get(cache_key, 0) < ttl_seconds:
            return self._cache[cache_key]
        try:
            resp = self.session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            self._cache[cache_key] = data
            self._cache_ttl[cache_key] = now
            return data
        except Exception as e:
            print(f"[SENTIMENT] {cache_key} error: {e}")
            return self._cache.get(cache_key)

    # ── Source 1: Fear & Greed ────────────────────────────────────
    def fetch_fear_greed(self) -> dict:
        data = self._cached_get("https://api.alternative.me/fng/?limit=2", "fear_greed", 3600)
        if not data or 'data' not in data:
            return {'value': 50, 'classification': 'Neutral', 'prev_value': 50}
        current = data['data'][0]
        prev = data['data'][1] if len(data['data']) > 1 else current
        return {'value': int(current['value']), 'classification': current['value_classification'],
                'prev_value': int(prev['value'])}

    # ── Source 2: CryptoCompare News + VADER ──────────────────────
    def fetch_news_sentiment(self) -> dict:
        data = self._cached_get(
            "https://min-api.cryptocompare.com/data/v2/news/?categories=BTC&excludeCategories=Sponsored",
            "news", 600)
        if not data or 'Data' not in data or not isinstance(data['Data'], list):
            return {'mean': 0.0, 'std': 0.0, 'count': 0, 'headlines': []}
        try:
            articles = data['Data'][:20]
        except Exception:
            return {'mean': 0.0, 'std': 0.0, 'count': 0, 'headlines': []}
        vader = get_vader()
        scores, headlines = [], []
        for a in articles:
            title = a.get('title', '')
            s = vader.polarity_scores(title)['compound']
            scores.append(s)
            headlines.append((title[:80], round(s, 3)))
        if not scores:
            return {'mean': 0.0, 'std': 0.0, 'count': 0, 'headlines': []}
        return {'mean': float(np.mean(scores)), 'std': float(np.std(scores)),
                'count': len(scores), 'headlines': headlines[:5]}

    # ── Source 3: BTC Dominance ───────────────────────────────────
    def fetch_btc_dominance(self) -> dict:
        data = self._cached_get("https://api.coingecko.com/api/v3/global", "coingecko", 600)
        if not data or 'data' not in data:
            return {'btc_dominance': 0.5}
        btc_pct = data['data'].get('market_cap_percentage', {}).get('btc', 50.0)
        return {'btc_dominance': btc_pct / 100.0}

    # ── Source 4: Reddit r/Bitcoin Sentiment ──────────────────────
    def fetch_reddit_sentiment(self) -> dict:
        """Scrape top posts from r/Bitcoin via public JSON endpoint + VADER."""
        data = self._cached_get(
            "https://www.reddit.com/r/Bitcoin/hot.json?limit=25",
            "reddit", 600)
        if not data or 'data' not in data or 'children' not in data.get('data', {}):
            return {'mean': 0.0, 'std': 0.0, 'bullish_ratio': 0.5, 'post_count': 0}
        vader = get_vader()
        scores = []
        for post in data['data']['children'][:25]:
            title = post.get('data', {}).get('title', '')
            if title:
                s = vader.polarity_scores(title)['compound']
                scores.append(s)
        if not scores:
            return {'mean': 0.0, 'std': 0.0, 'bullish_ratio': 0.5, 'post_count': 0}
        bullish = sum(1 for s in scores if s > 0.05) / len(scores)
        return {'mean': float(np.mean(scores)), 'std': float(np.std(scores)),
                'bullish_ratio': bullish, 'post_count': len(scores)}

    # ── Source 5: Cross-Asset Cointegration ───────────────────────
    def fetch_cross_asset(self) -> dict:
        """Fetch ETH, SOL 1m candles and compute lead-lag correlation vs BTC."""
        cache_key = 'cross_asset'
        now = time.time()
        if cache_key in self._cache and now - self._cache_ttl.get(cache_key, 0) < 600:
            return self._cache[cache_key]
        
        try:
            ex = self._get_exchange()
            btc = ex.fetch_ohlcv('BTC/USDT', '1m', limit=30)
            time.sleep(0.5)
            eth = ex.fetch_ohlcv('ETH/USDT', '1m', limit=30)
            time.sleep(0.5)
            sol = ex.fetch_ohlcv('SOL/USDT', '1m', limit=30)
        except Exception as e:
            print(f"[SENTIMENT] cross_asset error: {e}")
            return {'eth_corr': 0.0, 'sol_corr': 0.0, 'eth_lead': 0.0, 'sol_lead': 0.0}
        
        def returns(candles):
            closes = [c[4] for c in candles]
            return [closes[i]/closes[i-1]-1 for i in range(1, len(closes))]
        
        btc_r = np.array(returns(btc))
        eth_r = np.array(returns(eth))
        sol_r = np.array(returns(sol))
        
        n = min(len(btc_r), len(eth_r), len(sol_r))
        if n < 5:
            return {'eth_corr': 0.0, 'sol_corr': 0.0, 'eth_lead': 0.0, 'sol_lead': 0.0}
        
        btc_r, eth_r, sol_r = btc_r[-n:], eth_r[-n:], sol_r[-n:]
        
        # Contemporaneous correlation
        eth_corr = float(np.corrcoef(btc_r, eth_r)[0, 1]) if np.std(btc_r) > 0 and np.std(eth_r) > 0 else 0.0
        sol_corr = float(np.corrcoef(btc_r, sol_r)[0, 1]) if np.std(btc_r) > 0 and np.std(sol_r) > 0 else 0.0
        
        # Lead indicator: ETH/SOL returns lagged by 1 step vs BTC current
        eth_lead = float(np.corrcoef(eth_r[:-1], btc_r[1:])[0, 1]) if n > 2 else 0.0
        sol_lead = float(np.corrcoef(sol_r[:-1], btc_r[1:])[0, 1]) if n > 2 else 0.0
        
        result = {'eth_corr': eth_corr, 'sol_corr': sol_corr,
                  'eth_lead': eth_lead, 'sol_lead': sol_lead}
        self._cache[cache_key] = result
        self._cache_ttl[cache_key] = now
        
        # Handle NaN
        for k in result:
            if np.isnan(result[k]):
                result[k] = 0.0
        return result

    # ── Unified 12-Dim Feature Vector ────────────────────────────
    def fetch_all(self) -> np.ndarray:
        """
        12-dimensional macro feature vector:
          [0]  fear_greed_norm       (0-1)
          [1]  news_sentiment_mean   (-1 to +1)
          [2]  news_sentiment_std    (0-1)
          [3]  news_volume_norm      (0-1)
          [4]  btc_dominance         (0-1)
          [5]  sentiment_momentum    (-1 to +1)
          [6]  reddit_sentiment      (-1 to +1)
          [7]  reddit_bullish_ratio  (0-1)
          [8]  eth_btc_correlation   (-1 to +1)
          [9]  sol_btc_correlation   (-1 to +1)
          [10] eth_lead_signal       (-1 to +1)
          [11] sol_lead_signal       (-1 to +1)
        """
        fg = self._safe(self.fetch_fear_greed, {'value': 50, 'prev_value': 50})
        news = self._safe(self.fetch_news_sentiment, {'mean': 0, 'std': 0, 'count': 0})
        dom = self._safe(self.fetch_btc_dominance, {'btc_dominance': 0.5})
        reddit = self._safe(self.fetch_reddit_sentiment, {'mean': 0, 'std': 0, 'bullish_ratio': 0.5})
        cross = self._safe(self.fetch_cross_asset, {'eth_corr': 0, 'sol_corr': 0, 'eth_lead': 0, 'sol_lead': 0})
        
        features = np.array([
            fg['value'] / 100.0,
            news['mean'],
            news['std'],
            min(news['count'] / 20.0, 1.0),
            dom['btc_dominance'],
            (fg['value'] - fg['prev_value']) / 100.0,
            reddit['mean'],
            reddit['bullish_ratio'],
            cross['eth_corr'],
            cross['sol_corr'],
            cross['eth_lead'],
            cross['sol_lead'],
        ], dtype=np.float32)
        
        return np.nan_to_num(features, nan=0.0)
    
    def _safe(self, fn, default):
        try:
            return fn()
        except Exception:
            return default
    
    def fetch_all_with_report(self) -> tuple:
        fg = self._safe(self.fetch_fear_greed, {'value': 50, 'classification': 'Neutral', 'prev_value': 50})
        news = self._safe(self.fetch_news_sentiment, {'mean': 0, 'std': 0, 'count': 0, 'headlines': []})
        dom = self._safe(self.fetch_btc_dominance, {'btc_dominance': 0.5})
        reddit = self._safe(self.fetch_reddit_sentiment, {'mean': 0, 'bullish_ratio': 0.5, 'std': 0, 'post_count': 0})
        cross = self._safe(self.fetch_cross_asset, {'eth_corr': 0, 'sol_corr': 0, 'eth_lead': 0, 'sol_lead': 0})
        
        features = np.array([
            fg['value'] / 100.0, news['mean'], news['std'],
            min(news.get('count', 0) / 20.0, 1.0), dom['btc_dominance'],
            (fg['value'] - fg['prev_value']) / 100.0,
            reddit['mean'], reddit['bullish_ratio'],
            cross['eth_corr'], cross['sol_corr'], cross['eth_lead'], cross['sol_lead'],
        ], dtype=np.float32)
        
        report = {
            'fear_greed': f"{fg['value']} ({fg.get('classification', '?')})",
            'news': f"{news['mean']:+.3f} ({news.get('count', 0)} articles)",
            'btc_dominance': f"{dom['btc_dominance']*100:.1f}%",
            'reddit': f"{reddit['mean']:+.3f} ({reddit.get('post_count', 0)} posts, {reddit['bullish_ratio']*100:.0f}% bullish)",
            'cross_asset': f"ETH corr={cross['eth_corr']:+.3f} lead={cross['eth_lead']:+.3f} | SOL corr={cross['sol_corr']:+.3f} lead={cross['sol_lead']:+.3f}",
            'headlines': news.get('headlines', [])[:3]
        }
        return np.nan_to_num(features, nan=0.0), report

# ── Standalone test ──────────────────────────────────────────────
if __name__ == '__main__':
    print("Testing Enhanced Sentiment Fetcher V2...")
    f = SentimentFetcher()
    features, report = f.fetch_all_with_report()
    
    print(f"\n{'='*55}")
    print(f"  MACRO FEATURE VECTOR ({len(features)} dims)")
    print(f"{'='*55}")
    
    labels = ['FearGreed', 'NewsSenti', 'NewsStd', 'NewsVol', 'BTCDom', 'SentiMom',
              'RedditSenti', 'RedditBull', 'ETH_corr', 'SOL_corr', 'ETH_lead', 'SOL_lead']
    for label, val in zip(labels, features):
        bar = int(abs(val) * 20)
        ch = '+' if val >= 0 else '-'
        print(f"  {label:12s}: {val:+.4f} [{ch * bar}{'.' * (20 - bar)}]")
    
    print(f"\n  {report['fear_greed']}")
    print(f"  News: {report['news']}")
    print(f"  Reddit: {report['reddit']}")
    print(f"  Cross: {report['cross_asset']}")
