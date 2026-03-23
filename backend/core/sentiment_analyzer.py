import os
import aiohttp
import asyncio
import logging
import json
import time

logger = logging.getLogger("SentimentAgent")

class SentimentAgent:
    """
     Phase 0.3 AI Sentiment Factor Integration
    Uses an LLM (DeepSeek / Gemini / OpenAI) to analyze real-time news headlines / Twitter signals
    and convert them into a quantitative sentiment multiplier [-1.0, 1.0].
    """
    def __init__(self, check_interval_sec: int = 300):
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        self.provider = "gemini" if os.getenv("GEMINI_API_KEY") else "openai" if os.getenv("OPENAI_API_KEY") else "deepseek" if os.getenv("DEEPSEEK_API_KEY") else "mock"
        
        self.check_interval_sec = check_interval_sec
        self._running = False
        
        # Current cached sentiment score [-1.0 to 1.0]
        self.current_sentiment_score = 0.0
        self.last_update_time = 0

    async def _fetch_crypto_news(self) -> str:
        """
        Mock fetching top 3 latest Crypto headlines.
        In production, this would hit CryptoPanic API, Twitter API, or a web scraper.
        """
        # Note: Replace with real News API or RAG logic in the future.
        # For now, we simulate alternating bull/bear news every few minutes.
        minute = int(time.time() / 60)
        if minute % 2 == 0:
            return "Bitcoin ETF sees record inflows. Federal reserve signals rate cuts. Whales accumulating aggressively."
        else:
            return "SEC launches new probe into major crypto exchanges. Mt. Gox wallets seen moving 100k BTC. Macro fears mount."

    async def _call_llm_for_sentiment(self, text: str) -> float:
        """
        Calls the LLM via REST API to ask for a sentiment score from 1 to 100.
        """
        if self.provider == "mock" or not self.api_key:
            # Fallback to simple keyword matching if no API key
            if "record inflows" in text or "rate cuts" in text:
                return 0.8
            elif "probe" in text or "fears" in text:
                return -0.8
            return 0.0

        prompt = (
            "Analyze the following recent cryptocurrency news headlines: \n"
            f"'{text}'\n\n"
            "As a quantitative algorithmic trading expert, rate the immediate directional sentiment for BTC trading "
            "on a scale of 1 to 100. 1 is extremely bearish crash incoming, 100 is extremely bullish parabolic pump. "
            "Return ONLY the integer number, nothing else."
        )

        try:
            # We'll implement a basic OpenAI compatible endpoint format for simplicity, 
            # as most providers (DeepSeek/OpenAI/Gemini-openai-compat) support it.
            if self.provider in ["openai", "deepseek"]:
                base_url = "https://api.openai.com/v1/chat/completions" if self.provider == "openai" else "https://api.deepseek.com/chat/completions"
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": "gpt-4o-mini" if self.provider == "openai" else "deepseek-chat",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1
                }
                async with aiohttp.ClientSession() as session:
                    async with session.post(base_url, headers=headers, json=payload, timeout=10) as resp:
                        res = await resp.json()
                        score_str = res['choices'][0]['message']['content'].strip()
                        score = float(score_str)
                        # Normalize 1-100 to -1.0 to 1.0
                        return (score - 50) / 50.0

            elif self.provider == "gemini":
                # Google AI Gemini endpoint
                base_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={self.api_key}"
                headers = {"Content-Type": "application/json"}
                payload = {
                    "contents": [{"parts":[{"text": prompt}]}]
                }
                async with aiohttp.ClientSession() as session:
                    async with session.post(base_url, headers=headers, json=payload, timeout=10) as resp:
                        res = await resp.json()
                        score_str = res['candidates'][0]['content']['parts'][0]['text'].strip()
                        score = float(score_str)
                        return (score - 50) / 50.0

        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            return 0.0

    async def run_forever(self):
        self._running = True
        logger.info(f"🌐 [Sentiment Agent] Initialized using provider: {self.provider.upper()}")
        
        while self._running:
            try:
                news = await self._fetch_crypto_news()
                sentiment_val = await self._call_llm_for_sentiment(news)
                
                self.current_sentiment_score = sentiment_val
                self.last_update_time = time.time()
                
                direction = "Bullish 🐂" if sentiment_val > 0.3 else "Bearish 🐻" if sentiment_val < -0.3 else "Neutral 😐"
                logger.debug(f"📰 [Sentiment Agent 업데이트] 最新 AI 情绪: {sentiment_val:+.2f} ({direction}) | 摘编: {news[:40]}...")
                
            except Exception as e:
                logger.error(f"Sentiment Agent loop error: {e}")
            
            # Check every 5 minutes (300s)
            await asyncio.sleep(self.check_interval_sec)

    def get_latest_sentiment(self) -> float:
        """Returns the latest asynchronously fetched sentiment score [-1.0, 1.0]"""
        # If cache is older than 30 mins, degrade to 0.0 out of safety
        if time.time() - self.last_update_time > 1800:
            return 0.0
        return self.current_sentiment_score
