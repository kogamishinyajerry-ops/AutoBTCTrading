"""
Research Agent - 市场研究专家
负责数据分析、因子挖掘、市场状态识别
"""
import asyncio
import logging
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from .base import Agent
from ..protocol.messages import MessageType, Message, create_ack
from ..data.exchange_data import ExchangeDataCollector

logger = logging.getLogger("ResearchAgent")


class ResearchAgent(Agent):
    """市场研究 Agent - 负责数据采集与分析"""

    def __init__(self, agent_id: str = "research_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.message_bus = config.get("message_bus")
        self.exchange_name = config.get("exchange", "binance")
        self.data_collector: Optional[ExchangeDataCollector] = None
        self.market_cache: Dict[str, Any] = {}
        self.factors: List[Dict] = []

    async def initialize(self) -> None:
        """初始化研究 Agent"""
        self.logger.info("🔬 Initializing Research Agent...")

        # 初始化数据采集器
        self.data_collector = ExchangeDataCollector(self.exchange_name)

        # 加载已知因子
        await self._load_factors()

        # 如果有消息总线，订阅频道
        if self.message_bus:
            await self.message_bus.subscribe(f"agent_{self.agent_id}", self._handle_message)

        # 启动市场数据更新任务
        await self.create_background_task(self._market_data_update_loop())

        self.logger.info("✅ Research Agent initialized")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"📥 Processing message: {message.message_type.value}")

        try:
            if message.message_type == MessageType.MARKET_ANALYSIS:
                return await self._analyze_market(message.payload)

            elif message.message_type == MessageType.DATA_UPDATED:
                return await self._handle_data_update(message.payload)

            elif message.message_type == MessageType.TASK_ASSIGN:
                return await self._handle_task(message.payload)

            elif message.message_type == MessageType.HEARTBEAT:
                return {"status": "alive", "message": "Research agent is alive"}

            elif message.message_type == MessageType.EMERGENCY_HALT:
                return await self._handle_emergency_halt()

            else:
                self.logger.warning(f"⚠️ Unknown message type: {message.message_type.value}")
                return {"status": "error", "message": "Unknown message type"}

        except Exception as e:
            self.logger.error(f"❌ Error processing message: {e}")
            return {"status": "error", "error": str(e)}

    async def _analyze_market(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """分析市场"""
        symbol = payload.get("symbol", "BTC/USDT")
        timeframe = payload.get("timeframe", "1h")
        data_limit = payload.get("data_limit", 100)

        self.logger.info(f"🔍 Analyzing market: {symbol} {timeframe}")

        # 获取数据
        try:
            data = await self.data_collector.fetch_ohlcv(symbol, timeframe, data_limit)
        except Exception as e:
            self.logger.error(f"❌ Failed to fetch data: {e}")
            return {
                "status": "error",
                "error": f"Failed to fetch data: {e}",
            }

        # 市场分析
        analysis = {}

        # 1. 趋势分析
        analysis["trend"] = self._detect_trend(data)

        # 2. 波动性分析
        analysis["volatility"] = self._calculate_volatility(data)

        # 3. 支撑/阻力位
        analysis["support_resistance"] = self._find_support_resistance(data)

        # 4. 动量分析
        analysis["momentum"] = self._calculate_momentum(data)

        # 5. 市场状态
        analysis["regime"] = self._detect_regime(data)

        # 6. 交易信号
        analysis["signal"] = self._generate_signal(analysis)

        # 缓存分析结果
        self.market_cache[f"{symbol}_{timeframe}"] = {
            "data": data,
            "analysis": analysis,
            "timestamp": pd.Timestamp.now(),
        }

        self.logger.info(
            f"✅ Market analysis completed: "
            f"Trend={analysis['trend']['direction']}, "
            f"Regime={analysis['regime']}, "
            f"Signal={analysis['signal']['action']}"
        )

        return {
            "status": "success",
            "symbol": symbol,
            "timeframe": timeframe,
            "analysis": analysis,
        }

    def _detect_trend(self, data: pd.DataFrame) -> Dict[str, Any]:
        """检测趋势"""
        close = data["close"]

        # 移动平均
        sma_20 = close.rolling(20).mean()
        sma_50 = close.rolling(50).mean()

        # 趋势方向
        if len(sma_20) > 0 and len(sma_50) > 0:
            if sma_20.iloc[-1] > sma_50.iloc[-1]:
                direction = "bullish"
            elif sma_20.iloc[-1] < sma_50.iloc[-1]:
                direction = "bearish"
            else:
                direction = "neutral"
        else:
            direction = "neutral"

        # 趋势强度
        if direction == "bullish":
            strength = (sma_20.iloc[-1] / sma_50.iloc[-1] - 1) * 100
        elif direction == "bearish":
            strength = (1 - sma_20.iloc[-1] / sma_50.iloc[-1]) * 100
        else:
            strength = 0

        return {
            "direction": direction,
            "strength": strength,
            "sma_20": float(sma_20.iloc[-1]) if len(sma_20) > 0 else 0,
            "sma_50": float(sma_50.iloc[-1]) if len(sma_50) > 0 else 0,
        }

    def _calculate_volatility(self, data: pd.DataFrame) -> Dict[str, Any]:
        """计算波动性"""
        returns = data["close"].pct_change().dropna()

        # 历史波动率
        volatility_20 = returns.rolling(20).std() * np.sqrt(252) if len(returns) > 20 else 0
        volatility_50 = returns.rolling(50).std() * np.sqrt(252) if len(returns) > 50 else 0

        # 当前波动率
        current_volatility = float(volatility_20.iloc[-1]) if len(volatility_20) > 0 else 0

        # 波动性级别
        if current_volatility > 0.8:
            level = "very_high"
        elif current_volatility > 0.5:
            level = "high"
        elif current_volatility > 0.3:
            level = "medium"
        else:
            level = "low"

        return {
            "current": current_volatility,
            "vol_20": float(volatility_20.iloc[-1]) if len(volatility_20) > 0 else 0,
            "vol_50": float(volatility_50.iloc[-1]) if len(volatility_50) > 0 else 0,
            "level": level,
        }

    def _find_support_resistance(self, data: pd.DataFrame, n_levels: int = 5) -> Dict[str, Any]:
        """寻找支撑/阻力位"""
        close = data["close"]
        high = data["high"]
        low = data["low"]

        # 寻找局部极值
        from scipy.signal import argrelextrema

        # 局部高点（阻力位）
        resistance_indices = argrelextrema(high.values, np.greater, order=5)[0]
        resistance_levels = high.iloc[resistance_indices].values[-n_levels:]

        # 局部低点（支撑位）
        support_indices = argrelextrema(low.values, np.less, order=5)[0]
        support_levels = low.iloc[support_indices].values[-n_levels:]

        return {
            "resistance": sorted(resistance_levels, reverse=True),
            "support": sorted(support_levels),
            "nearest_resistance": float(resistance_levels[-1]) if len(resistance_levels) > 0 else 0,
            "nearest_support": float(support_levels[-1]) if len(support_levels) > 0 else 0,
            "current_price": float(close.iloc[-1]),
        }

    def _calculate_momentum(self, data: pd.DataFrame) -> Dict[str, Any]:
        """计算动量指标"""
        close = data["close"]

        # RSI
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        # MACD
        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9).mean()
        histogram = macd_line - signal_line

        return {
            "rsi": float(rsi.iloc[-1]) if len(rsi) > 0 else 50,
            "rsi_status": "overbought" if rsi.iloc[-1] > 70 else "oversold" if rsi.iloc[-1] < 30 else "neutral",
            "macd": float(macd_line.iloc[-1]) if len(macd_line) > 0 else 0,
            "macd_signal": float(signal_line.iloc[-1]) if len(signal_line) > 0 else 0,
            "macd_histogram": float(histogram.iloc[-1]) if len(histogram) > 0 else 0,
            "macd_trend": "bullish" if histogram.iloc[-1] > 0 else "bearish",
        }

    def _detect_regime(self, data: pd.DataFrame) -> str:
        """检测市场状态"""
        # 趋势分析
        trend = self._detect_trend(data)

        # 波动性分析
        volatility = self._calculate_volatility(data)

        # 动量分析
        momentum = self._calculate_momentum(data)

        # 综合判断
        if volatility["level"] == "very_high":
            regime = "volatile"
        elif trend["direction"] == "bullish" and momentum["macd_trend"] == "bullish":
            regime = "trending_up"
        elif trend["direction"] == "bearish" and momentum["macd_trend"] == "bearish":
            regime = "trending_down"
        elif trend["direction"] == "neutral":
            regime = "ranging"
        else:
            regime = "transition"

        return regime

    def _generate_signal(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """生成交易信号"""
        # 综合多个指标生成信号
        score = 0

        # 趋势分数
        if analysis["trend"]["direction"] == "bullish":
            score += 1
        elif analysis["trend"]["direction"] == "bearish":
            score -= 1

        # 动量分数
        if analysis["momentum"]["macd_trend"] == "bullish":
            score += 1
        elif analysis["momentum"]["macd_trend"] == "bearish":
            score -= 1

        # RSI 分数
        rsi = analysis["momentum"]["rsi"]
        if rsi < 30:
            score += 1  # 超卖，买入信号
        elif rsi > 70:
            score -= 1  # 超买，卖出信号

        # 生成最终信号
        if score >= 2:
            action = "strong_buy"
            confidence = min(abs(score) / 3, 1.0)
        elif score == 1:
            action = "buy"
            confidence = 0.6
        elif score == -1:
            action = "sell"
            confidence = 0.6
        elif score <= -2:
            action = "strong_sell"
            confidence = min(abs(score) / 3, 1.0)
        else:
            action = "hold"
            confidence = 0.5

        return {
            "action": action,
            "confidence": confidence,
            "score": score,
        }

    async def _handle_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理任务"""
        task_type = payload.get("task_type")

        if task_type == "analyze_market":
            return await self._analyze_market(payload.get("payload", {}))

        elif task_type == "discover_factors":
            return await self._discover_factors(payload.get("payload", {}))

        else:
            return {
                "status": "error",
                "message": f"Unknown task type: {task_type}",
            }

    async def _handle_emergency_halt(self) -> Dict[str, Any]:
        """处理紧急停止"""
        self.logger.error("🚨 Emergency halt received!")
        return {"status": "success", "message": "Emergency halt acknowledged"}

    async def _handle_message(self, message: Message) -> None:
        """处理接收到的消息"""
        result = await self.process_message(message)

        # 如果需要，发送 ACK
        if message.message_type == MessageType.TASK_ASSIGN:
            if self.message_bus:
                ack = create_ack(self.agent_id, message.sender_id, message, result)
                await self.message_bus.publish(f"agent_{message.sender_id}", ack)

    async def _market_data_update_loop(self) -> None:
        """市场数据更新循环"""
        self.logger.info("🔄 Starting market data update loop")

        while self._running:
            try:
                # 定期更新市场数据（每5分钟）
                await asyncio.sleep(300)

                # 分析 BTC/USDT
                await self._analyze_market({
                    "symbol": "BTC/USDT",
                    "timeframe": "1h",
                    "data_limit": 100,
                })

            except asyncio.CancelledError:
                self.logger.info("⏹️ Market data update loop stopped")
                break
            except Exception as e:
                self.logger.error(f"❌ Error in market data update loop: {e}")

    async def _load_factors(self) -> None:
        """加载已知因子"""
        self.logger.info("📚 Loading known factors...")

        # 基础因子
        self.factors = [
            {
                "factor_id": "momentum_rsi",
                "name": "RSI Momentum",
                "type": "momentum",
                "description": "Relative Strength Index",
                "status": "active",
            },
            {
                "factor_id": "trend_sma",
                "name": "SMA Trend",
                "type": "trend",
                "description": "Simple Moving Average Crossover",
                "status": "active",
            },
            {
                "factor_id": "volatility_atr",
                "name": "ATR Volatility",
                "type": "volatility",
                "description": "Average True Range",
                "status": "active",
            },
        ]

        self.logger.info(f"✅ Loaded {len(self.factors)} factors")

    async def _discover_factors(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """发现新因子"""
        self.logger.info("🔬 Discovering new factors...")

        # TODO: 实现实际的因子发现算法
        # - PCA
        # - Autoencoder
        # - Genetic Algorithm

        return {
            "status": "success",
            "message": "Factor discovery completed",
            "factors_discovered": 0,
        }

    async def _handle_data_update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理数据更新"""
        # 市场数据缓存已更新
        return {"status": "success", "message": "Data update acknowledged"}

    # 公共 API
    def get_market_analysis(self, symbol: str, timeframe: str) -> Optional[Dict[str, Any]]:
        """获取市场分析结果"""
        cache_key = f"{symbol}_{timeframe}"
        if cache_key in self.market_cache:
            return self.market_cache[cache_key]["analysis"]
        return None

    def get_factors(self) -> List[Dict]:
        """获取因子列表"""
        return self.factors.copy()

    async def shutdown(self) -> None:
        """关闭研究 Agent"""
        self.logger.info("⏹️ Shutting down Research Agent...")

        if self.data_collector:
            await self.data_collector.close()

        self.logger.info(f"📊 Market cache: {len(self.market_cache)}")
