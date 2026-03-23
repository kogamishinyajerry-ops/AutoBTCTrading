"""
Backtest Agent - 回测专家
高性能回测引擎
"""
import logging
import time
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

from .base import Agent
from ..protocol.messages import MessageType, Message, create_ack


class BacktestAgent(Agent):
    """回测 Agent - 负责策略回测与性能评估"""

    def __init__(self, agent_id: str = "backtest_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.message_bus = config.get("message_bus")
        self.backtest_results: Dict[str, Dict] = {}
        self.performance_cache: Dict[str, float] = {}  # strategy_id -> sharpe_ratio

    async def initialize(self) -> None:
        """初始化回测 Agent"""
        self.logger.info("📊 Initializing Backtest Agent...")

        # 如果有消息总线，订阅频道
        if self.message_bus:
            await self.message_bus.subscribe(f"agent_{self.agent_id}", self._handle_message)

        self.logger.info("✅ Backtest Agent initialized")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"📥 Processing message: {message.message_type.value}")

        try:
            if message.message_type == MessageType.BACKTEST_REQUEST:
                return await self._backtest(message.payload)

            elif message.message_type == MessageType.TASK_ASSIGN:
                return await self._handle_task(message.payload)

            elif message.message_type == MessageType.HEARTBEAT:
                return {"status": "alive", "message": "Backtest agent is alive"}

            elif message.message_type == MessageType.EMERGENCY_HALT:
                return await self._handle_emergency_halt()

            else:
                self.logger.warning(f"⚠️ Unknown message type: {message.message_type.value}")
                return {"status": "error", "message": "Unknown message type"}

        except Exception as e:
            self.logger.error(f"❌ Error processing message: {e}")
            return {"status": "error", "error": str(e)}

    async def _backtest(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """执行回测"""
        strategy = payload.get("strategy")
        data = payload.get("data")

        if not strategy:
            return {
                "status": "error",
                "message": "Strategy not provided",
            }

        strategy_id = strategy["strategy_id"]
        self.logger.info(f"📊 Backtesting strategy: {strategy_id}")

        # 如果没有提供数据，生成模拟数据
        if data is None or (isinstance(data, pd.DataFrame) and len(data) == 0):
            self.logger.info("⚠️ No data provided, generating synthetic data")
            data = self._generate_synthetic_data(n_ticks=10000)

        # 执行回测
        start_time = time.time()

        try:
            result = await self._run_backtest(strategy, data)

            elapsed = time.time() - start_time
            ticks_per_second = len(data) / elapsed if elapsed > 0 else 0

            self.logger.info(f"✅ Backtest completed: Sharpe={result['metrics']['sharpe_ratio']:.2f}, Speed={ticks_per_second:.0f} ticks/s")

            # 缓存结果
            self.backtest_results[strategy_id] = result
            self.performance_cache[strategy_id] = result["metrics"]["sharpe_ratio"]

            return {
                "status": "success",
                "result": result,
                "performance": {
                    "ticks_per_second": ticks_per_second,
                    "elapsed_time": elapsed,
                },
            }

        except Exception as e:
            self.logger.error(f"❌ Backtest failed: {e}")
            return {
                "status": "error",
                "error": str(e),
            }

    async def _run_backtest(self, strategy: Dict[str, Any], data: pd.DataFrame) -> Dict[str, Any]:
        """实际运行回测"""
        strategy_id = strategy["strategy_id"]
        strategy_type = strategy.get("strategy_type", "mean_reversion")
        params = strategy.get("params", {})

        # 初始化回测状态
        capital = 100000.0  # 初始资金
        position = 0.0  # 当前仓位
        equity = [capital]
        trades = []

        # 策略特定参数
        if strategy_type == "mean_reversion":
            period = params.get("period", 20)
            std_dev = params.get("std_dev", 2.0)

        elif strategy_type == "momentum":
            rsi_period = params.get("rsi_period", 14)
            overbought = params.get("overbought", 70)
            oversold = params.get("oversold", 30)

        elif strategy_type == "grid_trading":
            upper_price = params.get("upper_price", 60000)
            lower_price = params.get("lower_price", 40000)
            grid_count = params.get("grid_count", 10)

        else:
            # 默认参数
            period = 20

        # 模拟回测
        for i in range(1, len(data)):
            price = data.iloc[i]["close"]

            # 策略逻辑
            if strategy_type == "mean_reversion":
                # 简单的均值回归逻辑
                if i >= period:
                    rolling_mean = data["close"].iloc[i-period:i].mean()
                    rolling_std = data["close"].iloc[i-period:i].std()

                    upper_band = rolling_mean + std_dev * rolling_std
                    lower_band = rolling_mean - std_dev * rolling_std

                    if price > upper_band and position > 0:
                        # 卖出
                        profit = (price - data.iloc[i-1]["close"]) * position
                        capital += profit
                        position = 0
                        trades.append({
                            "type": "sell",
                            "price": price,
                            "amount": position,
                            "time": data.iloc[i]["timestamp"],
                        })

                    elif price < lower_band and position == 0:
                        # 买入
                        amount = capital * params.get("position_size", 0.1) / price
                        position = amount
                        capital -= amount * price
                        trades.append({
                            "type": "buy",
                            "price": price,
                            "amount": amount,
                            "time": data.iloc[i]["timestamp"],
                        })

            elif strategy_type == "momentum":
                # 简单的动量逻辑
                pass

            # 计算权益
            current_equity = capital + position * price
            equity.append(current_equity)

        # 计算最终权益
        final_price = data.iloc[-1]["close"]
        final_equity = capital + position * final_price

        # 计算性能指标
        returns = pd.Series(equity).pct_change().dropna()

        total_return = (final_equity - 100000.0) / 100000.0
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252 * 24 * 60) if returns.std() > 0 else 0.0
        max_drawdown = (pd.Series(equity).cummax() - pd.Series(equity)).max() / pd.Series(equity).cummax().max()

        win_trades = sum(1 for t in trades if t.get("profit", 0) > 0)
        loss_trades = len(trades) - win_trades
        win_rate = win_trades / len(trades) if trades else 0

        return {
            "backtest_id": f"bt_{strategy_id}_{int(time.time())}",
            "strategy_id": strategy_id,
            "metrics": {
                "total_return": total_return,
                "sharpe_ratio": sharpe_ratio,
                "max_drawdown": max_drawdown,
                "win_rate": win_rate,
                "total_trades": len(trades),
                "win_trades": win_trades,
                "loss_trades": loss_trades,
            },
            "equity_curve": equity,
            "trades": trades,
            "duration": f"{len(data)} ticks",
        }

    def _generate_synthetic_data(self, n_ticks: int = 10000) -> pd.DataFrame:
        """生成模拟数据"""
        np.random.seed(42)

        timestamps = pd.date_range("2024-01-01", periods=n_ticks, freq="1min")
        base_price = 50000.0

        # 随机游走
        returns = np.random.normal(0, 0.001, n_ticks)
        prices = base_price * (1 + returns).cumprod()

        data = pd.DataFrame({
            "timestamp": timestamps,
            "open": prices,
            "high": prices * (1 + np.random.uniform(0, 0.002, n_ticks)),
            "low": prices * (1 - np.random.uniform(0, 0.002, n_ticks)),
            "close": prices,
            "volume": np.random.randint(100, 1000, n_ticks),
        })

        return data

    async def _handle_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理任务"""
        task_type = payload.get("task_type")

        if task_type == "backtest":
            return await self._backtest(payload.get("payload", {}))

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

    # 公共 API
    def get_backtest_result(self, backtest_id: str) -> Optional[Dict[str, Any]]:
        """获取回测结果"""
        for result in self.backtest_results.values():
            if result.get("backtest_id") == backtest_id:
                return result
        return None

    def get_strategy_performance(self, strategy_id: str) -> Optional[float]:
        """获取策略性能"""
        return self.performance_cache.get(strategy_id)

    async def shutdown(self) -> None:
        """关闭回测 Agent"""
        self.logger.info("⏹️ Shutting down Backtest Agent...")
        self.logger.info(f"📊 Backtest results: {len(self.backtest_results)}")
