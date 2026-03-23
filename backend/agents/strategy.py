"""
Strategy Agent - 策略研发专家
"""
import logging
from typing import Dict, Any, List, Optional
import pandas as pd

from .base import Agent
from ..protocol.messages import MessageType, Message, create_ack


class StrategyAgent(Agent):
    """策略研发 Agent - 负责策略创建、优化和回测"""

    def __init__(self, agent_id: str = "strategy_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.strategy_registry: Dict[str, Dict] = {}
        self.message_bus = config.get("message_bus")
        self.active_strategies: List[str] = []

    async def initialize(self) -> None:
        """初始化策略 Agent"""
        self.logger.info("🧠 Initializing Strategy Agent...")

        # 加载策略模板
        await self._load_strategy_templates()

        # 如果有消息总线，订阅频道
        if self.message_bus:
            await self.message_bus.subscribe(f"agent_{self.agent_id}", self._handle_message)

        self.logger.info(f"✅ Strategy Agent initialized with {len(self.strategy_registry)} templates")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"📥 Processing message: {message.message_type.value}")

        try:
            if message.message_type == MessageType.STRATEGY_CREATE:
                return await self._create_strategy(message.payload)

            elif message.message_type == MessageType.STRATEGY_OPTIMIZE:
                return await self._optimize_strategy(message.payload)

            elif message.message_type == MessageType.STRATEGY_BACKTEST:
                return await self._backtest_strategy(message.payload)

            elif message.message_type == MessageType.TASK_ASSIGN:
                return await self._handle_task(message.payload)

            elif message.message_type == MessageType.HEARTBEAT:
                return {"status": "alive", "message": "Strategy agent is alive"}

            elif message.message_type == MessageType.EMERGENCY_HALT:
                return await self._handle_emergency_halt()

            else:
                self.logger.warning(f"⚠️ Unknown message type: {message.message_type.value}")
                return {"status": "error", "message": "Unknown message type"}

        except Exception as e:
            self.logger.error(f"❌ Error processing message: {e}")
            return {"status": "error", "error": str(e)}

    async def _create_strategy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """创建新策略"""
        strategy_type = payload.get("strategy_type", "mean_reversion")
        params = payload.get("params", {})
        strategy_name = payload.get("strategy_name", f"{strategy_type}_v1")

        self.logger.info(f"🔨 Creating strategy: {strategy_name} (type: {strategy_type})")

        # 生成策略 ID
        strategy_id = f"{strategy_type}_{len(self.strategy_registry) + 1:03d}"

        # 获取策略模板
        template_key = f"{strategy_type}_v1"
        template = self.strategy_registry.get(template_key, {})

        # 合并参数
        final_params = {**template.get("params", {}), **params}

        # 创建策略配置
        strategy = {
            "strategy_id": strategy_id,
            "strategy_name": strategy_name,
            "strategy_type": strategy_type,
            "description": template.get("description", ""),
            "params": final_params,
            "status": "created",
            "created_at": pd.Timestamp.now().isoformat(),
            "performance": {},
        }

        # 注册策略
        self.strategy_registry[strategy_id] = strategy
        self.active_strategies.append(strategy_id)

        self.logger.info(f"✅ Strategy created: {strategy_id}")

        return {
            "status": "success",
            "strategy": strategy,
            "message": f"Strategy {strategy_id} created successfully",
        }

    async def _optimize_strategy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """优化策略参数"""
        strategy_id = payload.get("strategy_id")
        optimization_method = payload.get("method", "bayesian")
        n_trials = payload.get("n_trials", 50)

        self.logger.info(f"🔬 Optimizing strategy: {strategy_id} using {optimization_method} ({n_trials} trials)")

        if strategy_id not in self.strategy_registry:
            return {
                "status": "error",
                "message": f"Strategy {strategy_id} not found",
            }

        strategy = self.strategy_registry[strategy_id]

        # 模拟优化过程
        # TODO: 实现实际的优化算法
        # - Bayesian Optimization
        # - Grid Search
        # - Random Search
        # - Genetic Algorithm

        optimized_params = strategy["params"].copy()

        # 模拟优化结果
        if optimization_method == "bayesian":
            optimized_params.update({
                "entry_threshold": 0.12,
                "exit_threshold": 0.48,
            })
        elif optimization_method == "grid":
            optimized_params.update({
                "entry_threshold": 0.15,
                "exit_threshold": 0.45,
            })

        # 更新策略
        strategy["params"] = optimized_params
        strategy["status"] = "optimized"
        strategy["optimized_at"] = pd.Timestamp.now().isoformat()

        self.logger.info(f"✅ Strategy optimized: {strategy_id}")

        return {
            "status": "success",
            "strategy_id": strategy_id,
            "optimized_params": optimized_params,
            "message": f"Strategy {strategy_id} optimized successfully",
        }

    async def _backtest_strategy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """回测策略（请求 Backtest Agent 执行）"""
        strategy = payload.get("strategy")

        if not strategy:
            return {
                "status": "error",
                "message": "Strategy not provided",
            }

        self.logger.info(f"📊 Requesting backtest for strategy: {strategy['strategy_id']}")

        # 创建回测任务
        backtest_task = {
            "task_type": "backtest",
            "target_agent": "backtest_agent",
            "payload": payload,
        }

        # 如果有消息总线，转发给 Backtest Agent
        if self.message_bus:
            from ..protocol.messages import create_message
            task_message = create_message(
                MessageType.TASK_ASSIGN,
                self.agent_id,
                "backtest_agent",
                backtest_task,
            )
            await self.message_bus.publish("agent_backtest_agent", task_message)

        return {
            "status": "success",
            "backtest_id": f"bt_{strategy['strategy_id']}",
            "message": f"Backtest request sent for strategy {strategy['strategy_id']}",
        }

    async def _handle_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理任务"""
        task_type = payload.get("task_type")

        if task_type == "create_strategy":
            return await self._create_strategy(payload.get("payload", {}))

        elif task_type == "optimize_strategy":
            return await self._optimize_strategy(payload.get("payload", {}))

        elif task_type == "backtest_strategy":
            return await self._backtest_strategy(payload.get("payload", {}))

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
        if message.message_type in [MessageType.TASK_ASSIGN, MessageType.STRATEGY_CREATE]:
            if self.message_bus:
                ack = create_ack(self.agent_id, message.sender_id, message, result)
                await self.message_bus.publish(f"agent_{message.sender_id}", ack)

    async def _load_strategy_templates(self) -> None:
        """加载策略模板"""
        self.logger.info("📚 Loading strategy templates...")

        # Mean Reversion 模板
        self.strategy_registry["mean_reversion_v1"] = {
            "strategy_id": "mean_reversion_v1",
            "strategy_name": "Bollinger Bands Mean Reversion",
            "strategy_type": "mean_reversion",
            "description": "基于布林带的均值回归策略，当价格触及上下轨时进行反向交易",
            "params": {
                "period": 20,
                "std_dev": 2.0,
                "entry_threshold": 0.1,
                "exit_threshold": 0.5,
                "position_size": 0.1,
                "leverage": 1.0,
            },
            "status": "template",
        }

        # Momentum 模板
        self.strategy_registry["momentum_v1"] = {
            "strategy_id": "momentum_v1",
            "strategy_name": "RSI Momentum",
            "strategy_type": "momentum",
            "description": "基于RSI的动量策略，超卖区买入，超买区卖出",
            "params": {
                "rsi_period": 14,
                "overbought": 70,
                "oversold": 30,
                "entry_threshold": 5,
                "exit_threshold": 5,
                "position_size": 0.1,
                "leverage": 1.0,
            },
            "status": "template",
        }

        # Grid Trading 模板
        self.strategy_registry["grid_v1"] = {
            "strategy_id": "grid_v1",
            "strategy_name": "Static Grid Trading",
            "strategy_type": "grid_trading",
            "description": "静态网格交易策略，在震荡市场中获利",
            "params": {
                "grid_count": 10,
                "upper_price": 60000,
                "lower_price": 40000,
                "grid_spacing": 2000,
                "grid_amount": 0.001,
                "leverage": 1.0,
            },
            "status": "template",
        }

        # Breakout 模板
        self.strategy_registry["breakout_v1"] = {
            "strategy_id": "breakout_v1",
            "strategy_name": "Price Breakout",
            "strategy_type": "breakout",
            "description": "价格突破策略，突破阻力位买入，跌破支撑位卖出",
            "params": {
                "lookback_period": 20,
                "threshold": 0.02,
                "stop_loss": 0.02,
                "take_profit": 0.05,
                "position_size": 0.1,
                "leverage": 2.0,
            },
            "status": "template",
        }

        self.logger.info(f"✅ Loaded {len(self.strategy_registry)} strategy templates")

    # 公共 API
    def get_strategy(self, strategy_id: str) -> Optional[Dict[str, Any]]:
        """获取策略"""
        return self.strategy_registry.get(strategy_id)

    def list_strategies(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """列出策略"""
        strategies = list(self.strategy_registry.values())
        if status:
            strategies = [s for s in strategies if s.get("status") == status]
        return strategies

    def get_active_strategies(self) -> List[str]:
        """获取活跃策略"""
        return self.active_strategies.copy()

    async def shutdown(self) -> None:
        """关闭策略 Agent"""
        self.logger.info("⏹️ Shutting down Strategy Agent...")
        self.logger.info(f"📊 Active strategies: {len(self.active_strategies)}")
