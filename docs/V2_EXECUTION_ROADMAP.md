# AutoBTCTrading V2: Execution Roadmap
## 从架构到盈利 - 12 个月执行路线

---

## 🎯 总体目标

**12 个月内实现全自动、多策略、盈利的量化交易系统**

```
Timeline:
Month 1-3:  Phase 1 - Infrastructure (基础设施)
Month 4-6:  Phase 2 - Strategy System (策略系统)
Month 7-9:  Phase 3 - Live Trading (实盘交易)
Month 10-12: Phase 4 - Optimization (优化盈利)
```

---

## 📅 Month 1: Foundation Setup

### Week 1: 项目结构与 Agent 基类

**任务**:
```bash
# 1. 创建目录结构
cd D:\ydj\AutoBTCTrading
mkdir -p backend/agents backend/protocol workflows
mkdir -p backend/strategies/templates
mkdir -p backend/backtest backend/research
mkdir -p backend/risk backend/monitoring

# 2. 创建 Agent 基类
cat > backend/agents/base.py << 'EOF'
"""
Agent 基类 - 所有 Agents 的基础接口
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import logging
import asyncio

class Agent(ABC):
    """Agent 抽象基类"""

    def __init__(self, agent_id: str, config: Dict[str, Any]):
        self.agent_id = agent_id
        self.config = config
        self.logger = logging.getLogger(f"Agent.{agent_id}")
        self._running = False

    @abstractmethod
    async def initialize(self) -> None:
        """初始化 Agent - 加载模型、配置等"""

    @abstractmethod
    async def process_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """处理消息 - Agent 的主要工作循环"""

    @abstractmethod
    async def shutdown(self) -> None:
        """优雅关闭 Agent - 清理资源"""

    async def start(self) -> None:
        """启动 Agent"""
        self._running = True
        await self.initialize()
        self.logger.info(f"Agent {self.agent_id} started")

    async def stop(self) -> None:
        """停止 Agent"""
        self._running = False
        await self.shutdown()
        self.logger.info(f"Agent {self.agent_id} stopped")
EOF

# 3. 创建消息协议
cat > backend/protocol/messages.py << 'EOF'
"""
Agent 间通信消息协议
"""
from enum import Enum
from typing import Any, Dict, Optional
from dataclasses import dataclass, asdict
import json

class MessageType(Enum):
    """消息类型枚举"""
    # Coordinator → Agents
    TASK_ASSIGN = "task_assign"
    AGENT_START = "agent_start"
    AGENT_STOP = "agent_stop"
    EMERGENCY_HALT = "emergency_halt"

    # Strategy Agent
    STRATEGY_CREATE = "strategy_create"
    STRATEGY_OPTIMIZE = "strategy_optimize"
    STRATEGY_BACKTEST = "strategy_backtest"
    STRATEGY_READY = "strategy_ready"

    # Backtest Agent
    BACKTEST_REQUEST = "backtest_request"
    BACKTEST_RESULT = "backtest_result"
    BACKTEST_ERROR = "backtest_error"

    # Execution Agent
    EXECUTE_ORDER = "execute_order"
    ORDER_FILLED = "order_filled"
    ORDER_REJECTED = "order_rejected"

    # Risk Agent
    RISK_CHECK = "risk_check"
    RISK_ALERT = "risk_alert"
    RISK_APPROVED = "risk_approved"
    RISK_REJECTED = "risk_rejected"

    # Research Agent
    MARKET_ANALYSIS = "market_analysis"
    FACTOR_DISCOVERED = "factor_discovered"

    # Monitoring Agent
    HEALTH_CHECK = "health_check"
    ALERT = "alert"
    METRICS_REPORT = "metrics_report"


@dataclass
class Message:
    """标准消息格式"""
    message_type: MessageType
    sender_id: str
    recipient_id: Optional[str]  # None = broadcast
    payload: Dict[str, Any]
    timestamp: float  # Unix timestamp
    correlation_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "message_type": self.message_type.value,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "correlation_id": self.correlation_id,
        }

    def to_json(self) -> str:
        """转换为 JSON"""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """从字典创建"""
        return cls(
            message_type=MessageType(data["message_type"]),
            sender_id=data["sender_id"],
            recipient_id=data.get("recipient_id"),
            payload=data["payload"],
            timestamp=data["timestamp"],
            correlation_id=data.get("correlation_id"),
        )
EOF
```

**交付物**:
- `backend/agents/base.py` - Agent 基类
- `backend/protocol/messages.py` - 消息协议

---

### Week 2: Redis 通信层

**任务**:
```python
# backend/protocol/redis_bus.py
"""
Redis Pub/Sub 消息总线 - Agent 间通信基础设施
"""
import asyncio
import json
import logging
from typing import Callable, Dict, Optional
import redis.asyncio as redis
from .messages import Message, MessageType

class RedisMessageBus:
    """Redis 消息总线"""

    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        self.redis_url = redis_url
        self.redis_client: Optional[redis.Redis] = None
        self.subscribers: Dict[str, Callable] = {}
        self.logger = logging.getLogger("RedisMessageBus")

    async def connect(self) -> None:
        """连接到 Redis"""
        self.redis_client = redis.from_url(self.redis_url)
        await self.redis_client.ping()
        self.logger.info(f"Connected to Redis at {self.redis_url}")

    async def disconnect(self) -> None:
        """断开 Redis 连接"""
        if self.redis_client:
            await self.redis_client.close()
            self.logger.info("Disconnected from Redis")

    async def publish(self, channel: str, message: Message) -> None:
        """发布消息到频道"""
        if not self.redis_client:
            raise RuntimeError("Redis client not connected")

        message_json = message.to_json()
        await self.redis_client.publish(channel, message_json)
        self.logger.debug(f"Published to {channel}: {message.message_type.value}")

    async def subscribe(self, channel: str, handler: Callable[[Message], None]) -> None:
        """订阅频道并注册处理器"""
        if not self.redis_client:
            raise RuntimeError("Redis client not connected")

        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe(channel)

        async def listen():
            async for msg in pubsub.listen():
                if msg["type"] == "message":
                    try:
                        message_data = json.loads(msg["data"])
                        message = Message.from_dict(message_data)
                        await handler(message)
                    except Exception as e:
                        self.logger.error(f"Error processing message: {e}")

        # 启动监听任务
        asyncio.create_task(listen())
        self.logger.info(f"Subscribed to channel: {channel}")

    async def request_response(self, channel: str, message: Message, timeout: float = 5.0) -> Message:
        """请求-响应模式"""
        response_channel = f"{channel}_response_{message.correlation_id}"
        response_future = asyncio.Future()

        async def response_handler(msg: Message):
            if not response_future.done():
                response_future.set_result(msg)

        await self.subscribe(response_channel, response_handler)
        await self.publish(channel, message)

        try:
            response = await asyncio.wait_for(response_future, timeout=timeout)
            return response
        except asyncio.TimeoutError:
            raise TimeoutError(f"No response within {timeout} seconds")
EOF
```

**交付物**:
- `backend/protocol/redis_bus.py` - Redis 通信层

---

### Week 3: Temporal 工作流引擎

**任务**:
```bash
# 1. 安装 Temporal
pip install temporalio

# 2. 创建 Temporal 工作流
cat > backend/workflows/coordinator.py << 'EOF'
"""
Temporal Coordinator 工作流 - Agent 任务编排
"""
from datetime import timedelta
from typing import Optional
import logging

from temporalio import workflow
from temporalio.common import RetryPolicy

logger = logging.getLogger(__name__)


@workflow.defn
class StrategyResearchWorkflow:
    """策略研发工作流"""

    @workflow.run
    async def run(self, strategy_type: str, timeframe: str) -> dict:
        """执行策略研发流程"""

        logger.info(f"Starting strategy research: {strategy_type}, timeframe: {timeframe}")

        # 1. Research Agent 收集数据
        market_data = await workflow.execute_activity(
            collect_market_data,
            args=[strategy_type, timeframe],
            start_to_close_timeout=timedelta(minutes=30),
            retry_policy=RetryPolicy(max_attempts=3),
        )

        # 2. Strategy Agent 创建策略
        strategy = await workflow.execute_activity(
            create_strategy,
            args=[strategy_type, market_data],
            start_to_close_timeout=timedelta(minutes=10),
        )

        # 3. Backtest Agent 回测策略
        backtest_result = await workflow.execute_activity(
            backtest_strategy,
            args=[strategy],
            start_to_close_timeout=timedelta(minutes=60),
        )

        # 4. Risk Agent 评估风险
        risk_assessment = await workflow.execute_activity(
            assess_risk,
            args=[strategy, backtest_result],
            start_to_close_timeout=timedelta(minutes=10),
        )

        # 5. 返回结果
        return {
            "strategy": strategy,
            "backtest_result": backtest_result,
            "risk_assessment": risk_assessment,
        }


@workflow.defn
class DailyTradingWorkflow:
    """每日交易工作流"""

    @workflow.run
    async def run(self) -> dict:
        """执行每日交易流程"""

        logger.info("Starting daily trading workflow")

        # 1. Research Agent 市场分析
        market_signal = await workflow.execute_activity(
            analyze_market,
            start_to_close_timeout=timedelta(minutes=5),
        )

        # 2. Strategy Agent 生成交易信号
        trading_signals = await workflow.execute_activity(
            generate_signals,
            args=[market_signal],
            start_to_close_timeout=timedelta(seconds=30),
        )

        # 3. Risk Agent 检查风险
        for signal in trading_signals:
            risk_check = await workflow.execute_activity(
                check_risk,
                args=[signal],
                start_to_close_timeout=timedelta(seconds=5),
            )

            if not risk_check["approved"]:
                logger.warning(f"Signal rejected: {signal['id']}")
                continue

            # 4. Execution Agent 执行订单
            execution_result = await workflow.execute_activity(
                execute_order,
                args=[signal],
                start_to_close_timeout=timedelta(seconds=10),
            )

            logger.info(f"Order executed: {execution_result['order_id']}")

        return {"signals_processed": len(trading_signals)}


# Activities
async def collect_market_data(strategy_type: str, timeframe: str) -> dict:
    """收集市场数据"""
    logger.info(f"Collecting market data for {strategy_type}")
    # TODO: 实现
    return {"data": "market_data"}


async def create_strategy(strategy_type: str, market_data: dict) -> dict:
    """创建策略"""
    logger.info(f"Creating strategy: {strategy_type}")
    # TODO: 实现
    return {"strategy_id": "strat_001", "params": {}}


async def backtest_strategy(strategy: dict) -> dict:
    """回测策略"""
    logger.info(f"Backtesting strategy: {strategy['strategy_id']}")
    # TODO: 实现
    return {"sharpe": 2.5, "max_dd": 0.15}


async def assess_risk(strategy: dict, backtest_result: dict) -> dict:
    """评估风险"""
    logger.info(f"Assessing risk for: {strategy['strategy_id']}")
    # TODO: 实现
    return {"approved": True, "risk_score": 0.7}


async def analyze_market() -> dict:
    """分析市场"""
    logger.info("Analyzing market")
    # TODO: 实现
    return {"trend": "bullish", "volatility": "high"}


async def generate_signals(market_signal: dict) -> list:
    """生成交易信号"""
    logger.info(f"Generating signals: {market_signal}")
    # TODO: 实现
    return [{"id": "sig_001", "type": "buy", "symbol": "BTC/USDT"}]


async def check_risk(signal: dict) -> dict:
    """检查风险"""
    logger.info(f"Checking risk for: {signal['id']}")
    # TODO: 实现
    return {"approved": True}


async def execute_order(signal: dict) -> dict:
    """执行订单"""
    logger.info(f"Executing order: {signal['id']}")
    # TODO: 实现
    return {"order_id": "ord_001", "status": "filled"}
EOF
```

**交付物**:
- `backend/workflows/coordinator.py` - Temporal 工作流

---

### Week 4: 集成与测试

**任务**:
```bash
# 1. 创建测试套件
cat > backend/tests/test_agents.py << 'EOF'
"""
Agent 基础功能测试
"""
import pytest
import asyncio
from backend.agents.base import Agent
from backend.protocol.messages import Message, MessageType


class MockAgent(Agent):
    """测试用 Mock Agent"""

    async def initialize(self):
        self.logger.info("Mock agent initialized")

    async def process_message(self, message):
        return {"status": "processed", "message_type": message.message_type.value}

    async def shutdown(self):
        self.logger.info("Mock agent shutdown")


@pytest.mark.asyncio
async def test_agent_lifecycle():
    """测试 Agent 生命周期"""
    agent = MockAgent("test_agent", {})
    await agent.start()
    await agent.stop()


@pytest.mark.asyncio
async def test_message_protocol():
    """测试消息协议"""
    message = Message(
        message_type=MessageType.STRATEGY_CREATE,
        sender_id="coordinator",
        recipient_id="strategy_agent",
        payload={"strategy_type": "mean_reversion"},
        timestamp=1234567890.0,
    )

    message_dict = message.to_dict()
    restored = Message.from_dict(message_dict)

    assert restored.message_type == MessageType.STRATEGY_CREATE
    assert restored.sender_id == "coordinator"
EOF

# 2. 运行测试
pytest backend/tests/test_agents.py -v
```

**交付物**:
- `backend/tests/test_agents.py` - 测试套件
- 所有测试通过 ✅

---

## 📅 Month 2: Core Agents Implementation

### Week 5: Strategy Agent

**任务**:
```python
# backend/agents/strategy.py
"""
Strategy Agent - 策略研发专家
"""
import logging
from typing import Dict, Any, List
import pandas as pd
from backend.agents.base import Agent
from backend.protocol.messages import MessageType, Message


class StrategyAgent(Agent):
    """策略研发 Agent"""

    def __init__(self, agent_id: str = "strategy_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.strategy_registry: Dict[str, Dict] = {}

    async def initialize(self) -> None:
        """初始化策略模板库"""
        self.logger.info("Initializing strategy templates...")
        await self._load_strategy_templates()
        self.logger.info(f"Loaded {len(self.strategy_registry)} strategy templates")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"Processing message: {message.message_type.value}")

        if message.message_type == MessageType.STRATEGY_CREATE:
            return await self._create_strategy(message.payload)

        elif message.message_type == MessageType.STRATEGY_OPTIMIZE:
            return await self._optimize_strategy(message.payload)

        elif message.message_type == MessageType.STRATEGY_BACKTEST:
            return await self._backtest_strategy(message.payload)

        else:
            self.logger.warning(f"Unknown message type: {message.message_type.value}")
            return {"status": "error", "message": "Unknown message type"}

    async def _create_strategy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """创建新策略"""
        strategy_type = payload.get("strategy_type", "mean_reversion")
        params = payload.get("params", {})

        self.logger.info(f"Creating strategy: {strategy_type}")

        # 生成策略 ID
        strategy_id = f"{strategy_type}_{len(self.strategy_registry):03d}"

        # 创建策略配置
        strategy = {
            "strategy_id": strategy_id,
            "strategy_type": strategy_type,
            "params": params,
            "status": "created",
            "created_at": pd.Timestamp.now().isoformat(),
        }

        # 注册策略
        self.strategy_registry[strategy_id] = strategy

        self.logger.info(f"Strategy created: {strategy_id}")

        return {"status": "success", "strategy": strategy}

    async def _optimize_strategy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """优化策略参数"""
        strategy_id = payload.get("strategy_id")
        optimization_method = payload.get("method", "bayesian")

        self.logger.info(f"Optimizing strategy: {strategy_id} using {optimization_method}")

        # TODO: 实现参数优化逻辑
        # - Bayesian Optimization
        # - Grid Search
        # - Random Search
        # - Genetic Algorithm

        return {"status": "success", "optimized_params": {}}

    async def _backtest_strategy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """回测策略（轻量级）"""
        # 实际回测由 Backtest Agent 执行
        strategy = payload.get("strategy")
        data = payload.get("data")

        self.logger.info(f"Requesting backtest for strategy: {strategy['strategy_id']}")

        # 转发给 Backtest Agent
        # TODO: 实现 Agent 间通信

        return {"status": "success", "backtest_id": "bt_001"}

    async def _load_strategy_templates(self) -> None:
        """加载策略模板"""
        # Mean Reversion 模板
        self.strategy_registry["mean_reversion_v1"] = {
            "strategy_id": "mean_reversion_v1",
            "strategy_type": "mean_reversion",
            "description": "Bollinger Bands Mean Reversion",
            "params": {
                "period": 20,
                "std_dev": 2.0,
                "entry_threshold": 0.1,
                "exit_threshold": 0.5,
            },
            "status": "template",
        }

        # Momentum 模板
        self.strategy_registry["momentum_v1"] = {
            "strategy_id": "momentum_v1",
            "strategy_type": "momentum",
            "description": "RSI Momentum",
            "params": {
                "rsi_period": 14,
                "overbought": 70,
                "oversold": 30,
                "entry_threshold": 5,
            },
            "status": "template",
        }
EOF
```

---

### Week 6: Backtest Agent

**任务**:
```python
# backend/agents/backtest.py
"""
Backtest Agent - 回测专家
"""
import logging
from typing import Dict, Any
import pandas as pd
import numpy as np
from backend.agents.base import Agent
from backend.protocol.messages import MessageType, Message


class BacktestAgent(Agent):
    """回测 Agent"""

    def __init__(self, agent_id: str = "backtest_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})

    async def initialize(self) -> None:
        """初始化回测引擎"""
        self.logger.info("Initializing backtest engine...")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"Processing message: {message.message_type.value}")

        if message.message_type == MessageType.BACKTEST_REQUEST:
            return await self._backtest(message.payload)

        else:
            self.logger.warning(f"Unknown message type: {message.message_type.value}")
            return {"status": "error", "message": "Unknown message type"}

    async def _backtest(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """执行回测"""
        strategy = payload.get("strategy")
        data = payload.get("data")

        self.logger.info(f"Backtesting strategy: {strategy['strategy_id']}")

        # 模拟回测结果
        # TODO: 实现实际回测逻辑
        result = {
            "backtest_id": "bt_001",
            "strategy_id": strategy["strategy_id"],
            "metrics": {
                "total_return": 0.45,
                "sharpe_ratio": 2.5,
                "max_drawdown": 0.15,
                "win_rate": 0.55,
                "profit_factor": 1.8,
            },
            "trades": 150,
            "duration": "90 days",
        }

        self.logger.info(f"Backtest completed: Sharpe={result['metrics']['sharpe_ratio']}")

        return {"status": "success", "result": result}
EOF
```

---

### Week 7: Execution Agent

**任务**:
```python
# backend/agents/execution.py
"""
Execution Agent - 交易执行专家
"""
import logging
from typing import Dict, Any, List
from backend.agents.base import Agent
from backend.protocol.messages import MessageType, Message


class ExecutionAgent(Agent):
    """交易执行 Agent"""

    def __init__(self, agent_id: str = "execution_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.execution_mode = config.get("execution_mode", "paper")  # paper | live
        self.open_orders: Dict[str, Dict] = {}

    async def initialize(self) -> None:
        """初始化执行引擎"""
        self.logger.info(f"Initializing execution engine (mode: {self.execution_mode})...")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"Processing message: {message.message_type.value}")

        if message.message_type == MessageType.EXECUTE_ORDER:
            return await self._execute_order(message.payload)

        elif message.message_type == MessageType.EMERGENCY_HALT:
            return await self._emergency_halt()

        else:
            self.logger.warning(f"Unknown message type: {message.message_type.value}")
            return {"status": "error", "message": "Unknown message type"}

    async def _execute_order(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """执行订单"""
        order_type = payload.get("order_type", "market")
        symbol = payload.get("symbol", "BTC/USDT")
        side = payload.get("side", "buy")
        amount = payload.get("amount", 0.001)
        price = payload.get("price", None)

        self.logger.info(f"Executing {order_type} {side} order: {symbol} @ {amount}")

        if self.execution_mode == "paper":
            # Paper Trading 模拟
            order_result = self._simulate_order(payload)
        else:
            # 实盘交易
            order_result = await self._execute_live_order(payload)

        return {"status": "success", "order": order_result}

    def _simulate_order(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """模拟订单（Paper Trading）"""
        import time
        order_id = f"ord_{int(time.time() * 1000)}"

        return {
            "order_id": order_id,
            "symbol": payload["symbol"],
            "side": payload["side"],
            "amount": payload["amount"],
            "price": payload.get("price", 0),
            "status": "filled",
            "filled_at": time.time(),
        }

    async def _execute_live_order(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """执行实盘订单"""
        # TODO: 集成 CCXT Pro
        self.logger.warning("Live trading not implemented yet")
        raise NotImplementedError("Live trading not implemented")

    async def _emergency_halt(self) -> Dict[str, Any]:
        """紧急停止"""
        self.logger.error("EMERGENCY HALT triggered!")
        # TODO: 取消所有未成交订单
        return {"status": "success", "message": "Emergency halt executed"}
EOF
```

---

### Week 8: Risk Agent

**任务**:
```python
# backend/agents/risk.py
"""
Risk Agent - 风险控制专家
"""
import logging
from typing import Dict, Any
from backend.agents.base import Agent
from backend.protocol.messages import MessageType, Message


class RiskAgent(Agent):
    """风险控制 Agent"""

    def __init__(self, agent_id: str = "risk_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.risk_limits = config.get("risk_limits", {})

    async def initialize(self) -> None:
        """初始化风险控制"""
        self.logger.info("Initializing risk controls...")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"Processing message: {message.message_type.value}")

        if message.message_type == MessageType.RISK_CHECK:
            return await self._check_risk(message.payload)

        elif message.message_type == MessageType.EMERGENCY_HALT:
            return await self._trigger_emergency_halt()

        else:
            self.logger.warning(f"Unknown message type: {message.message_type.value}")
            return {"status": "error", "message": "Unknown message type"}

    async def _check_risk(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """检查风险"""
        signal = payload.get("signal")
        amount = payload.get("amount", 0)
        leverage = payload.get("leverage", 1)

        self.logger.info(f"Checking risk for signal: {signal['id']}")

        # 风险检查逻辑
        approved = True
        reasons = []

        # 检查单笔交易限制
        max_position = self.risk_limits.get("max_position_size", 0.1)
        if amount > max_position:
            approved = False
            reasons.append(f"Position size {amount} exceeds limit {max_position}")

        # 检查杠杆限制
        max_leverage = self.risk_limits.get("max_leverage", 5)
        if leverage > max_leverage:
            approved = False
            reasons.append(f"Leverage {leverage} exceeds limit {max_leverage}")

        self.logger.info(f"Risk check result: {'APPROVED' if approved else 'REJECTED'}")

        return {
            "status": "success",
            "approved": approved,
            "reasons": reasons,
        }

    async def _trigger_emergency_halt(self) -> Dict[str, Any]:
        """触发紧急停止"""
        self.logger.error("EMERGENCY HALT triggered!")
        # TODO: 通知所有 Agent 停止
        return {"status": "success", "message": "Emergency halt triggered"}
EOF
```

---

## 📅 Month 3: Integration & Testing

### Week 9: Agent 协作测试

**任务**:
```python
# backend/tests/test_agent_collaboration.py
"""
Agent 协作测试
"""
import pytest
import asyncio
from backend.agents.strategy import StrategyAgent
from backend.agents.backtest import BacktestAgent
from backend.agents.execution import ExecutionAgent
from backend.agents.risk import RiskAgent
from backend.protocol.messages import Message, MessageType


@pytest.mark.asyncio
async def test_strategy_research_workflow():
    """测试策略研发工作流"""
    # 初始化 Agents
    strategy_agent = StrategyAgent("strategy_agent", {})
    backtest_agent = BacktestAgent("backtest_agent", {})

    await strategy_agent.start()
    await backtest_agent.start()

    try:
        # 1. Strategy Agent 创建策略
        create_message = Message(
            message_type=MessageType.STRATEGY_CREATE,
            sender_id="coordinator",
            recipient_id="strategy_agent",
            payload={"strategy_type": "mean_reversion"},
            timestamp=1234567890.0,
        )

        create_result = await strategy_agent.process_message(create_message)
        assert create_result["status"] == "success"
        strategy = create_result["strategy"]
        assert strategy["strategy_id"].startswith("mean_reversion")

        # 2. Strategy Agent 请求回测
        backtest_message = Message(
            message_type=MessageType.BACKTEST_REQUEST,
            sender_id="strategy_agent",
            recipient_id="backtest_agent",
            payload={"strategy": strategy, "data": {}},
            timestamp=1234567891.0,
        )

        backtest_result = await backtest_agent.process_message(backtest_message)
        assert backtest_result["status"] == "success"
        assert "result" in backtest_result

    finally:
        await strategy_agent.stop()
        await backtest_agent.stop()


@pytest.mark.asyncio
async def test_risk_control_workflow():
    """测试风险控制工作流"""
    risk_agent = RiskAgent("risk_agent", {
        "risk_limits": {
            "max_position_size": 0.01,
            "max_leverage": 3,
        }
    })

    await risk_agent.start()

    try:
        # 正常信号
        normal_signal = Message(
            message_type=MessageType.RISK_CHECK,
            sender_id="execution_agent",
            recipient_id="risk_agent",
            payload={
                "signal": {"id": "sig_001"},
                "amount": 0.005,
                "leverage": 2,
            },
            timestamp=1234567890.0,
        )

        result = await risk_agent.process_message(normal_signal)
        assert result["approved"] == True

        # 超限信号
        excess_signal = Message(
            message_type=MessageType.RISK_CHECK,
            sender_id="execution_agent",
            recipient_id="risk_agent",
            payload={
                "signal": {"id": "sig_002"},
                "amount": 0.1,  # 超过 0.01 限制
                "leverage": 2,
            },
            timestamp=1234567891.0,
        )

        result = await risk_agent.process_message(excess_signal)
        assert result["approved"] == False
        assert len(result["reasons"]) > 0

    finally:
        await risk_agent.stop()
```

---

### Week 10: 性能基准测试

**任务**:
```python
# backend/tests/performance/benchmarks.py
"""
性能基准测试
"""
import pytest
import asyncio
import time
import pandas as pd
import numpy as np
from backend.agents.strategy import StrategyAgent
from backend.agents.backtest import BacktestAgent


@pytest.mark.asyncio
async def test_backtest_performance():
    """测试回测性能"""
    # 创建测试数据
    n_ticks = 100_000
    data = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n_ticks, freq="1min"),
        "open": np.random.randn(n_ticks).cumsum() + 50000,
        "high": np.random.randn(n_ticks).cumsum() + 50050,
        "low": np.random.randn(n_ticks).cumsum() + 49950,
        "close": np.random.randn(n_ticks).cumsum() + 50000,
        "volume": np.random.randint(100, 1000, n_ticks),
    })

    # 策略
    strategy = {
        "strategy_id": "test_strategy",
        "strategy_type": "mean_reversion",
        "params": {"period": 20, "std_dev": 2.0},
    }

    # 回测
    backtest_agent = BacktestAgent("backtest_agent", {})
    await backtest_agent.start()

    try:
        start_time = time.time()

        result = await backtest_agent.process_message(
            Message(
                message_type=MessageType.BACKTEST_REQUEST,
                sender_id="test",
                recipient_id="backtest_agent",
                payload={"strategy": strategy, "data": data},
                timestamp=time.time(),
            )
        )

        elapsed = time.time() - start_time

        # 性能目标: > 10,000 ticks/s
        ticks_per_second = n_ticks / elapsed
        assert ticks_per_second > 10000, f"Too slow: {ticks_per_second:.0f} ticks/s"

        print(f"✅ Backtest performance: {ticks_per_second:.0f} ticks/s")

    finally:
        await backtest_agent.stop()
```

---

### Week 11-12: 文档与部署准备

**任务**:
1. 编写完整文档
2. 创建 Docker Compose 配置
3. 准备生产环境部署清单

**交付物**:
```
docs/
├── ARCHITECTURE.md           # 架构文档
├── AGENTS.md                 # Agent 详解
├── WORKFLOWS.md              # 工作流文档
└── DEPLOYMENT.md             # 部署指南

docker/
├── Dockerfile.agent
├── docker-compose.dev.yml    # 开发环境
└── docker-compose.prod.yml  # 生产环境

scripts/
├── start_agents.sh           # 启动 Agents
├── stop_agents.sh            # 停止 Agents
└── deploy.sh                 # 部署脚本
```

---

## 🎯 Phase 1 完成标准

### ✅ 验收标准

1. **所有 Agents 正常启动和停止**
   ```bash
   pytest backend/tests/test_agents.py -v
   ```

2. **Agent 协作工作流正常**
   ```bash
   pytest backend/tests/test_agent_collaboration.py -v
   ```

3. **性能达标**
   - 回测速度: > 10,000 ticks/s
   - 消息延迟: < 100ms

4. **文档完整**
   - ARCHITECTURE.md
   - AGENTS.md
   - DEPLOYMENT.md

---

## 📊 Phase 1 资源需求

### 开发时间
- **总计**: 12 周（3 个月）
- **全职等效**: 2-3 人月

### 硬件需求
- **开发机**:
  - CPU: 8+ cores
  - RAM: 32GB+
  - Storage: 500GB SSD

- **生产机**:
  - CPU: 16+ cores
  - RAM: 64GB+
  - Storage: 1TB NVMe SSD
  - Network: Low latency (< 10ms to exchange)

### 软件成本
- **Temporal**: 开源免费（自托管）
- **Redis**: 开源免费
- **PostgreSQL**: 开源免费
- **云服务**: $50-100/月（生产环境）

---

## 🚀 后续 Phases 预览

### Phase 2: Strategy System (Month 4-6)
- 策略模板库扩充（10+ 策略）
- 遗传算法优化
- 贝叶斯超参数优化
- 因子挖掘系统

### Phase 3: Live Trading (Month 7-9)
- 实盘交易实现
- 多交易所支持
- 套利执行
- 高频交易优化

### Phase 4: Optimization (Month 10-12)
- 策略组合优化
- 风险模型优化
- 性能调优
- 盈利目标达成

---

_下一步：你想从哪个 Phase 开始？或者直接从 Month 1 Week 1 开始执行？_

