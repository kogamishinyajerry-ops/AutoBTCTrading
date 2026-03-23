"""
Agent 基础功能测试
"""
import pytest
import asyncio
from backend.agents.base import Agent
from backend.agents.strategy import StrategyAgent
from backend.agents.backtest import BacktestAgent
from backend.agents.execution import ExecutionAgent
from backend.agents.risk import RiskAgent
from backend.agents.coordinator import CoordinatorAgent
from backend.protocol.messages import Message, MessageType, create_message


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
    assert agent.is_running()

    await agent.stop()
    assert not agent.is_running()


@pytest.mark.asyncio
async def test_message_protocol():
    """测试消息协议"""
    message = create_message(
        MessageType.STRATEGY_CREATE,
        "coordinator",
        "strategy_agent",
        {"strategy_type": "mean_reversion"},
    )

    message_dict = message.to_dict()
    assert message_dict["message_type"] == "strategy_create"
    assert message_dict["sender_id"] == "coordinator"
    assert message_dict["recipient_id"] == "strategy_agent"

    restored = Message.from_dict(message_dict)
    assert restored.message_type == MessageType.STRATEGY_CREATE
    assert restored.sender_id == "coordinator"


@pytest.mark.asyncio
async def test_strategy_agent():
    """测试 Strategy Agent"""
    agent = StrategyAgent("strategy_agent", {})
    await agent.start()

    try:
        # 测试创建策略
        create_msg = create_message(
            MessageType.STRATEGY_CREATE,
            "coordinator",
            "strategy_agent",
            {
                "strategy_type": "mean_reversion",
                "strategy_name": "test_mean_reversion",
            },
        )

        result = await agent.process_message(create_msg)
        assert result["status"] == "success"
        assert "strategy" in result

        strategy = result["strategy"]
        assert strategy["strategy_id"].startswith("mean_reversion")
        assert strategy["status"] == "created"

        # 测试列出策略
        strategies = agent.list_strategies()
        assert len(strategies) > 0

    finally:
        await agent.stop()


@pytest.mark.asyncio
async def test_backtest_agent():
    """测试 Backtest Agent"""
    agent = BacktestAgent("backtest_agent", {})
    await agent.start()

    try:
        # 创建测试策略
        strategy = {
            "strategy_id": "test_strategy",
            "strategy_type": "mean_reversion",
            "params": {"period": 20, "std_dev": 2.0},
        }

        # 测试回测
        backtest_msg = create_message(
            MessageType.BACKTEST_REQUEST,
            "strategy_agent",
            "backtest_agent",
            {"strategy": strategy, "data": None},
        )

        result = await agent.process_message(backtest_msg)
        assert result["status"] == "success"
        assert "result" in result

        backtest_result = result["result"]
        assert "metrics" in backtest_result
        assert "sharpe_ratio" in backtest_result["metrics"]

    finally:
        await agent.stop()


@pytest.mark.asyncio
async def test_execution_agent_paper():
    """测试 Execution Agent (Paper Trading)"""
    agent = ExecutionAgent("execution_agent", {"execution_mode": "paper"})
    await agent.start()

    try:
        # 测试买入订单
        order_msg = create_message(
            MessageType.EXECUTE_ORDER,
            "coordinator",
            "execution_agent",
            {
                "order_type": "market",
                "symbol": "BTC/USDT",
                "side": "buy",
                "amount": 0.001,
                "price": 50000.0,
            },
        )

        result = await agent.process_message(order_msg)
        assert result["status"] == "filled"
        assert "order_id" in result

        # 检查 Paper Trading 状态
        assert agent.get_paper_position() == 0.001
        assert agent.get_paper_balance() < 100000.0

    finally:
        await agent.stop()


@pytest.mark.asyncio
async def test_risk_agent():
    """测试 Risk Agent"""
    agent = RiskAgent("risk_agent", {})
    await agent.start()

    try:
        # 测试风险检查（正常订单）
        check_msg = create_message(
            MessageType.RISK_CHECK,
            "execution_agent",
            "risk_agent",
            {
                "check_type": "order",
                "symbol": "BTC/USDT",
                "side": "buy",
                "amount": 0.001,
                "leverage": 2,
            },
        )

        result = await agent.process_message(check_msg)
        assert result["approved"] == True

        # 测试风险检查（超限订单）
        check_msg_large = create_message(
            MessageType.RISK_CHECK,
            "execution_agent",
            "risk_agent",
            {
                "check_type": "order",
                "symbol": "BTC/USDT",
                "side": "buy",
                "amount": 0.1,  # 超过默认限制 0.01
                "leverage": 2,
            },
        )

        result = await agent.process_message(check_msg_large)
        assert result["approved"] == False
        assert len(result["reasons"]) > 0

    finally:
        await agent.stop()


@pytest.mark.asyncio
async def test_agent_collaboration():
    """测试 Agent 协作"""
    from backend.protocol.redis_bus import MockMessageBus

    # 创建消息总线
    bus = MockMessageBus()
    await bus.connect()

    # 初始化 Agents
    coordinator = CoordinatorAgent("coordinator", {"message_bus": bus})
    strategy_agent = StrategyAgent("strategy_agent", {"message_bus": bus})
    backtest_agent = BacktestAgent("backtest_agent", {"message_bus": bus})

    await coordinator.start()
    await strategy_agent.start()
    await backtest_agent.start()

    try:
        # 测试策略研发工作流
        # 1. Strategy Agent 创建策略
        create_msg = create_message(
            MessageType.STRATEGY_CREATE,
            "coordinator",
            "strategy_agent",
            {
                "strategy_type": "mean_reversion",
                "strategy_name": "collaboration_test",
            },
        )

        result = await strategy_agent.process_message(create_msg)
        assert result["status"] == "success"
        strategy = result["strategy"]

        # 2. Backtest Agent 回测策略
        backtest_msg = create_message(
            MessageType.BACKTEST_REQUEST,
            "strategy_agent",
            "backtest_agent",
            {"strategy": strategy, "data": None},
        )

        result = await backtest_agent.process_message(backtest_msg)
        assert result["status"] == "success"
        assert "result" in result

        backtest_result = result["result"]
        # Sharpe ratio may be negative due to random data generation
        assert isinstance(backtest_result["metrics"]["sharpe_ratio"], (int, float))

    finally:
        await coordinator.stop()
        await strategy_agent.stop()
        await backtest_agent.stop()
        await bus.disconnect()


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "-s"])
