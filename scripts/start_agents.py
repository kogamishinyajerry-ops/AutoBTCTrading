"""
启动 Agents - AutoBTCTrading V2
"""
import asyncio
import logging
import sys
from pathlib import Path

# 添加项目根目录到路径
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.agents.coordinator import CoordinatorAgent
from backend.agents.strategy import StrategyAgent
from backend.agents.backtest import BacktestAgent
from backend.agents.execution import ExecutionAgent
from backend.agents.risk import RiskAgent
from backend.protocol.redis_bus import RedisMessageBus, MockMessageBus
from backend.protocol.messages import create_message, MessageType

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("Main")


async def main():
    """主函数"""
    logger.info("🚀 Starting AutoBTCTrading V2 Agent System")

    # 选择消息总线类型
    use_redis = "--redis" in sys.argv

    if use_redis:
        logger.info("🔗 Using Redis message bus")
        message_bus = RedisMessageBus(redis_url="redis://localhost:6379/0")
    else:
        logger.info("🧪 Using Mock message bus")
        message_bus = MockMessageBus()

    try:
        # 连接消息总线
        await message_bus.connect()

        # 初始化 Agents
        logger.info("📦 Initializing agents...")

        coordinator = CoordinatorAgent("coordinator", {"message_bus": message_bus})
        strategy_agent = StrategyAgent("strategy_agent", {"message_bus": message_bus})
        backtest_agent = BacktestAgent("backtest_agent", {"message_bus": message_bus})
        execution_agent = ExecutionAgent("execution_agent", {"message_bus": message_bus, "execution_mode": "paper"})
        risk_agent = RiskAgent("risk_agent", {"message_bus": message_bus})

        # 启动 Agents
        logger.info("▶️ Starting agents...")

        await coordinator.start()
        await strategy_agent.start()
        await backtest_agent.start()
        await execution_agent.start()
        await risk_agent.start()

        logger.info("✅ All agents started successfully")
        logger.info("📊 Agent status:")

        for agent_id, status in coordinator.get_agent_status().items():
            logger.info(f"  - {agent_id}: {status}")

        # 运行测试工作流
        logger.info("\n" + "="*50)
        logger.info("Running test workflow...")
        logger.info("="*50 + "\n")

        # 1. 创建策略
        logger.info("📝 Step 1: Creating strategy...")
        create_msg = create_message(
            MessageType.STRATEGY_CREATE,
            "coordinator",
            "strategy_agent",
            {
                "strategy_type": "mean_reversion",
                "strategy_name": "test_strategy",
            },
        )

        result = await strategy_agent.process_message(create_msg)
        if result["status"] == "success":
            strategy = result["strategy"]
            logger.info(f"✅ Strategy created: {strategy['strategy_id']}")
        else:
            logger.error(f"❌ Failed to create strategy: {result}")
            return

        # 2. 回测策略
        logger.info("\n📈 Step 2: Backtesting strategy...")
        backtest_msg = create_message(
            MessageType.BACKTEST_REQUEST,
            "coordinator",
            "backtest_agent",
            {"strategy": strategy, "data": None},
        )

        result = await backtest_agent.process_message(backtest_msg)
        if result["status"] == "success":
            backtest_result = result["result"]
            metrics = backtest_result["metrics"]
            logger.info(f"✅ Backtest completed:")
            logger.info(f"  - Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
            logger.info(f"  - Total Return: {metrics['total_return']:.2%}")
            logger.info(f"  - Max Drawdown: {metrics['max_drawdown']:.2%}")
            logger.info(f"  - Win Rate: {metrics['win_rate']:.2%}")
        else:
            logger.error(f"❌ Backtest failed: {result}")
            return

        # 3. 风险检查
        logger.info("\n🛡️ Step 3: Checking risk...")
        risk_msg = create_message(
            MessageType.RISK_CHECK,
            "coordinator",
            "risk_agent",
            {
                "check_type": "order",
                "symbol": "BTC/USDT",
                "side": "buy",
                "amount": 0.001,
                "leverage": 2,
            },
        )

        result = await risk_agent.process_message(risk_msg)
        if result["approved"]:
            logger.info(f"✅ Risk check passed (score: {result['risk_score']:.2f})")
        else:
            logger.warning(f"⚠️ Risk check failed: {result['reasons']}")

        # 4. 执行订单
        logger.info("\n⚡ Step 4: Executing order...")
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

        result = await execution_agent.process_message(order_msg)
        if result["status"] == "filled":
            logger.info(f"✅ Order executed: {result['order_id']}")
            logger.info(f"  - Price: ${result['price']:.2f}")
            logger.info(f"  - Amount: {result['amount']}")
        else:
            logger.error(f"❌ Order failed: {result}")

        # 5. 工作流总结
        logger.info("\n" + "="*50)
        logger.info("Workflow Summary")
        logger.info("="*50)
        logger.info(f"✅ Strategy created: {strategy['strategy_id']}")
        logger.info(f"✅ Backtest completed: Sharpe={metrics['sharpe_ratio']:.2f}")
        logger.info(f"✅ Risk check: {'PASSED' if result['approved'] else 'FAILED'}")
        logger.info(f"✅ Order executed: {result['order_id'] if result['status'] == 'filled' else 'FAILED'}")

        # 保持运行
        logger.info("\n" + "="*50)
        logger.info("Agents are running. Press Ctrl+C to stop.")
        logger.info("="*50)

        while True:
            await asyncio.sleep(60)

    except KeyboardInterrupt:
        logger.info("\n🛑 Shutting down...")

    except Exception as e:
        logger.error(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 清理
        logger.info("⏹️ Stopping agents...")

        try:
            await coordinator.stop()
            await strategy_agent.stop()
            await backtest_agent.stop()
            await execution_agent.stop()
            await risk_agent.stop()
        except Exception as e:
            logger.error(f"❌ Error stopping agents: {e}")

        try:
            await message_bus.disconnect()
        except Exception as e:
            logger.error(f"❌ Error disconnecting message bus: {e}")

        logger.info("👋 Goodbye!")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
