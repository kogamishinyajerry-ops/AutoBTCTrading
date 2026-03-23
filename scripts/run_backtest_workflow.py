"""
完整回测工作流 - 集成真实数据采集与增强回测引擎
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import asyncio
import logging
import pandas as pd

from backend.data.exchange_data import ExchangeDataCollector
from backend.backtest.enhanced_engine import EnhancedBacktestEngine
from backend.agents.strategy import StrategyAgent

logger = logging.getLogger("BacktestWorkflow")


async def run_backtest_workflow(
    strategy_type: str = "mean_reversion",
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    data_limit: int = 1000,
) -> dict:
    """
    运行完整回测工作流

    1. 从交易所采集真实数据
    2. 创建策略
    3. 运行回测
    4. 生成报告

    Args:
        strategy_type: 策略类型
        symbol: 交易对
        timeframe: 时间周期
        data_limit: 数据条数

    Returns:
        回测结果
    """
    logger.info("🚀 Starting Backtest Workflow")
    logger.info(f"   Strategy: {strategy_type}")
    logger.info(f"   Symbol: {symbol}")
    logger.info(f"   Timeframe: {timeframe}")
    logger.info(f"   Data Limit: {data_limit}")

    # Step 1: 采集真实数据
    logger.info("\n" + "="*50)
    logger.info("Step 1: Fetching Real Market Data")
    logger.info("="*50)

    collector = ExchangeDataCollector("binance")

    try:
        data = await collector.fetch_ohlcv(symbol, timeframe, data_limit)
        logger.info(f"✅ Fetched {len(data)} OHLCV records")
        logger.info(f"   Price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
        logger.info(f"   Date range: {data.index[0]} to {data.index[-1]}")

    finally:
        await collector.close()

    # Step 2: 创建策略
    logger.info("\n" + "="*50)
    logger.info("Step 2: Creating Strategy")
    logger.info("="*50)

    strategy_agent = StrategyAgent("strategy_agent", {})
    await strategy_agent.initialize()

    strategy = {
        "strategy_id": f"{strategy_type}_live",
        "strategy_type": strategy_type,
        "params": {
            "period": 20,
            "std_dev": 2.0,
            "position_size": 0.1,
            "stop_loss_pct": 0.05,
            "take_profit_pct": 0.10,
        },
    }

    logger.info(f"✅ Strategy created: {strategy['strategy_id']}")

    # Step 3: 运行回测
    logger.info("\n" + "="*50)
    logger.info("Step 3: Running Backtest")
    logger.info("="*50)

    backtest_engine = EnhancedBacktestEngine(
        initial_capital=100000.0,
        commission_rate=0.001,
        slippage_model="constant",
        slippage_value=0.0001,
    )

    result = backtest_engine.run_backtest(strategy, data)

    # Step 4: 生成报告
    logger.info("\n" + "="*50)
    logger.info("Step 4: Generating Report")
    logger.info("="*50)

    report = backtest_engine.generate_report(result)
    logger.info(f"\n{report}")

    # 保存结果
    output_dir = Path("D:/ydj/AutoBTCTrading/reports/backtest")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存回测结果
    import json
    result_file = output_dir / f"{result['backtest_id']}.json"

    # 转换时间戳为字符串
    result_copy = result.copy()
    result_copy["equity_curve"] = [float(v) for v in result_copy["equity_curve"]]

    for trade in result_copy["trades"]:
        if "timestamp" in trade:
            trade["timestamp"] = str(trade["timestamp"])

    with open(result_file, "w") as f:
        json.dump(result_copy, f, indent=2)

    logger.info(f"✅ Backtest result saved to: {result_file}")

    # 保存权益曲线
    equity_df = pd.DataFrame({
        "timestamp": pd.date_range(start=data.index[0], periods=len(result["equity_curve"]), freq=data.index.freq),
        "equity": result["equity_curve"],
    })
    equity_file = output_dir / f"{result['backtest_id']}_equity.csv"
    equity_df.to_csv(equity_file, index=False)
    logger.info(f"✅ Equity curve saved to: {equity_file}")

    return result


async def main():
    """主函数"""
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # 运行回测工作流
    result = await run_backtest_workflow(
        strategy_type="mean_reversion",
        symbol="BTC/USDT",
        timeframe="1h",
        data_limit=1000,
    )

    logger.info("\n" + "="*50)
    logger.info("Backtest Workflow Completed Successfully!")
    logger.info("="*50)


if __name__ == "__main__":
    asyncio.run(main())
