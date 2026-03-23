import asyncio
import time
import datetime
import logging
import numpy as np
import pandas as pd
from backend.core.analysis_engine import AnalysisBrain
from backend.core.risk_manager import RiskGuard
from backend.core.executor import TradeExecutor

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | SIM | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("1H-Simulation")

# 屏蔽底层组件的一些啰嗦日志以便看清大局
logging.getLogger("AnalysisBrain").setLevel(logging.WARNING)
logging.getLogger("TradeExecutor").setLevel(logging.INFO)

async def run_1h_simulation():
    """
    # 深度虚拟交易推演 (1 Hour Deep Simulation)
    模拟真实的 1 小时高频 3 秒级行情 (1200 个分片)。
    涵盖：震荡扫单 -> 巨鲸拉升(趋势) -> 恐慌抛售(高波动) 3 种极端环境。
    完整串联由 Phase 0 ~ Phase 3 打造的所有引擎核心组建：
    - AnalysisBrain (计算多因子信号)
    - MarketRegimeDetector (自适应权重)
    - AgenticInvestmentBoard (多 Agent 审批)
    - RiskGuard (Kelly 动态仓位)
    - SubMillisecondLogger (决断黑盒录频)
    """
    logger.info("="*60)
    logger.info("🚀 [1H Deep Simulation] 启动 1小时全息深度沙盘推演")
    logger.info("="*60)
    
    # 1. 实例化核心组件
    brain = AnalysisBrain()
    
    risk_guard = RiskGuard(total_capital=100000.0)
    executor = TradeExecutor(exchange_client=None, risk_guard=risk_guard)
    
    # 2. 构建 1小时的模拟盘数据 (1200 Ticks)
    ticks = 1200 
    base_price = 60000.0
    prices = []
    
    # Pre-train Data for Regime GMM
    for i in range(200):
        brain.regime_detector.add_price(60000 + np.random.normal(0, 50))
    brain.regime_detector.train()
    
    logger.info(f"⏳ 正在生成 1 小时的逼真高频数据流 ({ticks} Ticks)...")
    for i in range(ticks):
        if i < 400:
            # 阶段 1: 前 20 分钟 -> 窄幅震荡 (Chop / Ranging)
            noise = np.random.normal(0, 5)
        elif i < 800:
            # 阶段 2: 中间 20 分钟 -> 巨鲸吸筹极速拉升 (Trending Bull)
            noise = np.random.normal(15, 10)
        else:
            # 阶段 3: 最后 20 分钟 -> 断头铡刀暴跌 (High Volatility Bear)
            noise = np.random.normal(-25, 20)
            
        base_price += noise
        prices.append(max(base_price, 1000))
        
    start_dt = datetime.datetime.now()
    
    executed_trades = 0
    total_vetos = 0
    total_rejected = 0
    
    stats_regime = {"TRAINING": 0, "CHOPPY / RANGING 🦀": 0, "TRENDING 🚀": 0}
    
    for idx, p in enumerate(prices):
        # 构造虚拟 3s Kline 和盘口
        current_dt = start_dt + datetime.timedelta(seconds=idx*3)
        ohlcv = {
            'timestamp': int(current_dt.timestamp() * 1000),
            'open': p, 'high': p + abs(np.random.normal(0, 10)),
            'low': p - abs(np.random.normal(0, 10)), 'close': p,
            'volume': abs(np.random.normal(10, 5))
        }
        ob = {'bids': [[p - 0.1, 2.0]], 'asks': [[p + 0.1, 2.0]]}
        tr = [{'side': 'buy' if np.random.random()>0.5 else 'sell', 'amount': 0.1}]
        
        # 将数据灌入大脑
        score, explanation, rationale = brain.generate_composite_score(ohlcv, ob, tr)
        
        # 统计市场状态侦测器的工作时长
        regime = getattr(brain.regime_detector, 'current_regime', 'TRAINING')
        stats_regime[regime] = stats_regime.get(regime, 0) + 1
        
        # 当信号极强时 (降低阈值以在模拟的随即数据中激发交易行为)
        if abs(score) > 0.1:
            # 模拟执行延迟
            await asyncio.sleep(0.001)
            
            # 手打 TradeExecutor 进行下单前拦截与多 Agent 会审
            margin = executor.risk.calculate_kelly_position_size(win_rate=0.55, win_loss_ratio=1.5, signal_confidence=score)
            
            if margin <= 10.0:
                total_rejected += 1
                continue
                
            if not executor.risk.check_pre_trade_limits(margin):
                total_rejected += 1
                continue
                
            # 人工模拟一下调用投资委员会
            ctx = {
                "signal_score": score,
                "proposed_action": "BUY" if score > 0 else "SELL",
                "volatility": np.std(prices[max(0, idx-20):idx]) / p if idx > 20 else 0,
                "current_drawdown": (100000.0 - risk_guard.current_capital) / 100000.0,
                "ai_sentiment_score": 0.0,
                "explanation": explanation,
                "rationale": rationale
            }
            
            board_decision = await executor.investment_board.hold_meeting(ctx)
            if board_decision["final_decision"] == "VETO":
                total_vetos += 1
                continue
                
            # 真正来到交易所入口... (Mock)
            # 假装执行并获得微薄的正滑点或损失
            realized_pnl = margin * (score * np.random.normal(0.001, 0.005)) 
            risk_guard.current_capital += realized_pnl
            
            # 记录战果
            executed_trades += 1
            executor.trade_logger.log_decision(
                timestamp=time.time(), price=p, signal_score=score,
                action="FILLED", order_size_usd=margin, rationale=rationale, orderbook_snapshot={}
            )
            
        # 为了输出不被刷屏，我们每 10 分钟 (200 Ticks) 打印一次大盘回顾
        if (idx + 1) % 200 == 0:
            elapsed_min = (idx + 1) * 3 / 60
            logger.info(f"⏱️ 演练进入 第 {int(elapsed_min)} 分钟... 现价: ${p:.1f} | 当前资金: ${risk_guard.current_capital:.2f}")

    # ================= 深度复盘报告 =================
    logger.info("="*60)
    logger.info("🏆 [Simulation Report] 1 小时超深度高频全真模拟复盘报告")
    logger.info("="*60)
    
    net_profit = risk_guard.current_capital - 100000.0
    roi = net_profit / 100000.0 * 100
    
    logger.info(f"💵 初始本金: $100,000.00")
    logger.info(f"💸 最终资金: ${risk_guard.current_capital:.2f}")
    logger.info(f"📈 净 利 润: ${net_profit:+.2f} ({roi:+.2f}%)")
    logger.info("-"*60)
    logger.info(f"⚔️ 触发强信号开仓尝试: {executed_trades + total_vetos + total_rejected} 次")
    logger.info(f"✅ 成功放行并完成交易: {executed_trades} 笔")
    logger.info(f"🛑 凯利公式/资金不足拦截: {total_rejected} 笔 (Phase 2.3 Kelly Sizing 介入)")
    logger.info(f"👔 Agent 董事会否决:   {total_vetos} 笔 (Phase 2.1 Agentic Board 规避黑天鹅)")
    logger.info("-"*60)
    logger.info("📊 市场状态 HMM 雷达在线占比:")
    for regime, count in stats_regime.items():
        if count > 0:
            logger.info(f"   - {regime}: {count} Ticks ({(count/ticks)*100:.1f}%)")
    logger.info("="*60)

if __name__ == "__main__":
    if hasattr(asyncio, 'WindowsSelectorEventLoopPolicy'):
        import sys
        if sys.platform == 'win32':
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            
    asyncio.run(run_1h_simulation())
