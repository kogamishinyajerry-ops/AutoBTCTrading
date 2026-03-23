import os
import json
import glob
import logging
from collections import defaultdict
import pandas as pd

logger = logging.getLogger("PnLAttribution")

class PnLAttributionEngine:
    def __init__(self, logs_dir: str = "data/logs"):
        """
        # PnL 多因子归因引擎 (Phase 1.2)
        读取高频微秒级日志 (JSONL)，配对开平仓，计算每笔交易的盈亏 (PnL)，
        并通过解析决策白盒 (Rationale) 中的特征词，将盈亏按照权重归因给底层的不同因子。
        解决量化黑盒最大的痛点：到底是在赚趋势的钱，还是赚均值回归的钱？
        """
        self.logs_dir = logs_dir
        
        # 建立因子名称到正则匹配的映射字典
        self.factor_keywords = {
            "EMA_Momentum": ["均线", "金叉", "死叉", "EMA"],
            "RSI_Reversion": ["RSI", "超买", "超卖", "倒拔垂杨柳"],
            "Orderbook_Imbalance": ["盘口", "买方", "卖压", "OIB"],
            "Micro_CVD": ["吃单", "扫货", "抛售", "CVD"],
            "AI_Sentiment": ["看多", "利空", "大V", "黑天鹅", "狂热", "恐慌", "Sentiment"]
        }

    def _extract_factors_from_rationale(self, rationale: str) -> list:
        """从文字大脑皮层解析出触发这笔交易涉及的核心因子"""
        active_factors = []
        if not rationale:
            return active_factors
            
        for factor, keywords in self.factor_keywords.items():
            if any(kw in rationale for kw in keywords):
                active_factors.append(factor)
                
        return active_factors

    def generate_daily_report(self) -> pd.DataFrame:
        """
        扫描日志，输出今日 PnL 与归因。
        (简单起见：采用 FIFO 队列匹配开平仓，或直接按当天收盘净敞口估算)
        """
        log_files = glob.glob(os.path.join(self.logs_dir, "*.jsonl"))
        if not log_files:
            logger.warning("📭 未找到任何交易日志，PnL 归因引擎轮空。")
            return pd.DataFrame()
            
        # 按最新修改时间排序读取最新的日志
        latest_log = max(log_files, key=os.path.getctime)
        logger.info(f"📊 [Attribution] 正在解析最新交易流水: {os.path.basename(latest_log)}")
        
        trades = []
        with open(latest_log, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                try:
                    trades.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
                    
        if not trades:
            return pd.DataFrame()

        # ---------- 模拟订单配对引擎 (Simple FIFO Matching) ----------
        position_qty = 0.0
        entry_price = 0.0
        
        realized_pnl = 0.0
        factor_pnl_contributions = defaultdict(float)
        
        for t in trades:
            action = t.get('action', '')
            price = t.get('price', 0.0)
            size_usd = t.get('size_usd', 0.0)
            rationale = t.get('rationale', '')
            
            qty = size_usd / price if price > 0 else 0
            # 因子提取
            involved_factors = self._extract_factors_from_rationale(rationale)
            
            if 'BUY' in action.upper() or 'LONG' in action.upper():
                if position_qty == 0:
                    entry_price = price
                    position_qty = qty
                elif position_qty < 0:
                    # 空头平仓 (Cover) 发起 PnL 结算
                    close_qty = min(abs(position_qty), qty)
                    trade_pnl = (entry_price - price) * close_qty
                    realized_pnl += trade_pnl
                    
                    # 归因发力：将这段利润/亏损，均分给引起当初建仓/平仓的因子
                    if involved_factors:
                        split_pnl = trade_pnl / len(involved_factors)
                        for f in involved_factors:
                            factor_pnl_contributions[f] += split_pnl
                            
                    position_qty += close_qty
                    if position_qty == 0: entry_price = 0
            
            elif 'SELL' in action.upper() or 'SHORT' in action.upper() or 'TRAILING_STOP' in action.upper() or 'PARTIAL_TP' in action.upper():
                if position_qty > 0:
                    # 多头平仓 (Sell) 发起 PnL 结算
                    close_qty = min(position_qty, qty)
                    trade_pnl = (price - entry_price) * close_qty
                    realized_pnl += trade_pnl
                    
                    if involved_factors:
                        split_pnl = trade_pnl / len(involved_factors)
                        for f in involved_factors:
                            factor_pnl_contributions[f] += split_pnl
                            
                    position_qty -= close_qty
                    if position_qty == 0: entry_price = 0
                elif position_qty == 0:
                    # 裸空开仓
                    entry_price = price
                    position_qty = -qty
                    
        # ---------- 输出精美 Markdown 报告 ----------
        df = pd.DataFrame(list(factor_pnl_contributions.items()), columns=['Factor', 'PnL_Contribution_USD'])
        df = df.sort_values(by='PnL_Contribution_USD', ascending=False).reset_index(drop=True)
        
        logger.info("\n" + "="*50)
        logger.info(f"📈 [Nexus-BTC] 多因子每日归因报表 (Factor Attribution)")
        logger.info("="*50)
        logger.info(f"➤ 今日总实现盈亏 (Realized PnL):  $ {realized_pnl:+.2f}")
        logger.info(f"➤ 仍有未平仓头寸 (Open Position): {position_qty:+.4f} BTC")
        logger.info("-"*50)
        
        if not df.empty:
            for _, row in df.iterrows():
                logger.info(f"   [{row['Factor']:<20}] => 贡献: $ {row['PnL_Contribution_USD']:+.2f}")
        else:
            logger.info("   (暂无平仓结算，因子归因队列为空)")
        logger.info("="*50)
        
        return df

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    engine = PnLAttributionEngine()
    engine.generate_daily_report()
