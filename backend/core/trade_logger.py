import os
import json
import time
import logging
from copy import deepcopy
from datetime import datetime

logger = logging.getLogger("TradeLogger")

class SubMillisecondLogger:
    """
    Sub-millisecond Trade Logger (Phase 0.2)
    Records every tick's state, AI signal score, and execution action to a local CSV/JSONL file
    for future replay and PnL attribution.
    """
    def __init__(self, log_dir: str = None):
        default_dir = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "data", "logs")
        )
        self.log_dir = os.path.abspath(log_dir or os.getenv("TRADE_LOG_DIR") or default_dir)
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
            
        # Create a new log file per session/day
        date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(self.log_dir, f"nexus_trades_{date_str}.jsonl")
        logger.info(f"📝 Trade Logger initialized. Writing to {self.log_file}")

    def log_decision(self, 
                    timestamp: float, 
                    price: float, 
                    signal_score: float, 
                    action: str, 
                    order_size_usd: float,
                    rationale: str,
                    orderbook_snapshot: dict = None):
        """
        Logs a single decision/action tick.
        Using JSONL (JSON Lines) format to easily store nested orderbook states alongside flat metrics.
        """
        # Compress orderbook snapshot to save space, store only top 5 levels
        compact_ob = {}
        if orderbook_snapshot:
            compact_ob = {
                'bids': orderbook_snapshot.get('bids', [])[:5],
                'asks': orderbook_snapshot.get('asks', [])[:5]
            }

        record = {
            "ts": timestamp,
            "dt": datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], # Millisecond precision
            "price": price,
            "signal": round(signal_score, 4),
            "action": action, # 'BUY', 'SELL', 'HOLD', 'PARTIAL_TP', 'CUT_LOSS'
            "size_usd": order_size_usd,
            "rationale": rationale,
            "ob_top5": compact_ob
        }
        
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')
        except Exception as e:
            logger.error(f"Failed to write to trade log: {e}")
            
    def get_latest_log_file(self):
        return self.log_file

    def log_execution_report(self, report: dict):
        record = {
            "ts": report.get("timestamp", time.time()),
            "dt": datetime.fromtimestamp(report.get("timestamp", time.time())).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "type": "execution_report",
            "report": deepcopy(report),
        }
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.error(f"Failed to write execution report: {e}")
