import json
import os
from typing import Dict, List, Optional

try:
    from backend.execution.paper_broker import PaperBroker
except ImportError:
    from execution.paper_broker import PaperBroker


def load_ledger_entries(path: str) -> List[Dict[str, object]]:
    if not path or not os.path.exists(path):
        return []

    entries: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def restore_broker_from_ledger(path: str, broker: Optional[PaperBroker] = None) -> PaperBroker:
    broker = broker or PaperBroker()
    entries = load_ledger_entries(path)
    if not entries:
        return broker

    latest_by_order: Dict[str, Dict[str, object]] = {}
    last_position: Dict[str, object] = {}
    last_equity = broker.initial_balance

    for entry in entries:
        order_id = entry.get("order_id")
        if order_id:
            latest_by_order[order_id] = entry
        if entry.get("position"):
            last_position = dict(entry["position"])
            last_equity = float(last_position.get("equity", last_equity))

    snapshot = {
        "initial_balance": broker.initial_balance,
        "cash_balance": float(last_position.get("cash_balance", broker.cash_balance)),
        "maker_fee_rate": broker.maker_fee_rate,
        "taker_fee_rate": broker.taker_fee_rate,
        "fill_ratio_per_tick": broker.fill_ratio_per_tick,
        "position": {
            "symbol": "BTC/USDT",
            "net_amount": float(last_position.get("net_amount", 0.0)),
            "avg_entry_price": float(last_position.get("avg_entry_price", 0.0)),
            "market_value": float(last_position.get("market_value", 0.0)),
            "unrealized_pnl": float(last_position.get("unrealized_pnl", 0.0)),
            "realized_pnl": float(last_position.get("realized_pnl", 0.0)),
        },
        "orders": {},
    }

    if not last_position:
        snapshot["cash_balance"] = last_equity

    for order_id, entry in latest_by_order.items():
        order_payload = entry.get("payload", {}).get("order") or {
            "order_id": order_id,
            "client_order_id": entry.get("client_order_id"),
            "symbol": entry.get("symbol", "BTC/USDT"),
            "side": entry.get("side"),
            "price": entry.get("order_price", 0.0),
            "amount": entry.get("order_amount", 0.0),
            "order_type": "limit",
            "status": entry.get("status", "OPEN"),
            "filled_amount": entry.get("filled_amount", 0.0),
            "remaining_amount": entry.get("remaining_amount", 0.0),
            "avg_fill_price": entry.get("avg_fill_price", 0.0),
            "reason": entry.get("reason", ""),
            "fills": [],
        }
        snapshot["orders"][order_id] = order_payload

    broker.restore(snapshot)
    return broker


def restore_executor_lifecycle_from_ledger(path: str) -> Dict[str, Dict[str, float]]:
    lifecycle_state: Dict[str, Dict[str, float]] = {}
    for entry in load_ledger_entries(path):
        order_id = entry.get("order_id")
        if not order_id:
            continue
        lifecycle = entry.get("payload", {}).get("lifecycle") or entry.get("lifecycle")
        status = entry.get("status") or entry.get("payload", {}).get("order", {}).get("status")
        if lifecycle and status in {"OPEN", "PARTIALLY_FILLED"}:
            lifecycle_state[order_id] = {
                "reprice_count": int(lifecycle.get("reprice_count", 0)),
                "timeout_deadline": float(lifecycle.get("timeout_deadline", 0.0)),
            }
        elif status in {"FILLED", "CANCELED", "REJECTED"}:
            lifecycle_state.pop(order_id, None)
    return lifecycle_state
