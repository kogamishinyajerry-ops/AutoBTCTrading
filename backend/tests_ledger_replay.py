import json

try:
    from backend.execution.ledger_replay import restore_broker_from_ledger
    from backend.execution.ledger_replay import restore_executor_lifecycle_from_ledger
    from backend.execution.paper_broker import PaperBroker
    from backend.service_executor import ExecutionNode
except ImportError:
    from execution.ledger_replay import restore_broker_from_ledger
    from execution.ledger_replay import restore_executor_lifecycle_from_ledger
    from execution.paper_broker import PaperBroker
    from service_executor import ExecutionNode


def test_restore_broker_from_ledger_recovers_position_and_cash(tmp_path):
    ledger_path = tmp_path / "execution_ledger.jsonl"
    entry = {
        "timestamp": 1710000000.0,
        "event_type": "fill",
        "order_id": "paper_1",
        "client_order_id": "cid_1",
        "status": "PARTIALLY_FILLED",
        "symbol": "BTC/USDT",
        "side": "buy",
        "order_price": 50000.0,
        "order_amount": 0.02,
        "filled_amount": 0.01,
        "remaining_amount": 0.01,
        "avg_fill_price": 50000.0,
        "fill_price": 50000.0,
        "fill_amount": 0.01,
        "fee": 0.1,
        "liquidity": "maker",
        "position": {
            "cash_balance": 99499.9,
            "equity": 99999.9,
            "market_value": 500.0,
            "unrealized_pnl": 0.0,
            "realized_pnl": 0.0,
            "net_amount": 0.01,
            "avg_entry_price": 50000.0,
        },
        "payload": {
            "lifecycle": {
                "reprice_count": 1,
                "timeout_deadline": 1710000300.0,
            },
            "order": {
                "order_id": "paper_1",
                "client_order_id": "cid_1",
                "symbol": "BTC/USDT",
                "side": "buy",
                "price": 50000.0,
                "amount": 0.02,
                "order_type": "limit",
                "status": "PARTIALLY_FILLED",
                "filled_amount": 0.01,
                "remaining_amount": 0.01,
                "avg_fill_price": 50000.0,
                "reason": "",
                "fills": [],
            }
        },
    }
    ledger_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    broker = restore_broker_from_ledger(str(ledger_path), PaperBroker(initial_balance=100000.0))

    assert round(broker.cash_balance, 2) == 99499.90
    assert broker.position["net_amount"] == 0.01
    assert broker.position["avg_entry_price"] == 50000.0
    assert broker.orders["paper_1"].status == "PARTIALLY_FILLED"

    lifecycle = restore_executor_lifecycle_from_ledger(str(ledger_path))
    assert lifecycle["paper_1"]["reprice_count"] == 1
    assert lifecycle["paper_1"]["timeout_deadline"] == 1710000300.0


def test_execution_node_restores_account_state_from_ledger(tmp_path, monkeypatch):
    ledger_path = tmp_path / "execution_ledger.jsonl"
    ledger_path.write_text(
        json.dumps(
            {
                "timestamp": 1710000000.0,
                "event_type": "fill",
                "order_id": "paper_1",
                "client_order_id": "cid_1",
                "status": "PARTIALLY_FILLED",
                "symbol": "BTC/USDT",
                "side": "buy",
                "order_price": 50000.0,
                "order_amount": 0.01,
                "filled_amount": 0.01,
                "remaining_amount": 0.01,
                "avg_fill_price": 50000.0,
                "lifecycle": {
                    "reprice_count": 1,
                    "timeout_deadline": 1710000300.0,
                },
                "position": {
                    "cash_balance": 99499.9,
                    "equity": 99999.9,
                    "market_value": 500.0,
                    "unrealized_pnl": 0.0,
                    "realized_pnl": 0.0,
                    "net_amount": 0.01,
                    "avg_entry_price": 50000.0,
                },
                "payload": {
                    "order": {
                        "order_id": "paper_1",
                        "client_order_id": "cid_1",
                        "symbol": "BTC/USDT",
                        "side": "buy",
                        "price": 50000.0,
                        "amount": 0.01,
                        "order_type": "limit",
                        "status": "PARTIALLY_FILLED",
                        "filled_amount": 0.01,
                        "remaining_amount": 0.01,
                        "avg_fill_price": 50000.0,
                        "reason": "",
                        "fills": [],
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("EXECUTION_LEDGER_PATH", str(ledger_path))

    node = ExecutionNode()

    assert round(node.paper_broker.cash_balance, 2) == 99499.90
    assert node.paper_broker.position["net_amount"] == 0.01
    assert round(node.risk_guard.current_capital, 2) == 99999.90
    assert node.executor.order_reprice_counts["paper_1"] == 1
    assert node.executor.order_timeout_deadlines["paper_1"] == 1710000300.0
