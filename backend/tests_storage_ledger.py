try:
    from backend.service_storage import StorageNode
except ImportError:
    from service_storage import StorageNode


def test_build_ledger_entry_extracts_replay_fields():
    node = StorageNode()
    report = {
        "timestamp": 1710000000.0,
        "event_type": "fill",
        "reason": "",
        "signal_score": 0.8,
        "explanation": "test explanation",
        "rationale": "test rationale",
        "execution_mode": "shadow",
        "live_trading_enabled": False,
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "execution_context": {
            "execution_mode": "shadow",
            "live_trading_enabled": False,
            "deployment_profile": "conservative",
            "execution_regime": "baseline",
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.05,
            "max_reprice_attempts": 1,
            "min_order_notional_usd": 25.0,
            "min_order_amount_btc": 0.0002,
        },
        "order": {
            "order_id": "paper_1",
            "client_order_id": "cid_1",
            "status": "PARTIALLY_FILLED",
            "symbol": "BTC/USDT",
            "side": "buy",
            "price": 50000.0,
            "amount": 0.02,
            "filled_amount": 0.01,
            "remaining_amount": 0.01,
            "avg_fill_price": 50000.0,
        },
        "fill": {
            "price": 50000.0,
            "amount": 0.01,
            "fee": 0.1,
            "liquidity": "maker",
        },
        "position": {
            "cash_balance": 99500.0,
            "equity": 100000.0,
            "market_value": 500.0,
            "unrealized_pnl": 0.0,
            "realized_pnl": 0.0,
            "net_amount": 0.01,
            "avg_entry_price": 50000.0,
        },
    }

    entry = node._build_ledger_entry(report)

    assert entry["order_id"] == "paper_1"
    assert entry["event_type"] == "fill"
    assert entry["fill_amount"] == 0.01
    assert entry["position"]["equity"] == 100000.0
    assert entry["execution_mode"] == "shadow"
    assert entry["live_trading_enabled"] is False
    assert entry["deployment_profile"] == "conservative"
    assert entry["execution_regime"] == "baseline"
    assert entry["fill_ratio_per_tick"] == 0.3
    assert entry["order_timeout_sec"] == 0.05
    assert entry["max_reprice_attempts"] == 1
    assert entry["min_order_notional_usd"] == 25.0
    assert entry["min_order_amount_btc"] == 0.0002
    assert entry["payload"]["order"]["client_order_id"] == "cid_1"
