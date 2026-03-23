import asyncio

try:
    from backend.core.executor import TradeExecutor
    from backend.core.risk_manager import RiskGuard
    from backend.execution.paper_broker import PaperBroker
except ImportError:
    from core.executor import TradeExecutor
    from core.risk_manager import RiskGuard
    from execution.paper_broker import PaperBroker


def test_execution_reports_include_active_execution_context():
    reports = []
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=1.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
    )
    executor.execution_context = {
        "execution_mode": "shadow",
        "live_trading_enabled": False,
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "fill_ratio_per_tick": 0.3,
        "order_timeout_sec": 0.05,
        "max_reprice_attempts": 1,
        "min_order_notional_usd": 25.0,
        "min_order_amount_btc": 0.0002,
    }

    asyncio.run(
        executor.execute_trade(
            signal_score=0.8,
            current_price=50000.0,
            orderbook={"bids": [[49999.0, 2.0]], "asks": [[50001.0, 2.0]]},
            explanation="test signal",
            rationale="test rationale",
        )
    )

    assert reports
    assert all(report["deployment_profile"] == "conservative" for report in reports)
    assert all(report["execution_regime"] == "baseline" for report in reports)
    assert all(report["execution_context"]["execution_mode"] == "shadow" for report in reports)
    assert all(report["execution_context"]["live_trading_enabled"] is False for report in reports)
    assert all(report["execution_context"]["fill_ratio_per_tick"] == 0.3 for report in reports)
    assert all(report["execution_context"]["order_timeout_sec"] == 0.05 for report in reports)
    assert all(report["execution_context"]["max_reprice_attempts"] == 1 for report in reports)
    assert all(report["execution_context"]["min_order_notional_usd"] == 25.0 for report in reports)
    assert all(report["execution_context"]["min_order_amount_btc"] == 0.0002 for report in reports)
