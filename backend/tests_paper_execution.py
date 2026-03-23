import asyncio

try:
    from backend.core.executor import TradeExecutor
    from backend.core.risk_manager import RiskGuard
    from backend.execution.paper_broker import OrderStatus, PaperBroker
except ImportError:
    from core.executor import TradeExecutor
    from core.risk_manager import RiskGuard
    from execution.paper_broker import OrderStatus, PaperBroker


async def _run_executor_once():
    reports = []
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=1.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
    )
    executor.simulated_order_margin = 1000.0
    executor.order_timeout_sec = 0.01

    await executor.execute_trade(
        signal_score=0.8,
        current_price=50000.0,
        orderbook={"bids": [[49999.0, 2.0]], "asks": [[50001.0, 2.0]]},
        explanation="test signal",
        rationale="test rationale",
    )
    return reports


def test_paper_broker_rejects_crossing_post_only_buy():
    broker = PaperBroker(initial_balance=100000.0)
    reports = broker.submit_limit_order(
        symbol="BTC/USDT",
        side="buy",
        price=50001.0,
        amount=0.01,
        orderbook={"bids": [[49999.0, 2.0]], "asks": [[50001.0, 2.0]]},
        post_only=True,
    )

    assert reports[-1]["order"]["status"] == OrderStatus.REJECTED.value
    assert reports[-1]["reason"] == "post_only_would_cross"


def test_executor_emits_execution_reports():
    reports = asyncio.run(_run_executor_once())

    assert len(reports) >= 2
    assert reports[0]["event_type"] == "accepted"
    assert "lifecycle" in reports[0]
    assert reports[1]["order"]["status"] in {
        OrderStatus.OPEN.value,
        OrderStatus.PARTIALLY_FILLED.value,
        OrderStatus.FILLED.value,
    }


def test_executor_rejects_missing_orderbook():
    reports = []
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=1.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
    )

    asyncio.run(
        executor.execute_trade(
            signal_score=0.8,
            current_price=50000.0,
            orderbook={},
            explanation="test signal",
            rationale="test rationale",
        )
    )

    assert reports == []
    assert broker.get_open_orders() == []


def test_executor_rejects_fat_finger_orderbook_dislocation():
    reports = []
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=1.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
    )

    asyncio.run(
        executor.execute_trade(
            signal_score=0.8,
            current_price=50000.0,
            orderbook={"bids": [[40000.0, 2.0]], "asks": [[40010.0, 2.0]]},
            explanation="test signal",
            rationale="test rationale",
        )
    )

    assert reports == []
    assert broker.get_open_orders() == []


def test_executor_logs_model_rationale_instead_of_explanation():
    reports = []
    logged = {}
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=1.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
    )

    def capture_log_decision(**kwargs):
        logged.update(kwargs)

    executor.trade_logger.log_decision = capture_log_decision

    asyncio.run(
        executor.execute_trade(
            signal_score=0.8,
            current_price=50000.0,
            orderbook={"bids": [[49999.0, 2.0]], "asks": [[50001.0, 2.0]]},
            explanation="human explanation",
            rationale="machine rationale",
        )
    )

    assert logged["rationale"] == "machine rationale"


def test_executor_opposite_signal_closes_existing_position_without_dust():
    reports = []
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=1.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
    )
    executor.simulated_order_margin = 1000.0

    asyncio.run(
        executor.execute_trade(
            signal_score=0.8,
            current_price=50000.0,
            orderbook={"bids": [[49999.0, 3.0]], "asks": [[50001.0, 3.0]]},
            explanation="entry",
            rationale="entry rationale",
        )
    )
    assert broker.position["net_amount"] > 0

    asyncio.run(
        executor.execute_trade(
            signal_score=-0.8,
            current_price=50200.0,
            orderbook={"bids": [[50199.0, 3.0]], "asks": [[50201.0, 3.0]]},
            explanation="exit",
            rationale="exit rationale",
        )
    )

    assert abs(broker.position["net_amount"]) < 1e-8


def test_paper_broker_cancel_replace_reprices_open_order():
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=0.0)
    reports = broker.submit_limit_order(
        symbol="BTC/USDT",
        side="buy",
        price=49999.5,
        amount=0.02,
        orderbook={"bids": [[49999.0, 2.0]], "asks": [[50001.0, 2.0]]},
        post_only=True,
    )
    order_id = reports[-1]["order"]["order_id"]

    replace_reports = broker.cancel_replace_order(
        order_id=order_id,
        new_price=50000.5,
        orderbook={"bids": [[50000.0, 2.0]], "asks": [[50002.0, 2.0]]},
        post_only=True,
        reason="timeout_reprice",
    )

    assert any(report["event_type"] == "canceled" for report in replace_reports)
    accepted_reports = [report for report in replace_reports if report["event_type"] == "accepted"]
    assert accepted_reports
    assert accepted_reports[-1]["order"]["price"] == 50000.5


def test_executor_timeout_reprices_open_order():
    reports = []
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=0.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
    )
    executor.simulated_order_margin = 1000.0
    executor.order_timeout_sec = 0.01
    executor.max_reprice_attempts = 1

    asyncio.run(
        executor.execute_trade(
            signal_score=0.8,
            current_price=50000.0,
            orderbook={"bids": [[49999.0, 2.0]], "asks": [[50001.0, 2.0]]},
            explanation="test signal",
            rationale="test rationale",
        )
    )
    for order in broker.get_open_orders():
        order.updated_at -= 1.0
        executor.order_timeout_deadlines[order.order_id] = 0.0
    asyncio.run(
        executor.reconcile_open_orders(
            orderbook={"bids": [[49999.5, 2.0]], "asks": [[50001.5, 2.0]]},
            current_price=50000.5,
        )
    )

    assert any(report["event_type"] == "canceled" for report in reports)
    assert len([report for report in reports if report["event_type"] == "accepted"]) >= 2


def test_executor_blocks_live_mode_when_live_trading_disabled():
    reports = []
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=1.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
        execution_mode="live",
        live_trading_enabled=False,
    )

    asyncio.run(
        executor.execute_trade(
            signal_score=0.8,
            current_price=50000.0,
            orderbook={"bids": [[49999.0, 2.0]], "asks": [[50001.0, 2.0]]},
            explanation="live blocked",
            rationale="live blocked",
        )
    )

    assert reports == []
    assert broker.get_open_orders() == []


def test_executor_blocks_orders_below_min_notional():
    reports = []
    guard = RiskGuard(total_capital=100000.0)
    broker = PaperBroker(initial_balance=100000.0, fill_ratio_per_tick=1.0)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
        min_order_notional_usd=20000.0,
    )
    executor.simulated_order_margin = 1000.0

    asyncio.run(
        executor.execute_trade(
            signal_score=0.8,
            current_price=50000.0,
            orderbook={"bids": [[49999.0, 2.0]], "asks": [[50001.0, 2.0]]},
            explanation="min notional",
            rationale="min notional",
        )
    )

    assert reports == []
    assert broker.get_open_orders() == []
