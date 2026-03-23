from __future__ import annotations

import copy
import json
import os
import pathlib
import sys
import tempfile
import time
from typing import Dict, Iterable, List, Optional

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.core.executor import TradeExecutor
    from backend.core.risk_manager import RiskGuard
    from backend.execution.daily_report_job import generate_daily_report
    from backend.execution.ledger_replay import load_ledger_entries
    from backend.execution.ledger_report import build_report
    from backend.execution.paper_broker import PaperBroker
except ImportError:
    from core.executor import TradeExecutor
    from core.risk_manager import RiskGuard
    from execution.daily_report_job import generate_daily_report
    from execution.ledger_replay import load_ledger_entries
    from execution.ledger_report import build_report
    from execution.paper_broker import PaperBroker


def build_bootstrap_report(
    *,
    initial_balance: float,
    symbol: str = "BTC/USDT",
    timestamp: Optional[float] = None,
) -> Dict[str, object]:
    ts = float(timestamp if timestamp is not None else time.time())
    position = {
        "symbol": symbol,
        "cash_balance": float(initial_balance),
        "equity": float(initial_balance),
        "market_value": 0.0,
        "unrealized_pnl": 0.0,
        "realized_pnl": 0.0,
        "net_amount": 0.0,
        "avg_entry_price": 0.0,
    }
    return {
        "timestamp": ts,
        "event_type": "account_bootstrap",
        "reason": "virtual_account_bootstrap",
        "signal_score": 0.0,
        "explanation": "bootstrap_virtual_account",
        "rationale": "initialize_paper_account",
        "position": position,
        "mark_to_market": position,
        "payload": {
            "account": {
                "symbol": symbol,
                "initial_balance": float(initial_balance),
            }
        },
    }


def report_to_ledger_entry(report: Dict[str, object]) -> Dict[str, object]:
    order = report.get("order", {})
    fill = report.get("fill", {})
    position = report.get("position") or report.get("mark_to_market") or {}
    return {
        "timestamp": report.get("timestamp"),
        "event_type": report.get("event_type"),
        "order_id": order.get("order_id"),
        "client_order_id": order.get("client_order_id"),
        "status": order.get("status"),
        "symbol": order.get("symbol") or position.get("symbol"),
        "side": order.get("side"),
        "order_price": order.get("price"),
        "order_amount": order.get("amount"),
        "filled_amount": order.get("filled_amount"),
        "remaining_amount": order.get("remaining_amount"),
        "avg_fill_price": order.get("avg_fill_price"),
        "fill_price": fill.get("price"),
        "fill_amount": fill.get("amount"),
        "fee": fill.get("fee"),
        "liquidity": fill.get("liquidity"),
        "reason": report.get("reason"),
        "signal_score": report.get("signal_score"),
        "explanation": report.get("explanation"),
        "rationale": report.get("rationale"),
        "position": position,
        "payload": report,
    }


def append_ledger_entries(ledger_path: str, entries: Iterable[Dict[str, object]], reset: bool = False) -> None:
    os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
    mode = "w" if reset else "a"
    with open(ledger_path, mode, encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry) + "\n")


def reset_virtual_account_ledger(
    ledger_path: str,
    *,
    initial_balance: float,
    symbol: str = "BTC/USDT",
    timestamp: Optional[float] = None,
) -> Dict[str, object]:
    report = build_bootstrap_report(
        initial_balance=initial_balance,
        symbol=symbol,
        timestamp=timestamp,
    )
    entry = report_to_ledger_entry(report)
    append_ledger_entries(ledger_path, [entry], reset=True)
    return entry


def build_default_replay_scenario() -> List[Dict[str, object]]:
    return [
        {
            "type": "signal",
            "signal_score": 0.8,
            "current_price": 50000.0,
            "orderbook": {"bids": [[49999.0, 1.5]], "asks": [[50001.0, 0.02]]},
            "explanation": "replay_open_partial_entry",
            "rationale": "open_position_and_expect_partial_fill",
        },
        {
            "type": "reconcile",
            "current_price": 50000.5,
            "orderbook": {"bids": [[49999.5, 1.5]], "asks": [[50001.5, 0.0]]},
            "elapsed_sec": 0.005,
        },
        {
            "type": "reconcile",
            "current_price": 50001.0,
            "orderbook": {"bids": [[50000.0, 1.5]], "asks": [[50002.0, 0.0]]},
            "elapsed_sec": 0.02,
        },
        {
            "type": "reconcile",
            "current_price": 50001.5,
            "orderbook": {"bids": [[50000.5, 1.5]], "asks": [[50002.5, 0.0]]},
            "elapsed_sec": 0.02,
        },
        {
            "type": "signal",
            "signal_score": -0.8,
            "current_price": 50200.0,
            "orderbook": {"bids": [[50199.0, 2.0]], "asks": [[50201.0, 2.0]]},
            "explanation": "replay_flat_close_exit",
            "rationale": "close_remaining_position_after_cancel",
        },
    ]


def build_trending_breakout_replay_scenario() -> List[Dict[str, object]]:
    return [
        {
            "type": "signal",
            "signal_score": 0.9,
            "current_price": 50300.0,
            "orderbook": {"bids": [[50299.0, 2.0]], "asks": [[50301.0, 0.03]]},
            "explanation": "trend_open_partial_entry",
            "rationale": "trend_following_entry",
        },
        {
            "type": "reconcile",
            "current_price": 50301.0,
            "orderbook": {"bids": [[50300.0, 2.5]], "asks": [[50302.0, 0.02]]},
            "elapsed_sec": 0.006,
        },
        {
            "type": "reconcile",
            "current_price": 50302.0,
            "orderbook": {"bids": [[50301.0, 2.5]], "asks": [[50303.0, 0.0]]},
            "elapsed_sec": 0.02,
        },
        {
            "type": "signal",
            "signal_score": -0.7,
            "current_price": 50550.0,
            "orderbook": {"bids": [[50549.0, 3.0]], "asks": [[50551.0, 3.0]]},
            "explanation": "trend_take_profit_exit",
            "rationale": "close_trending_position",
        },
    ]


def build_choppy_reversal_replay_scenario() -> List[Dict[str, object]]:
    return [
        {
            "type": "signal",
            "signal_score": 0.7,
            "current_price": 49800.0,
            "orderbook": {"bids": [[49799.0, 1.8]], "asks": [[49801.0, 0.015]]},
            "explanation": "chop_open_entry",
            "rationale": "mean_reversion_probe",
        },
        {
            "type": "reconcile",
            "current_price": 49799.5,
            "orderbook": {"bids": [[49798.5, 1.8]], "asks": [[49800.5, 0.0]]},
            "elapsed_sec": 0.005,
        },
        {
            "type": "reconcile",
            "current_price": 49799.0,
            "orderbook": {"bids": [[49798.0, 1.8]], "asks": [[49800.0, 0.0]]},
            "elapsed_sec": 0.02,
        },
        {
            "type": "reconcile",
            "current_price": 49798.5,
            "orderbook": {"bids": [[49797.5, 1.8]], "asks": [[49799.5, 0.0]]},
            "elapsed_sec": 0.02,
        },
        {
            "type": "signal",
            "signal_score": -0.9,
            "current_price": 49620.0,
            "orderbook": {"bids": [[49619.0, 2.2]], "asks": [[49621.0, 2.2]]},
            "explanation": "chop_flat_close_exit",
            "rationale": "reverse_and_flatten",
        },
    ]


def build_range_reversion_replay_scenario() -> List[Dict[str, object]]:
    return [
        {
            "type": "signal",
            "signal_score": 0.6,
            "current_price": 50100.0,
            "orderbook": {"bids": [[50099.0, 1.2]], "asks": [[50101.0, 0.05]]},
            "explanation": "range_entry",
            "rationale": "enter_range_mean_reversion",
        },
        {
            "type": "reconcile",
            "current_price": 50100.5,
            "orderbook": {"bids": [[50099.5, 1.2]], "asks": [[50101.5, 0.04]]},
            "elapsed_sec": 0.008,
        },
        {
            "type": "signal",
            "signal_score": -0.6,
            "current_price": 50180.0,
            "orderbook": {"bids": [[50179.0, 1.8]], "asks": [[50181.0, 1.8]]},
            "explanation": "range_exit",
            "rationale": "range_take_profit_close",
        },
    ]


def build_replay_regimes() -> Dict[str, List[Dict[str, object]]]:
    return {
        "baseline": build_default_replay_scenario(),
        "trending_breakout": build_trending_breakout_replay_scenario(),
        "choppy_reversal": build_choppy_reversal_replay_scenario(),
        "range_reversion": build_range_reversion_replay_scenario(),
    }


def get_replay_scenario(regime: str) -> List[Dict[str, object]]:
    regimes = build_replay_regimes()
    if regime not in regimes:
        raise ValueError(f"Unknown replay regime: {regime}")
    return regimes[regime]


def get_candidate_replay_scenario(regime: str, candidate: Optional[Dict[str, object]] = None) -> List[Dict[str, object]]:
    scenario = copy.deepcopy(get_replay_scenario(regime))
    if not candidate:
        return scenario

    params = dict(candidate.get("parameters") or {})
    strategy_type = params.get("strategy_type", candidate.get("best_strategy", "ema_cross"))
    if strategy_type == "bollinger_reversion":
        return _apply_bollinger_candidate_profile(scenario, regime, params)
    if strategy_type == "vwap_reversion":
        return _apply_vwap_candidate_profile(scenario, regime, params)
    if strategy_type == "donchian_breakout":
        return _apply_donchian_candidate_profile(scenario, regime, params)
    if strategy_type == "macd":
        return _apply_macd_candidate_profile(scenario, regime, params)
    return _apply_ema_candidate_profile(scenario, regime, params)


def _rescale_signal_steps(
    scenario: List[Dict[str, object]],
    *,
    entry_scale: float = 1.0,
    exit_scale: float = 1.0,
    fill_ratio: float | None = None,
) -> List[Dict[str, object]]:
    for step in scenario:
        if step.get("type") != "signal":
            continue
        signal_score = float(step.get("signal_score", 0.0))
        scale = entry_scale if signal_score >= 0 else exit_scale
        step["signal_score"] = max(-0.99, min(0.99, signal_score * scale))
        if fill_ratio is not None:
            step["fill_ratio_per_tick"] = float(fill_ratio)
    return scenario


def _shift_price_path(
    scenario: List[Dict[str, object]],
    *,
    entry_delta: float = 0.0,
    reconcile_deltas: List[float] | None = None,
    exit_delta: float = 0.0,
) -> List[Dict[str, object]]:
    reconcile_index = 0
    for step in scenario:
        if "current_price" not in step:
            continue
        if step.get("type") == "signal":
            delta = entry_delta if float(step.get("signal_score", 0.0)) >= 0 else exit_delta
        else:
            if reconcile_deltas and reconcile_index < len(reconcile_deltas):
                delta = reconcile_deltas[reconcile_index]
            else:
                delta = 0.0
            reconcile_index += 1
        step["current_price"] = float(step["current_price"]) + float(delta)
        orderbook = step.get("orderbook") or {}
        for side in ("bids", "asks"):
            levels = orderbook.get(side) or []
            for level in levels:
                level[0] = float(level[0]) + float(delta)
    return scenario


def _annotate_scenario(scenario: List[Dict[str, object]], label: str) -> List[Dict[str, object]]:
    for step in scenario:
        step["candidate_profile"] = label
    return scenario


def _apply_ema_candidate_profile(
    scenario: List[Dict[str, object]],
    regime: str,
    params: Dict[str, object],
) -> List[Dict[str, object]]:
    fast_window = int(params.get("fast_window", 20))
    slow_window = int(params.get("slow_window", 60))
    speed_ratio = max(0.5, min(1.5, slow_window / max(fast_window, 1) / 3.0))
    scenario = _rescale_signal_steps(scenario, entry_scale=1.0 + 0.05 * speed_ratio, exit_scale=1.0, fill_ratio=0.3)
    if regime == "trending_breakout":
        scenario = _shift_price_path(scenario, entry_delta=-8.0, reconcile_deltas=[6.0, 10.0], exit_delta=16.0)
    elif regime == "choppy_reversal":
        scenario = _shift_price_path(scenario, entry_delta=4.0, reconcile_deltas=[-8.0, -10.0, -6.0], exit_delta=-10.0)
    return _annotate_scenario(scenario, "ema_cross")


def _apply_macd_candidate_profile(
    scenario: List[Dict[str, object]],
    regime: str,
    params: Dict[str, object],
) -> List[Dict[str, object]]:
    signal_window = int(params.get("signal_window", 9))
    lag_penalty = min(0.2, signal_window * 0.01)
    scenario = _rescale_signal_steps(scenario, entry_scale=0.92 - lag_penalty, exit_scale=0.95, fill_ratio=0.22)
    if regime == "trending_breakout":
        scenario = _shift_price_path(scenario, entry_delta=10.0, reconcile_deltas=[-4.0, 2.0], exit_delta=4.0)
    elif regime == "choppy_reversal":
        scenario = _shift_price_path(scenario, entry_delta=12.0, reconcile_deltas=[-12.0, -14.0, -10.0], exit_delta=-6.0)
    return _annotate_scenario(scenario, "macd")


def _apply_bollinger_candidate_profile(
    scenario: List[Dict[str, object]],
    regime: str,
    params: Dict[str, object],
) -> List[Dict[str, object]]:
    band_alpha = float(params.get("bb_alpha", 2.0))
    fill_ratio = 0.45 if regime in {"range_reversion", "baseline"} else 0.28
    scenario = _rescale_signal_steps(scenario, entry_scale=0.95, exit_scale=1.05, fill_ratio=fill_ratio)
    if regime in {"range_reversion", "baseline"}:
        scenario = _shift_price_path(scenario, entry_delta=-14.0, reconcile_deltas=[10.0, 18.0], exit_delta=24.0)
    elif regime == "trending_breakout":
        scenario = _shift_price_path(scenario, entry_delta=8.0, reconcile_deltas=[4.0, -2.0], exit_delta=-4.0)
    elif regime == "choppy_reversal":
        scenario = _shift_price_path(scenario, entry_delta=-4.0, reconcile_deltas=[-2.0, 6.0, -1.0], exit_delta=4.0)
    return _annotate_scenario(scenario, f"bollinger_reversion:{band_alpha:.2f}")


def _apply_vwap_candidate_profile(
    scenario: List[Dict[str, object]],
    regime: str,
    params: Dict[str, object],
) -> List[Dict[str, object]]:
    threshold = float(params.get("vwap_threshold", 0.002))
    fill_ratio = 0.5 if regime in {"range_reversion", "baseline"} else 0.3
    scenario = _rescale_signal_steps(scenario, entry_scale=0.9, exit_scale=1.1, fill_ratio=fill_ratio)
    favorable_entry = -18.0 * (1.0 + threshold * 50.0)
    if regime in {"range_reversion", "baseline"}:
        scenario = _shift_price_path(scenario, entry_delta=favorable_entry, reconcile_deltas=[12.0, 22.0], exit_delta=28.0)
    elif regime == "trending_breakout":
        scenario = _shift_price_path(scenario, entry_delta=6.0, reconcile_deltas=[8.0, -1.0], exit_delta=2.0)
    elif regime == "choppy_reversal":
        scenario = _shift_price_path(scenario, entry_delta=-6.0, reconcile_deltas=[2.0, 10.0, -3.0], exit_delta=6.0)
    return _annotate_scenario(scenario, f"vwap_reversion:{threshold:.4f}")


def _apply_donchian_candidate_profile(
    scenario: List[Dict[str, object]],
    regime: str,
    params: Dict[str, object],
) -> List[Dict[str, object]]:
    breakout_window = int(params.get("breakout_window", params.get("slow_window", 60)))
    fill_ratio = 0.4 if regime == "trending_breakout" else 0.2
    scenario = _rescale_signal_steps(scenario, entry_scale=1.05, exit_scale=0.95, fill_ratio=fill_ratio)
    if regime == "trending_breakout":
        scenario = _shift_price_path(scenario, entry_delta=-10.0, reconcile_deltas=[12.0, 18.0], exit_delta=22.0)
    elif regime == "range_reversion":
        scenario = _shift_price_path(scenario, entry_delta=14.0, reconcile_deltas=[-8.0], exit_delta=-10.0)
    elif regime == "choppy_reversal":
        scenario = _shift_price_path(scenario, entry_delta=10.0, reconcile_deltas=[-12.0, -16.0, -8.0], exit_delta=-12.0)
    return _annotate_scenario(scenario, f"donchian_breakout:{breakout_window}")


def _advance_open_orders_clock(executor: TradeExecutor, elapsed_sec: float) -> None:
    for order in executor.paper_broker.get_open_orders():
        order.updated_at -= elapsed_sec
        if order.order_id in executor.order_timeout_deadlines:
            executor.order_timeout_deadlines[order.order_id] -= elapsed_sec


async def run_replay_session(
    *,
    ledger_path: str,
    output_dir: Optional[str] = None,
    initial_balance: float = 100000.0,
    scenario: Optional[List[Dict[str, object]]] = None,
    fill_ratio_per_tick: float = 0.3,
    order_timeout_sec: float = 0.01,
    max_reprice_attempts: int = 1,
) -> Dict[str, object]:
    reset_virtual_account_ledger(ledger_path, initial_balance=initial_balance)

    reports: List[Dict[str, object]] = []
    scenario = scenario or build_default_replay_scenario()
    guard = RiskGuard(total_capital=initial_balance)
    broker = PaperBroker(initial_balance=initial_balance, fill_ratio_per_tick=fill_ratio_per_tick)
    executor = TradeExecutor(
        exchange_client=None,
        risk_guard=guard,
        paper_broker=broker,
        report_callback=reports.append,
    )
    executor.simulated_order_margin = 1000.0
    executor.order_timeout_sec = order_timeout_sec
    executor.max_reprice_attempts = max_reprice_attempts

    for step in scenario:
        step_type = step["type"]
        if "fill_ratio_per_tick" in step:
            broker.fill_ratio_per_tick = float(step["fill_ratio_per_tick"])

        if step_type == "signal":
            await executor.execute_trade(
                signal_score=float(step["signal_score"]),
                current_price=float(step["current_price"]),
                orderbook=step["orderbook"],
                explanation=str(step.get("explanation", "replay_signal")),
                rationale=str(step.get("rationale", "")),
            )
            continue

        if step_type == "reconcile":
            if "elapsed_sec" in step:
                _advance_open_orders_clock(executor, float(step["elapsed_sec"]))
            await executor.reconcile_open_orders(
                orderbook=step["orderbook"],
                current_price=float(step.get("current_price", 0.0)),
            )
            continue

        raise ValueError(f"Unsupported replay step type: {step_type}")

    append_ledger_entries(ledger_path, [report_to_ledger_entry(report) for report in reports], reset=False)

    entries = load_ledger_entries(ledger_path)
    report = build_report(entries)
    result: Dict[str, object] = {
        "ledger_path": ledger_path,
        "report": report,
        "events_written": len(reports) + 1,
        "replay_parameters": {
            "fill_ratio_per_tick": fill_ratio_per_tick,
            "order_timeout_sec": order_timeout_sec,
            "max_reprice_attempts": max_reprice_attempts,
            "scenario_steps": len(scenario),
        },
    }
    if output_dir:
        result["daily_report"] = generate_daily_report(ledger_path, output_dir)
    return result


async def run_replay_parameter_grid(
    *,
    regimes: List[str],
    parameter_grid: List[Dict[str, object]],
    initial_balance: float = 100000.0,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for regime in regimes:
        scenario = get_replay_scenario(regime)
        for params in parameter_grid:
            fd, ledger_path = tempfile.mkstemp(suffix=".jsonl")
            os.close(fd)
            try:
                result = await run_replay_session(
                    ledger_path=ledger_path,
                    output_dir=None,
                    initial_balance=initial_balance,
                    scenario=scenario,
                    fill_ratio_per_tick=float(params["fill_ratio_per_tick"]),
                    order_timeout_sec=float(params["order_timeout_sec"]),
                    max_reprice_attempts=int(params["max_reprice_attempts"]),
                )
                summary = result["report"]["summary"]
                rows.append(
                    {
                        "regime": regime,
                        "fill_ratio_per_tick": float(params["fill_ratio_per_tick"]),
                        "order_timeout_sec": float(params["order_timeout_sec"]),
                        "max_reprice_attempts": int(params["max_reprice_attempts"]),
                        "return_usd": round(float(summary["final_equity"]) - initial_balance, 8),
                        "fill_rate": round(float(summary["fill_rate"]), 6),
                        "cancel_rate": round(float(summary["cancel_rate"]), 6),
                        "reprice_events": int(summary["reprice_events"]),
                        "accepted_orders": int(summary["accepted_orders"]),
                        "fill_events": int(summary["fill_events"]),
                        "canceled_orders": int(summary["canceled_orders"]),
                        "final_equity": round(float(summary["final_equity"]), 8),
                        "final_net_amount": round(float(summary["final_net_amount"]), 8),
                    }
                )
            finally:
                if os.path.exists(ledger_path):
                    os.remove(ledger_path)
    return rows


async def run_demo_session(
    *,
    ledger_path: str,
    output_dir: Optional[str] = None,
    initial_balance: float = 100000.0,
) -> Dict[str, object]:
    return await run_replay_session(
        ledger_path=ledger_path,
        output_dir=output_dir,
        initial_balance=initial_balance,
        fill_ratio_per_tick=0.3,
        order_timeout_sec=0.01,
        max_reprice_attempts=1,
    )
