import asyncio

try:
    from backend.execution.virtual_account import (
        build_default_replay_scenario,
        build_replay_regimes,
        run_replay_parameter_grid,
        run_replay_session,
    )
except ImportError:
    from execution.virtual_account import (
        build_default_replay_scenario,
        build_replay_regimes,
        run_replay_parameter_grid,
        run_replay_session,
    )


def test_default_replay_scenario_shape():
    scenario = build_default_replay_scenario()

    assert len(scenario) == 5
    assert scenario[0]["type"] == "signal"
    assert scenario[1]["type"] == "reconcile"
    assert scenario[-1]["signal_score"] < 0


def test_run_replay_session_produces_partial_fill_reprice_cancel_and_flat_close(tmp_path):
    ledger_path = tmp_path / "replay_ledger.jsonl"

    result = asyncio.run(
        run_replay_session(
            ledger_path=str(ledger_path),
            output_dir=None,
            fill_ratio_per_tick=0.3,
            order_timeout_sec=0.01,
            max_reprice_attempts=1,
        )
    )

    summary = result["report"]["summary"]
    order_durations = result["report"]["order_durations"]
    order_timelines = result["report"]["order_timelines"]

    assert summary["accepted_orders"] == 3
    assert summary["filled_orders"] == 1
    assert summary["canceled_orders"] == 2
    assert summary["rejected_orders"] == 0
    assert summary["reprice_events"] == 1
    assert summary["fill_events"] == 2
    assert summary["final_net_amount"] == 0.0

    assert any(
        any(event["status"] == "PARTIALLY_FILLED" for event in timeline)
        for timeline in order_timelines.values()
    )
    assert any(item["terminal_status"] == "CANCELED" for item in order_durations.values())
    assert any(item["terminal_status"] == "FILLED" for item in order_durations.values())


def test_replay_regimes_include_multiple_market_states():
    regimes = build_replay_regimes()

    assert "baseline" in regimes
    assert "trending_breakout" in regimes
    assert "choppy_reversal" in regimes
    assert "range_reversion" in regimes


def test_run_replay_parameter_grid_returns_comparison_rows():
    rows = asyncio.run(
        run_replay_parameter_grid(
            regimes=["baseline", "trending_breakout"],
            parameter_grid=[
                {"fill_ratio_per_tick": 0.3, "order_timeout_sec": 0.01, "max_reprice_attempts": 1},
                {"fill_ratio_per_tick": 0.3, "order_timeout_sec": 0.05, "max_reprice_attempts": 1},
            ],
        )
    )

    assert len(rows) == 4
    assert all("return_usd" in row for row in rows)
    assert all("fill_rate" in row for row in rows)
    assert all("cancel_rate" in row for row in rows)
    assert all("reprice_events" in row for row in rows)
