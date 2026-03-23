import asyncio
import json

try:
    from backend.execution.long_paper_validation import plan_regime_schedule, run_long_paper_validation
    from backend.execution.virtual_account import get_candidate_replay_scenario
except ImportError:
    from execution.long_paper_validation import plan_regime_schedule, run_long_paper_validation
    from execution.virtual_account import get_candidate_replay_scenario


def test_long_paper_validation_generates_grouped_report(tmp_path):
    ledger_path = tmp_path / "long_validation_ledger.jsonl"
    output_dir = tmp_path / "reports"

    result = asyncio.run(
        run_long_paper_validation(
            ledger_path=str(ledger_path),
            output_dir=str(output_dir),
            cycles=4,
            regimes=["baseline", "trending_breakout"],
            initial_balance=100000.0,
            deployment_profile="conservative",
        )
    )

    assert ledger_path.exists()
    assert result["report"]["summary"]["events"] > 0
    assert "conservative|baseline" in result["report"]["profile_regime_breakdown"]
    assert "conservative|trending_breakout" in result["report"]["profile_regime_breakdown"]
    assert (output_dir / "latest_execution_report.json").exists()


def test_plan_regime_schedule_suppresses_jittery_switches():
    schedule = plan_regime_schedule(
        regimes=["baseline", "choppy_reversal", "baseline", "choppy_reversal"],
        cycles=8,
        stabilize_regimes=True,
        regime_confirm_cycles=2,
        regime_cooldown_sec=120.0,
        cycle_interval_sec=30.0,
    )

    assert schedule["requested_switches"] == 7
    assert schedule["effective_switches"] == 0
    assert schedule["suppressed_switches"] == 4
    assert schedule["effective"] == ["baseline"] * 8


def test_long_paper_validation_uses_replay_recommendations(tmp_path):
    ledger_path = tmp_path / "long_validation_with_report.jsonl"
    report_path = tmp_path / "latest_replay_grid_report.json"
    report_path.write_text(
        json.dumps(
            {
                "recommendations": {
                    "conservative": [
                        {
                            "regime": "baseline",
                            "recommended_parameters": {
                                "fill_ratio_per_tick": 0.2,
                                "order_timeout_sec": 0.08,
                                "max_reprice_attempts": 0,
                            },
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    result = asyncio.run(
        run_long_paper_validation(
            ledger_path=str(ledger_path),
            output_dir=None,
            cycles=1,
            regimes=["baseline"],
            initial_balance=100000.0,
            deployment_profile="conservative",
            replay_grid_report_path=str(report_path),
        )
    )

    assert result["report"]["summary"]["events"] > 0
    assert result["regime_schedule"]["replay_grid_report_path"] == str(report_path)
    assert result["report"]["profile_regime_breakdown"]["conservative|baseline"]["reprice_events"] == 0


def test_candidate_replay_scenario_changes_with_strategy_family():
    vwap_scenario = get_candidate_replay_scenario(
        "range_reversion",
        candidate={
            "candidate_id": "challenger-vwap",
            "best_strategy": "vwap_reversion",
            "parameters": {"strategy_type": "vwap_reversion", "vwap_threshold": 0.003},
        },
    )
    macd_scenario = get_candidate_replay_scenario(
        "range_reversion",
        candidate={
            "candidate_id": "challenger-macd",
            "best_strategy": "macd",
            "parameters": {"strategy_type": "macd", "signal_window": 10},
        },
    )

    assert vwap_scenario[0]["candidate_profile"].startswith("vwap_reversion")
    assert macd_scenario[0]["candidate_profile"] == "macd"
    assert vwap_scenario[0]["current_price"] != macd_scenario[0]["current_price"]


def test_long_paper_validation_stamps_candidate_context(tmp_path):
    ledger_path = tmp_path / "candidate_long_validation.jsonl"
    result = asyncio.run(
        run_long_paper_validation(
            ledger_path=str(ledger_path),
            output_dir=None,
            cycles=1,
            regimes=["range_reversion"],
            initial_balance=100000.0,
            deployment_profile="conservative",
            candidate={
                "candidate_id": "challenger-vwap",
                "source": "service_evolution:vwap_reversion",
                "best_strategy": "vwap_reversion",
                "parameters": {"strategy_type": "vwap_reversion", "vwap_threshold": 0.003},
            },
        )
    )

    entries = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    assert result["candidate_context"]["candidate_id"] == "challenger-vwap"
    assert any(entry.get("candidate_id") == "challenger-vwap" for entry in entries)
    assert any((entry.get("payload") or {}).get("candidate_context", {}).get("strategy_type") == "vwap_reversion" for entry in entries)
