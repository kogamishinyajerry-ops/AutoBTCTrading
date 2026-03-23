import asyncio
import json

try:
    import backend.execution.challenger_validation as challenger_validation_module
    from backend.execution.challenger_validation import (
        build_candidate_validation_plan,
        evaluate_validation_result,
        load_candidate_registry,
        load_validation_registry,
        run_candidate_backtest,
        select_candidates,
        select_candidate,
        validate_candidate,
        validate_candidates_batch,
    )
except ImportError:
    import execution.challenger_validation as challenger_validation_module
    from execution.challenger_validation import (
        build_candidate_validation_plan,
        evaluate_validation_result,
        load_candidate_registry,
        load_validation_registry,
        run_candidate_backtest,
        select_candidates,
        select_candidate,
        validate_candidate,
        validate_candidates_batch,
    )


def test_select_candidate_prefers_latest_challenger(tmp_path):
    registry_path = tmp_path / "challenger_candidates.jsonl"
    registry_path.write_text(
        "\n".join(
            [
                json.dumps({"candidate_id": "old", "status": "challenger"}),
                json.dumps({"candidate_id": "skip", "status": "promoted"}),
                json.dumps({"candidate_id": "new", "status": "challenger"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = load_candidate_registry(str(registry_path))
    candidate = select_candidate(rows)

    assert candidate["candidate_id"] == "new"


def test_evaluate_validation_result_requires_zero_reprice_baseline():
    result = evaluate_validation_result(
        {
            "report": {
                "summary": {
                    "final_equity": 100001.0,
                    "cancel_rate": 0.0,
                    "reprice_events": 0,
                    "final_net_amount": 0.0,
                },
                "profile_regime_breakdown": {
                    "conservative|baseline": {
                        "fill_rate": 0.5,
                        "cancel_rate": 0.0,
                        "reprice_events": 0,
                        "max_reprice_count": 0,
                        "final_equity": 100001.0,
                    }
                },
            }
        },
        deployment_profile="conservative",
        initial_balance=100000.0,
        max_cancel_rate=0.25,
        max_reprice_events=0,
        strategy_backtest={"total_return_pct": 1.0, "sharpe_ratio": 1.2},
        validation_plan={"preferred_regimes": ["baseline"]},
    )

    assert result["status"] == "passed"
    assert result["global_status"] == "passed"
    assert result["family_fit_status"] == "passed"
    assert result["checks"]["baseline_zero_reprice_pass"] is True
    assert result["checks"]["strategy_return_pass"] is True
    assert result["checks"]["preferred_regime_equity_pass"] is True


def test_build_candidate_validation_plan_prefers_family_regimes():
    plan = build_candidate_validation_plan(
        {
            "best_strategy": "vwap_reversion",
            "parameters": {"strategy_type": "vwap_reversion", "vwap_threshold": 0.003},
        },
        base_cycles=8,
        fallback_regimes=["baseline", "trending_breakout"],
    )

    assert plan["strategy_type"] == "vwap_reversion"
    assert plan["cycles"] == 12
    assert plan["preferred_regimes"] == ["baseline", "range_reversion"]
    assert plan["regimes"][:2] == ["baseline", "range_reversion"]


def test_run_candidate_backtest_returns_summary(monkeypatch):
    class FakeAIOptimizer:
        def load_real_data(self):
            return [1] * 1000

    class FakePortfolio:
        def stats(self):
            return {
                "Total Return [%]": 1.5,
                "Sharpe Ratio": 1.1,
                "Max Drawdown [%]": -3.2,
                "Total Trades": 8,
            }

    class FakeBacktester:
        def __init__(self):
            self.df = None

        def load_mock_data(self, size=100000):
            self.df = [0] * size

        def run_strategy(self, df=None, strategy_type="ema_cross", **params):
            return FakePortfolio()

    monkeypatch.setattr(challenger_validation_module, "AIOptimizer", FakeAIOptimizer)
    monkeypatch.setattr(challenger_validation_module, "VectorizedBacktester", FakeBacktester)

    summary = run_candidate_backtest(
        {
            "best_strategy": "macd",
            "parameters": {"strategy_type": "macd", "fast_window": 10, "slow_window": 30, "signal_window": 9},
        }
    )

    assert summary["strategy_type"] == "macd"
    assert summary["total_return_pct"] == 1.5
    assert summary["sharpe_ratio"] == 1.1


def test_validate_candidate_writes_validation_registry(tmp_path):
    replay_grid_path = tmp_path / "latest_replay_grid_report.json"
    replay_grid_path.write_text(
        json.dumps(
            {
                "recommendations": {
                    "conservative": [
                        {
                            "regime": "baseline",
                            "recommended_parameters": {
                                "fill_ratio_per_tick": 0.3,
                                "order_timeout_sec": 0.08,
                                "max_reprice_attempts": 0,
                            },
                        },
                        {
                            "regime": "trending_breakout",
                            "recommended_parameters": {
                                "fill_ratio_per_tick": 0.3,
                                "order_timeout_sec": 0.05,
                                "max_reprice_attempts": 1,
                            },
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    validation_registry_path = tmp_path / "challenger_validations.jsonl"
    output_dir = tmp_path / "reports"
    candidate = {
        "candidate_id": "challenger-001",
        "status": "challenger",
    }

    row = asyncio.run(
        validate_candidate(
            candidate=candidate,
            output_dir=str(output_dir),
            deployment_profile="conservative",
            regimes=["baseline", "trending_breakout"],
            cycles=2,
            initial_balance=100000.0,
            replay_grid_report_path=str(replay_grid_path),
            validation_registry_path=str(validation_registry_path),
            max_cancel_rate=0.25,
            max_reprice_events=1,
        )
    )

    lines = [json.loads(line) for line in validation_registry_path.read_text(encoding="utf-8").splitlines()]
    assert row["candidate_id"] == "challenger-001"
    assert lines[0]["candidate_id"] == "challenger-001"
    assert lines[0]["candidate_context"]["candidate_id"] == "challenger-001"
    assert lines[0]["validation_plan"]["preferred_regimes"] == ["baseline", "trending_breakout"]
    assert "family_fit_status" in lines[0]["validation"]
    assert "validation" in lines[0]
    assert (output_dir / "challenger_validation_challenger-001.jsonl").exists()


def test_select_candidates_can_filter_unvalidated(tmp_path):
    candidates = [
        {"candidate_id": "a", "status": "challenger"},
        {"candidate_id": "b", "status": "challenger"},
        {"candidate_id": "c", "status": "promoted"},
    ]
    validation_path = tmp_path / "challenger_validations.jsonl"
    validation_path.write_text(json.dumps({"candidate_id": "a"}) + "\n", encoding="utf-8")

    rows = select_candidates(
        candidates,
        latest_n=5,
        only_unvalidated=True,
        validation_rows=load_validation_registry(str(validation_path)),
    )

    assert [row["candidate_id"] for row in rows] == ["b"]


def test_validate_candidates_batch_returns_multiple_rows(tmp_path):
    replay_grid_path = tmp_path / "latest_replay_grid_report.json"
    replay_grid_path.write_text(
        json.dumps(
            {
                "recommendations": {
                    "conservative": [
                        {
                            "regime": "baseline",
                            "recommended_parameters": {
                                "fill_ratio_per_tick": 0.3,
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
    output_dir = tmp_path / "reports"
    rows = asyncio.run(
        validate_candidates_batch(
            candidates=[
                {"candidate_id": "challenger-001", "status": "challenger"},
                {"candidate_id": "challenger-002", "status": "challenger"},
            ],
            output_dir=str(output_dir),
            deployment_profile="conservative",
            regimes=["baseline"],
            cycles=1,
            initial_balance=100000.0,
            replay_grid_report_path=str(replay_grid_path),
            validation_registry_path=str(tmp_path / "challenger_validations.jsonl"),
            max_cancel_rate=0.25,
            max_reprice_events=0,
        )
    )

    assert len(rows) == 2
