import json

try:
    from backend.service_executor import ExecutionNode
except ImportError:
    from service_executor import ExecutionNode


def _write_replay_report(path):
    payload = {
        "recommendations": {
            "aggressive": [
                {
                    "regime": "baseline",
                    "recommended_parameters": {
                        "fill_ratio_per_tick": 0.5,
                        "order_timeout_sec": 0.01,
                        "max_reprice_attempts": 1,
                    },
                }
            ],
            "conservative": [
                {
                    "regime": "baseline",
                    "recommended_parameters": {
                        "fill_ratio_per_tick": 0.3,
                        "order_timeout_sec": 0.05,
                        "max_reprice_attempts": 1,
                    },
                },
                {
                    "regime": "trending_breakout",
                    "recommended_parameters": {
                        "fill_ratio_per_tick": 0.3,
                        "order_timeout_sec": 0.05,
                        "max_reprice_attempts": 1,
                    },
                }
            ],
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_champion_candidate(path):
    payload = {
        "candidate_id": "challenger-20260312013110",
        "promotion_stage": "champion_challenger",
        "deployment_profile": "conservative",
        "candidate_context": {
            "best_strategy": "vwap_reversion",
            "source": "service_evolution:vwap_reversion",
            "parameters": {"strategy_type": "vwap_reversion", "vwap_threshold": 0.003},
        },
        "validation_snapshot": {
            "status": "passed",
            "global_status": "passed",
            "family_fit_status": "passed",
            "family_summary": {
                "best_preferred_regime": "trending_breakout",
                "preferred_regimes": ["baseline", "trending_breakout"],
            },
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_execution_node_applies_profile_from_replay_report(tmp_path, monkeypatch):
    report_path = tmp_path / "latest_replay_grid_report.json"
    _write_replay_report(report_path)
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("REPLAY_GRID_REPORT_PATH", str(report_path))
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "conservative")
    monkeypatch.setenv("EXECUTION_REGIME", "baseline")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))

    node = ExecutionNode()

    assert node.paper_broker.fill_ratio_per_tick == 0.3
    assert node.executor.order_timeout_sec == 0.05
    assert node.executor.max_reprice_attempts == 1


def test_execution_node_loads_shadow_safety_controls(tmp_path, monkeypatch):
    report_path = tmp_path / "latest_replay_grid_report.json"
    _write_replay_report(report_path)
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("REPLAY_GRID_REPORT_PATH", str(report_path))
    monkeypatch.setenv("EXECUTION_MODE", "shadow")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setenv("MIN_ORDER_NOTIONAL_USD", "25")
    monkeypatch.setenv("MIN_ORDER_AMOUNT_BTC", "0.0002")
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "conservative")
    monkeypatch.setenv("EXECUTION_REGIME", "baseline")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))

    node = ExecutionNode()

    assert node.execution_mode == "shadow"
    assert node.live_trading_enabled is False
    assert node.executor.execution_mode == "shadow"
    assert node.executor.min_order_notional_usd == 25.0
    assert node.executor.min_order_amount_btc == 0.0002
    assert node.executor.execution_context["execution_mode"] == "shadow"


def test_execution_node_can_switch_profile_via_config(tmp_path, monkeypatch):
    report_path = tmp_path / "latest_replay_grid_report.json"
    _write_replay_report(report_path)
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("REPLAY_GRID_REPORT_PATH", str(report_path))
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "conservative")
    monkeypatch.setenv("EXECUTION_REGIME", "baseline")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))

    node = ExecutionNode()
    node._apply_execution_config({"deployment_profile": "aggressive", "execution_regime": "baseline"})
    assert node.paper_broker.fill_ratio_per_tick == 0.5
    assert node.executor.order_timeout_sec == 0.01


def test_execution_node_supports_direct_execution_overrides(tmp_path, monkeypatch):
    report_path = tmp_path / "latest_replay_grid_report.json"
    _write_replay_report(report_path)
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("REPLAY_GRID_REPORT_PATH", str(report_path))
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "conservative")
    monkeypatch.setenv("EXECUTION_REGIME", "baseline")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))

    node = ExecutionNode()
    node._apply_execution_config(
        {
            "fillRatioPerTick": 0.42,
            "orderTimeoutSec": 0.02,
            "maxRepriceAttempts": 3,
        }
    )

    assert node.paper_broker.fill_ratio_per_tick == 0.42
    assert node.executor.order_timeout_sec == 0.02
    assert node.executor.max_reprice_attempts == 3


def test_execution_node_loads_champion_candidate_in_validation_only_mode(tmp_path, monkeypatch):
    report_path = tmp_path / "latest_replay_grid_report.json"
    champion_path = tmp_path / "current_champion_candidate.json"
    _write_replay_report(report_path)
    _write_champion_candidate(champion_path)
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("REPLAY_GRID_REPORT_PATH", str(report_path))
    monkeypatch.setenv("CHAMPION_CANDIDATE_PATH", str(champion_path))
    monkeypatch.setenv("CHAMPION_DEPLOYMENT_MODE", "validation_only")
    monkeypatch.setenv("CHAMPION_USE_PREFERRED_REGIME", "true")
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "conservative")
    monkeypatch.setenv("EXECUTION_REGIME", "baseline")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))

    node = ExecutionNode()

    assert node.execution_regime == "trending_breakout"
    assert node.executor.execution_context["champion_candidate_active"] is True
    assert node.executor.execution_context["champion_candidate_id"] == "challenger-20260312013110"
    assert node.executor.execution_context["champion_best_preferred_regime"] == "trending_breakout"


def test_execution_node_keeps_default_path_when_champion_mode_disabled(tmp_path, monkeypatch):
    report_path = tmp_path / "latest_replay_grid_report.json"
    champion_path = tmp_path / "current_champion_candidate.json"
    _write_replay_report(report_path)
    _write_champion_candidate(champion_path)
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("REPLAY_GRID_REPORT_PATH", str(report_path))
    monkeypatch.setenv("CHAMPION_CANDIDATE_PATH", str(champion_path))
    monkeypatch.setenv("CHAMPION_DEPLOYMENT_MODE", "disabled")
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "conservative")
    monkeypatch.setenv("EXECUTION_REGIME", "baseline")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))

    node = ExecutionNode()

    assert node.execution_regime == "baseline"
    assert node.executor.execution_context["champion_candidate_active"] is False
