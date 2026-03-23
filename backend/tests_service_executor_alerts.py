import asyncio
import json
from unittest.mock import patch

try:
    import backend.service_executor as service_executor_module
    from backend.service_executor import ExecutionNode
except ImportError:
    import service_executor as service_executor_module
    from service_executor import ExecutionNode


def test_execution_node_sends_immediate_alert_for_baseline_reprice(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RUNTIME_ALERT_LOG_PATH", str(tmp_path / "runtime_alerts.jsonl"))
    monkeypatch.setenv("BASELINE_ALERT_STREAK_THRESHOLD", "1")

    node = ExecutionNode()
    sent_messages = []

    async def _fake_alert(message: str):
        sent_messages.append(message)

    node.send_telegram_alert = _fake_alert

    report = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_1",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }

    asyncio.run(node._maybe_send_baseline_execution_alert(report))

    assert len(sent_messages) == 1
    assert "Immediate baseline execution alert" in sent_messages[0]
    assert "Conservative baseline degraded to reprice-active path during runtime." in sent_messages[0]
    logged = [json.loads(line) for line in (tmp_path / "runtime_alerts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(logged) == 1
    assert logged[0]["type"] == "runtime_baseline_alert"
    assert logged[0]["order_id"] == "paper_1"


def test_execution_node_respects_baseline_alert_streak_threshold(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RUNTIME_ALERT_LOG_PATH", str(tmp_path / "runtime_alerts.jsonl"))
    monkeypatch.setenv("BASELINE_ALERT_STREAK_THRESHOLD", "2")

    node = ExecutionNode()
    sent_messages = []

    async def _fake_alert(message: str):
        sent_messages.append(message)

    node.send_telegram_alert = _fake_alert

    first = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_1",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }
    second = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_2",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }

    asyncio.run(node._maybe_send_baseline_execution_alert(first))
    asyncio.run(node._maybe_send_baseline_execution_alert(second))

    assert len(sent_messages) == 1
    assert "Order ID: paper_2" in sent_messages[0]


def test_execution_node_resets_baseline_alert_streak_after_clean_baseline(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RUNTIME_ALERT_LOG_PATH", str(tmp_path / "runtime_alerts.jsonl"))
    monkeypatch.setenv("BASELINE_ALERT_STREAK_THRESHOLD", "2")

    node = ExecutionNode()
    sent_messages = []

    async def _fake_alert(message: str):
        sent_messages.append(message)

    node.send_telegram_alert = _fake_alert

    degraded = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_1",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }
    clean = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "",
        "order_id": "paper_1",
        "lifecycle": {"reprice_count": 0},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }

    asyncio.run(node._maybe_send_baseline_execution_alert(degraded))
    asyncio.run(node._maybe_send_baseline_execution_alert(clean))
    asyncio.run(node._maybe_send_baseline_execution_alert(degraded))

    assert sent_messages == []


def test_execution_node_throttles_alerts_with_cooldown(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RUNTIME_ALERT_LOG_PATH", str(tmp_path / "runtime_alerts.jsonl"))
    monkeypatch.setenv("BASELINE_ALERT_STREAK_THRESHOLD", "1")
    monkeypatch.setenv("BASELINE_ALERT_COOLDOWN_SEC", "60")

    node = ExecutionNode()
    sent_messages = []

    async def _fake_alert(message: str):
        sent_messages.append(message)

    node.send_telegram_alert = _fake_alert

    first = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_1",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }
    second = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_2",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }

    with patch.object(service_executor_module.time, "time", side_effect=[100.0, 120.0]):
        asyncio.run(node._maybe_send_baseline_execution_alert(first))
        asyncio.run(node._maybe_send_baseline_execution_alert(second))

    assert len(sent_messages) == 1
    assert "Order ID: paper_1" in sent_messages[0]
    assert "Alert Cooldown Sec: 60.0" in sent_messages[0]


def test_execution_node_allows_new_alert_after_cooldown(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RUNTIME_ALERT_LOG_PATH", str(tmp_path / "runtime_alerts.jsonl"))
    monkeypatch.setenv("BASELINE_ALERT_STREAK_THRESHOLD", "1")
    monkeypatch.setenv("BASELINE_ALERT_COOLDOWN_SEC", "60")

    node = ExecutionNode()
    sent_messages = []

    async def _fake_alert(message: str):
        sent_messages.append(message)

    node.send_telegram_alert = _fake_alert

    first = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_1",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }
    second = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_2",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }

    with patch.object(service_executor_module.time, "time", side_effect=[100.0, 161.0]):
        asyncio.run(node._maybe_send_baseline_execution_alert(first))
        asyncio.run(node._maybe_send_baseline_execution_alert(second))

    assert len(sent_messages) == 2
    assert "Order ID: paper_2" in sent_messages[1]


def test_execution_node_appends_runtime_alert_log_for_each_sent_alert(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("TRADE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RUNTIME_ALERT_LOG_PATH", str(tmp_path / "runtime_alerts.jsonl"))
    monkeypatch.setenv("BASELINE_ALERT_STREAK_THRESHOLD", "1")
    monkeypatch.setenv("BASELINE_ALERT_COOLDOWN_SEC", "0")

    node = ExecutionNode()
    sent_messages = []

    async def _fake_alert(message: str):
        sent_messages.append(message)

    node.send_telegram_alert = _fake_alert

    first = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_1",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }
    second = {
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "reason": "timeout_reprice",
        "order_id": "paper_2",
        "lifecycle": {"reprice_count": 1},
        "execution_context": {
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
        },
    }

    asyncio.run(node._maybe_send_baseline_execution_alert(first))
    asyncio.run(node._maybe_send_baseline_execution_alert(second))

    logged = [json.loads(line) for line in (tmp_path / "runtime_alerts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(sent_messages) == 2
    assert len(logged) == 2
    assert logged[0]["order_id"] == "paper_1"
    assert logged[1]["order_id"] == "paper_2"
