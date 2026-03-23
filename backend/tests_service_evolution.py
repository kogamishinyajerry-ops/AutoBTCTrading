import asyncio
import json
import sys
import types

try:
    from backend.service_evolution import EvolutionNode
except ImportError:
    from service_evolution import EvolutionNode


def test_evolution_node_builds_challenger_candidate(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("EVOLUTION_CANDIDATE_REGISTRY_PATH", str(tmp_path / "challengers.jsonl"))

    node = EvolutionNode()
    candidate = node._build_challenger_candidate(
        best_params={"strategy_type": "ema_cross", "fast_window": 12, "slow_window": 48},
        dataset_rows=12345,
        source="test",
    )

    assert candidate["status"] == "challenger"
    assert candidate["best_strategy"] == "ema_cross"
    assert candidate["training_rows"] == 12345
    assert candidate["parameters"]["fast_window"] == 12
    assert candidate["promotion"]["auto_promote"] is False


def test_evolution_node_appends_candidate_registry(monkeypatch, tmp_path):
    registry_path = tmp_path / "challengers.jsonl"
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("EVOLUTION_CANDIDATE_REGISTRY_PATH", str(registry_path))

    node = EvolutionNode()
    candidate = node._build_challenger_candidate(
        best_params={"strategy_type": "ema_cross", "fast_window": 10, "slow_window": 30},
        dataset_rows=5000,
        source="test",
    )
    node._append_candidate_registry(candidate)

    rows = [json.loads(line) for line in registry_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["candidate_id"] == candidate["candidate_id"]


def test_evolution_node_can_enable_auto_promote(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("EVOLUTION_CANDIDATE_REGISTRY_PATH", str(tmp_path / "challengers.jsonl"))
    monkeypatch.setenv("EVOLUTION_AUTO_PROMOTE", "true")

    node = EvolutionNode()
    candidate = node._build_challenger_candidate(
        best_params={"strategy_type": "ema_cross", "fast_window": 10, "slow_window": 30},
        dataset_rows=5000,
        source="test",
    )

    assert candidate["promotion"]["auto_promote"] is True
    assert candidate["promotion"]["target_channel"] == "nexus:brain:config"


def test_evolution_node_run_cycle_publishes_candidate(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("EVOLUTION_CANDIDATE_REGISTRY_PATH", str(tmp_path / "challengers.jsonl"))

    class FakeAIOptimizer:
        def load_real_data(self):
            return [1] * 1500

        def optimize_strategy_params(self, backtester, trials=30, strategy_choices=None):
            return {"strategy_type": "ema_cross", "fast_window": 11, "slow_window": 44}, types.SimpleNamespace(
                best_value=1.23,
                trials=[1, 2, 3],
            )

        def train_lightgbm_model(self, df):
            return None

    class FakeBacktester:
        def __init__(self):
            self.df = None

        def load_mock_data(self, size=500_000):
            self.df = [0] * size

    ai_module = types.ModuleType("research.ai_trainer")
    ai_module.AIOptimizer = FakeAIOptimizer
    backtester_module = types.ModuleType("research.backtester")
    backtester_module.VectorizedBacktester = FakeBacktester
    monkeypatch.setitem(sys.modules, "research.ai_trainer", ai_module)
    monkeypatch.setitem(sys.modules, "research.backtester", backtester_module)

    node = EvolutionNode()
    candidate = asyncio.run(node.run_evolution_cycle())

    assert candidate is not None
    assert candidate["status"] == "challenger"
    assert candidate["optimization"]["best_value"] == 1.23
    assert candidate["optimization"]["trials"] == 3
    assert candidate["optimization"]["strategy_choices"] == [
        "ema_cross",
        "macd",
        "bollinger_reversion",
        "vwap_reversion",
        "donchian_breakout",
    ]
    assert node.redis_client.publish.await_count == 1


def test_evolution_node_generate_batch(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "mock://localhost:6379/0")
    monkeypatch.setenv("EVOLUTION_CANDIDATE_REGISTRY_PATH", str(tmp_path / "challengers.jsonl"))

    node = EvolutionNode()

    calls = []

    async def fake_cycle(strategy_choices=None, source="service_evolution"):
        calls.append((strategy_choices, source))
        return {"candidate_id": "x", "source": source}

    node.run_evolution_cycle = fake_cycle
    rows = asyncio.run(node.generate_challenger_batch(5, diversify_families=True))

    assert len(rows) == 5
    assert calls == [
        (["ema_cross"], "service_evolution:ema_cross"),
        (["macd"], "service_evolution:macd"),
        (["bollinger_reversion"], "service_evolution:bollinger_reversion"),
        (["vwap_reversion"], "service_evolution:vwap_reversion"),
        (["donchian_breakout"], "service_evolution:donchian_breakout"),
    ]
