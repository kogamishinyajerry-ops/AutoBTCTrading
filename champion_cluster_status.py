import json
import pathlib
from typing import Any


ROOT_DIR = pathlib.Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
REPORT_DIR = BACKEND_DIR / "reports" / "daily"
RUN_DIR = BACKEND_DIR / "run"


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _build_cluster_snapshot(name: str, pid_file: pathlib.Path, health_file: pathlib.Path) -> dict[str, Any]:
    pid_payload = _read_json(pid_file)
    health_payload = _read_json(health_file)
    return {
        "name": name,
        "mode": pid_payload.get("mode"),
        "started_at": pid_payload.get("started_at"),
        "service_count": len(pid_payload.get("services", [])),
        "healthy": health_payload.get("healthy"),
        "observed_mode": health_payload.get("observed_mode"),
        "observed_execution_regime": health_payload.get("observed_execution_regime"),
        "candidate_id": health_payload.get("observed_candidate_id") or health_payload.get("expected_candidate_id"),
        "ledger_path": health_payload.get("ledger_path"),
    }


def main() -> int:
    payload = {
        "validation": _build_cluster_snapshot(
            "validation",
            RUN_DIR / "validation_champion_cluster_pids.json",
            REPORT_DIR / "latest_validation_champion_cluster_health.json",
        ),
        "shadow": _build_cluster_snapshot(
            "shadow",
            RUN_DIR / "shadow_champion_cluster_pids.json",
            REPORT_DIR / "latest_shadow_champion_cluster_health.json",
        ),
        "current_champion": _read_json(BACKEND_DIR / "model_registry" / "current_champion_candidate.json"),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
