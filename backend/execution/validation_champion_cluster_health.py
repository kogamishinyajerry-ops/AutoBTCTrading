import argparse
import json
import pathlib
from typing import Any


ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
PID_FILE = BACKEND_DIR / "run" / "validation_champion_cluster_pids.json"
LEDGER_PATH = BACKEND_DIR / "reports" / "daily" / "validation_only_execution_ledger.jsonl"
CHAMPION_PATH = BACKEND_DIR / "model_registry" / "current_champion_candidate.json"


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _tail_jsonl(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    last = ""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last = line
    return json.loads(last) if last else {}


def build_health_snapshot() -> dict[str, Any]:
    pid_payload = _read_json(PID_FILE)
    champion = _read_json(CHAMPION_PATH)
    last_ledger_entry = _tail_jsonl(LEDGER_PATH)
    expected_candidate_id = champion.get("candidate_id")
    observed_candidate_id = last_ledger_entry.get("champion_candidate_id")
    observed_mode = last_ledger_entry.get("champion_candidate_mode")
    observed_regime = last_ledger_entry.get("execution_regime")
    expected_regime = champion.get("validation_snapshot", {}).get("family_summary", {}).get("best_preferred_regime")

    healthy = bool(
        pid_payload
        and expected_candidate_id
        and observed_candidate_id == expected_candidate_id
        and observed_mode == "validation_only"
    )

    return {
        "status": "ok",
        "healthy": healthy,
        "mode": pid_payload.get("mode"),
        "started_at": pid_payload.get("started_at"),
        "service_count": len(pid_payload.get("services", [])),
        "expected_candidate_id": expected_candidate_id,
        "observed_candidate_id": observed_candidate_id,
        "expected_preferred_regime": expected_regime,
        "observed_execution_regime": observed_regime,
        "observed_mode": observed_mode,
        "ledger_path": str(LEDGER_PATH),
        "latest_ledger_event_type": last_ledger_entry.get("event_type"),
        "latest_ledger_timestamp": last_ledger_entry.get("timestamp"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize validation-only champion cluster health.")
    parser.add_argument("--output-path", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    payload = build_health_snapshot()
    if args.output_path:
        output_path = pathlib.Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
