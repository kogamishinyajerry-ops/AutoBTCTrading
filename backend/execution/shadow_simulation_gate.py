import argparse
import json
import pathlib
from datetime import datetime, timezone
from typing import Any


ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "backend" / "reports" / "daily"
REGISTRY_DIR = ROOT_DIR / "backend" / "model_registry"


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _render_markdown(payload: dict[str, Any]) -> str:
    checks = payload["checks"]
    return "\n".join(
        [
            "# Shadow Simulation Gate",
            "",
            f"- generated_at: {payload['generated_at']}",
            f"- candidate_id: {payload['candidate_id']}",
            f"- simulation_ready: {payload['simulation_ready']}",
            "",
            "## Checks",
            *[f"- {key}: {value}" for key, value in checks.items()],
            "",
            "## Snapshot",
            f"- shadow_health: {payload['shadow_health']}",
            f"- shadow_baseline_status: {payload['shadow_baseline_status']}",
            f"- readiness_status: {payload['readiness_status']}",
            f"- accepted_orders: {payload['accepted_orders']}",
            f"- session_duration_sec: {payload['session_duration_sec']}",
        ]
    ) + "\n"


def build_gate_payload(
    *,
    health: dict[str, Any],
    readiness: dict[str, Any],
    ops: dict[str, Any],
    champion: dict[str, Any],
    min_accepted_orders: int,
    min_session_duration_sec: float,
) -> dict[str, Any]:
    started_at = float(health.get("started_at") or 0.0)
    latest_ts = float((health.get("latest_ledger_timestamp") or 0.0))
    session_duration_sec = max(0.0, latest_ts - started_at)
    accepted_orders = int(readiness.get("session_summary", {}).get("accepted_orders", 0) or 0)
    checks = {
        "cluster_healthy": bool(health.get("healthy")),
        "ops_healthy": str(ops.get("health")) == "healthy",
        "baseline_zero_reprice": str(ops.get("baseline_status")) == "zero-reprice path",
        "readiness_ready": str(readiness.get("readiness_status")) == "ready_for_extended_validation",
        "accepted_orders_threshold": accepted_orders >= min_accepted_orders,
        "session_duration_threshold": session_duration_sec >= min_session_duration_sec,
        "shadow_mode_active": str(health.get("observed_mode")) == "shadow",
        "live_trading_disabled": True,
        "champion_stage_ready": str(champion.get("promotion_stage")) == "extended_validation_ready",
        "no_runtime_alerts": int(ops.get("runtime_alerts", {}).get("count", 0) or 0) == 0,
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidate_id": champion.get("candidate_id"),
        "simulation_ready": all(checks.values()),
        "checks": checks,
        "shadow_health": ops.get("health"),
        "shadow_baseline_status": ops.get("baseline_status"),
        "readiness_status": readiness.get("readiness_status"),
        "accepted_orders": accepted_orders,
        "session_duration_sec": session_duration_sec,
        "min_accepted_orders": min_accepted_orders,
        "min_session_duration_sec": min_session_duration_sec,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate whether the current shadow rollout is ready for simulated live operation.")
    parser.add_argument("--health-path", default=str(REPORT_DIR / "latest_shadow_champion_cluster_health.json"))
    parser.add_argument("--readiness-path", default=str(REPORT_DIR / "latest_shadow_champion_readiness_report.json"))
    parser.add_argument("--ops-path", default=str(REPORT_DIR / "latest_shadow_ops_dashboard.json"))
    parser.add_argument("--champion-path", default=str(REGISTRY_DIR / "current_champion_candidate.json"))
    parser.add_argument("--output-json", default=str(REPORT_DIR / "latest_shadow_simulation_gate.json"))
    parser.add_argument("--output-md", default=str(REPORT_DIR / "latest_shadow_simulation_gate.md"))
    parser.add_argument("--min-accepted-orders", type=int, default=50)
    parser.add_argument("--min-session-duration-sec", type=float, default=60.0)
    args = parser.parse_args()

    payload = build_gate_payload(
        health=_read_json(pathlib.Path(args.health_path)),
        readiness=_read_json(pathlib.Path(args.readiness_path)),
        ops=_read_json(pathlib.Path(args.ops_path)),
        champion=_read_json(pathlib.Path(args.champion_path)),
        min_accepted_orders=args.min_accepted_orders,
        min_session_duration_sec=args.min_session_duration_sec,
    )
    output_json = pathlib.Path(args.output_json)
    output_md = pathlib.Path(args.output_md)
    _write_json(output_json, payload)
    output_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
