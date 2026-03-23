import argparse
import json
import pathlib
import sys
from datetime import datetime, timezone
from typing import Any

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.ledger_replay import load_ledger_entries
    from backend.execution.ledger_report import summarize_ledger, build_profile_regime_breakdown
except ImportError:
    from execution.ledger_replay import load_ledger_entries
    from execution.ledger_report import summarize_ledger, build_profile_regime_breakdown


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _append_jsonl(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def _render_markdown(payload: dict[str, Any]) -> str:
    checks = payload["checks"]
    session = payload["session_summary"]
    preferred = payload["preferred_regime_summary"]
    baseline = payload["baseline_summary"]
    return "\n".join(
        [
            "# Champion Readiness Report",
            "",
            f"- generated_at: {payload['generated_at']}",
            f"- candidate_id: {payload['candidate_id']}",
            f"- strategy_type: {payload['strategy_type']}",
            f"- readiness_status: {payload['readiness_status']}",
            f"- deployment_profile: {payload['deployment_profile']}",
            f"- preferred_regime: {payload['preferred_regime']}",
            "",
            "## Checks",
            f"- cluster_healthy: {checks['cluster_healthy']}",
            f"- candidate_match: {checks['candidate_match']}",
            f"- baseline_zero_reprice: {checks['baseline_zero_reprice']}",
            f"- baseline_runtime_seen: {checks['baseline_runtime_seen']}",
            f"- non_negative_session_pnl: {checks['non_negative_session_pnl']}",
            f"- preferred_regime_seen: {checks['preferred_regime_seen']}",
            f"- no_rejections: {checks['no_rejections']}",
            "",
            "## Session Summary",
            f"- events: {session['events']}",
            f"- accepted_orders: {session['accepted_orders']}",
            f"- fill_rate: {session['fill_rate']:.4f}",
            f"- cancel_rate: {session['cancel_rate']:.4f}",
            f"- reprice_events: {session['reprice_events']}",
            f"- session_equity_delta: {payload['session_equity_delta']:.8f}",
            "",
            "## Preferred Regime Summary",
            f"- final_equity: {preferred.get('final_equity', 0.0):.8f}",
            f"- fill_rate: {preferred.get('fill_rate', 0.0):.4f}",
            f"- cancel_rate: {preferred.get('cancel_rate', 0.0):.4f}",
            f"- reprice_events: {preferred.get('reprice_events', 0)}",
            "",
            "## Conservative Baseline Summary",
            f"- fill_rate: {baseline.get('fill_rate', 0.0):.4f}",
            f"- cancel_rate: {baseline.get('cancel_rate', 0.0):.4f}",
            f"- reprice_events: {baseline.get('reprice_events', 0)}",
        ]
    )


def build_readiness_payload(
    *,
    champion_path: pathlib.Path,
    health_path: pathlib.Path,
    ledger_path: pathlib.Path,
) -> dict[str, Any]:
    champion = _read_json(champion_path)
    health = _read_json(health_path)
    ledger_entries = load_ledger_entries(str(ledger_path))
    start_ts = float(health.get("started_at") or 0.0)
    raw_session_entries = [entry for entry in ledger_entries if float(entry.get("timestamp") or 0.0) >= start_ts]
    accepted_order_ids = {
        entry.get("order_id")
        for entry in raw_session_entries
        if entry.get("event_type") == "accepted" and entry.get("order_id")
    }
    session_entries = [
        entry for entry in raw_session_entries if not entry.get("order_id") or entry.get("order_id") in accepted_order_ids
    ]

    session_summary = summarize_ledger(session_entries)
    regime_breakdown = build_profile_regime_breakdown(session_entries)
    deployment_profile = champion.get("deployment_profile", "conservative")
    preferred_regime = champion.get("validation_snapshot", {}).get("family_summary", {}).get("best_preferred_regime")
    preferred_key = f"{deployment_profile}|{preferred_regime}" if preferred_regime else ""
    baseline_key = f"{deployment_profile}|baseline"
    preferred_summary = regime_breakdown.get(preferred_key, {})
    baseline_summary = regime_breakdown.get(baseline_key, {})
    baseline_runtime_seen = bool(baseline_summary)
    validation_summary = champion.get("validation_snapshot", {}).get("summary", {})
    baseline_zero_reprice = (
        int(baseline_summary.get("reprice_events", 0) or 0) == 0
        if baseline_runtime_seen
        else int(validation_summary.get("reprice_events", 0) or 0) == 0
    )
    first_equity = 0.0
    last_equity = 0.0
    for entry in session_entries:
        position = entry.get("position") or entry.get("payload", {}).get("position") or {}
        if "equity" in position:
            first_equity = float(position["equity"])
            break
    for entry in reversed(session_entries):
        position = entry.get("position") or entry.get("payload", {}).get("position") or {}
        if "equity" in position:
            last_equity = float(position["equity"])
            break
    session_equity_delta = last_equity - first_equity

    checks = {
        "cluster_healthy": bool(health.get("healthy")),
        "candidate_match": health.get("observed_candidate_id") == champion.get("candidate_id"),
        "baseline_zero_reprice": baseline_zero_reprice,
        "baseline_runtime_seen": baseline_runtime_seen,
        "non_negative_session_pnl": session_equity_delta >= 0.0,
        "preferred_regime_seen": bool(preferred_summary),
        "no_rejections": int(session_summary.get("rejected_orders", 0) or 0) == 0,
    }
    readiness_status = "ready_for_extended_validation" if all(checks.values()) else "observe"

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidate_id": champion.get("candidate_id"),
        "strategy_type": champion.get("candidate_context", {}).get("best_strategy"),
        "deployment_profile": deployment_profile,
        "preferred_regime": preferred_regime,
        "readiness_status": readiness_status,
        "checks": checks,
        "session_equity_delta": session_equity_delta,
        "session_summary": session_summary,
        "preferred_regime_summary": preferred_summary,
        "baseline_summary": baseline_summary,
        "health_snapshot": health,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a readiness report for the active champion candidate.")
    parser.add_argument(
        "--champion-path",
        default=str(ROOT_DIR / "backend" / "model_registry" / "current_champion_candidate.json"),
    )
    parser.add_argument(
        "--health-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "latest_validation_champion_cluster_health.json"),
    )
    parser.add_argument(
        "--ledger-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "validation_only_execution_ledger.jsonl"),
    )
    parser.add_argument(
        "--output-json",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "latest_champion_readiness_report.json"),
    )
    parser.add_argument(
        "--output-md",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "latest_champion_readiness_report.md"),
    )
    parser.add_argument(
        "--registry-path",
        default=str(ROOT_DIR / "backend" / "model_registry" / "champion_readiness_registry.jsonl"),
    )
    args = parser.parse_args()

    payload = build_readiness_payload(
        champion_path=pathlib.Path(args.champion_path),
        health_path=pathlib.Path(args.health_path),
        ledger_path=pathlib.Path(args.ledger_path),
    )
    output_json = pathlib.Path(args.output_json)
    output_md = pathlib.Path(args.output_md)
    registry_path = pathlib.Path(args.registry_path)
    _write_json(output_json, payload)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(_render_markdown(payload), encoding="utf-8")
    _append_jsonl(registry_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
