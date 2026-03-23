import argparse
import json
import pathlib
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, List

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.ledger_replay import load_ledger_entries
    from backend.execution.ledger_report import build_report
except ImportError:
    from execution.ledger_replay import load_ledger_entries
    from execution.ledger_report import build_report


def _load_json(path: pathlib.Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: pathlib.Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    rows: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _build_ops_dashboard_from_report(
    *,
    runtime_alert_log_path: str,
    latest_replay_grid_report_path: str,
    report: Dict[str, object],
    execution_report_path: str,
    view_name: str,
) -> Dict[str, object]:
    runtime_path = pathlib.Path(runtime_alert_log_path)
    replay_path = pathlib.Path(latest_replay_grid_report_path)

    replay_payload = _load_json(replay_path)
    runtime_alerts = _load_jsonl(runtime_path)

    summary = report.get("summary") or {}
    breakdown = report.get("profile_regime_breakdown") or {}
    baseline = breakdown.get("conservative|baseline") or {}
    conservative_recommendations = {
        item.get("regime"): item
        for item in (replay_payload.get("recommendations") or {}).get("conservative", [])
    }
    baseline_recommendation = conservative_recommendations.get("baseline") or {}

    alert_reasons = Counter((row.get("reason") or "n/a") for row in runtime_alerts)
    latest_alert = runtime_alerts[-1] if runtime_alerts else None

    baseline_status = "unknown"
    degraded = False
    if baseline:
        degraded = bool(baseline.get("reprice_events", 0) > 0 or baseline.get("max_reprice_count", 0) > 0)
        baseline_status = "reprice-active path" if degraded else "zero-reprice path"

    health = "healthy"
    if degraded or runtime_alerts:
        health = "degraded"
    if summary and float(summary.get("final_equity", 0.0)) < 99000:
        health = "critical"

    action_items: List[str] = []
    if degraded:
        action_items.append("Investigate why conservative baseline is no longer on zero-reprice path.")
    if runtime_alerts:
        action_items.append("Review runtime_alerts.jsonl for the latest degradation sequence and affected order ids.")
    if baseline_recommendation:
        params = baseline_recommendation.get("recommended_parameters") or {}
        action_items.append(
            "Verify executor still matches conservative baseline recommendation "
            f"fill_ratio={params.get('fill_ratio_per_tick')} timeout={params.get('order_timeout_sec')} "
            f"reprices={params.get('max_reprice_attempts')}."
        )
    if not action_items:
        action_items.append("No immediate degradation signals detected.")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "view": view_name,
        "inputs": {
            "runtime_alert_log_path": str(runtime_path),
            "latest_execution_report_path": execution_report_path,
            "latest_replay_grid_report_path": str(replay_path),
        },
        "health": health,
        "baseline_status": baseline_status,
        "daily_execution": {
            "final_equity": summary.get("final_equity"),
            "fill_rate": summary.get("fill_rate"),
            "cancel_rate": summary.get("cancel_rate"),
            "reprice_events": summary.get("reprice_events"),
        },
        "baseline_execution": {
            "fill_rate": baseline.get("fill_rate"),
            "cancel_rate": baseline.get("cancel_rate"),
            "reprice_events": baseline.get("reprice_events"),
            "max_reprice_count": baseline.get("max_reprice_count"),
            "final_equity": baseline.get("final_equity"),
        },
        "baseline_recommendation": baseline_recommendation.get("recommended_parameters") or {},
        "runtime_alerts": {
            "count": len(runtime_alerts),
            "reasons": dict(alert_reasons),
            "latest": latest_alert,
        },
        "action_items": action_items,
    }


def build_ops_dashboard(
    *,
    runtime_alert_log_path: str,
    latest_execution_report_path: str,
    latest_replay_grid_report_path: str,
) -> Dict[str, object]:
    execution_path = pathlib.Path(latest_execution_report_path)
    execution_payload = _load_json(execution_path)
    report = execution_payload.get("report") or {}
    return _build_ops_dashboard_from_report(
        runtime_alert_log_path=runtime_alert_log_path,
        latest_replay_grid_report_path=latest_replay_grid_report_path,
        report=report,
        execution_report_path=str(execution_path),
        view_name="live",
    )


def build_validation_ops_dashboard(
    *,
    runtime_alert_log_path: str,
    validation_ledger_path: str,
    latest_replay_grid_report_path: str,
) -> Dict[str, object]:
    ledger_path = pathlib.Path(validation_ledger_path)
    report = build_report(load_ledger_entries(str(ledger_path)))
    dashboard = _build_ops_dashboard_from_report(
        runtime_alert_log_path=runtime_alert_log_path,
        latest_replay_grid_report_path=latest_replay_grid_report_path,
        report=report,
        execution_report_path=str(ledger_path),
        view_name="validation",
    )
    dashboard["inputs"]["validation_ledger_path"] = str(ledger_path)
    return dashboard


def render_ops_dashboard_markdown(dashboard: Dict[str, object]) -> str:
    latest_alert = dashboard["runtime_alerts"]["latest"]
    lines = [
        "# AutoBTCTrading Ops Dashboard",
        "",
        f"- Generated At: {dashboard['generated_at']}",
        f"- View: {dashboard.get('view', 'unknown')}",
        f"- Health: {dashboard['health']}",
        f"- Conservative Baseline: {dashboard['baseline_status']}",
        "",
        "## Execution Snapshot",
        "",
        f"- Final Equity: {dashboard['daily_execution']['final_equity']}",
        f"- Fill Rate: {dashboard['daily_execution']['fill_rate']}",
        f"- Cancel Rate: {dashboard['daily_execution']['cancel_rate']}",
        f"- Reprice Events: {dashboard['daily_execution']['reprice_events']}",
        "",
        "## Baseline Snapshot",
        "",
        f"- Fill Rate: {dashboard['baseline_execution']['fill_rate']}",
        f"- Cancel Rate: {dashboard['baseline_execution']['cancel_rate']}",
        f"- Reprice Events: {dashboard['baseline_execution']['reprice_events']}",
        f"- Max Reprice Count: {dashboard['baseline_execution']['max_reprice_count']}",
        f"- Final Equity: {dashboard['baseline_execution']['final_equity']}",
        "",
        "## Runtime Alerts",
        "",
        f"- Count: {dashboard['runtime_alerts']['count']}",
        f"- Reasons: {dashboard['runtime_alerts']['reasons']}",
    ]
    if latest_alert:
        lines.extend(
            [
                f"- Latest Alert Time: {latest_alert.get('dt')}",
                f"- Latest Alert Order: {latest_alert.get('order_id')}",
                f"- Latest Alert Reason: {latest_alert.get('reason')}",
            ]
        )
    else:
        lines.append("- Latest Alert: none")

    lines.extend(
        [
            "",
            "## Recommended Baseline",
            "",
            f"- {dashboard['baseline_recommendation']}",
            "",
            "## Action Items",
            "",
        ]
    )
    for item in dashboard["action_items"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build an AutoBTCTrading ops dashboard from latest execution and runtime alert artifacts.")
    parser.add_argument(
        "--runtime-alert-log-path",
        default=str(ROOT_DIR / "backend" / "logs" / "runtime_alerts.jsonl"),
        help="Path to runtime alert JSONL log",
    )
    parser.add_argument(
        "--latest-execution-report-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "latest_execution_report.json"),
        help="Path to latest execution report JSON",
    )
    parser.add_argument(
        "--latest-replay-grid-report-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "latest_replay_grid_report.json"),
        help="Path to latest replay grid report JSON",
    )
    parser.add_argument(
        "--validation-ledger-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "phase14_long_validation_tight_baseline_20260311.jsonl"),
        help="Path to validation ledger JSONL used for the validation ops dashboard view",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "backend" / "reports" / "daily"),
        help="Directory to write ops dashboard artifacts into",
    )
    args = parser.parse_args()

    live_dashboard = build_ops_dashboard(
        runtime_alert_log_path=args.runtime_alert_log_path,
        latest_execution_report_path=args.latest_execution_report_path,
        latest_replay_grid_report_path=args.latest_replay_grid_report_path,
    )
    validation_dashboard = build_validation_ops_dashboard(
        runtime_alert_log_path=args.runtime_alert_log_path,
        validation_ledger_path=args.validation_ledger_path,
        latest_replay_grid_report_path=args.latest_replay_grid_report_path,
    )
    combined = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "live": {
            "health": live_dashboard["health"],
            "baseline_status": live_dashboard["baseline_status"],
            "runtime_alert_count": live_dashboard["runtime_alerts"]["count"],
        },
        "validation": {
            "health": validation_dashboard["health"],
            "baseline_status": validation_dashboard["baseline_status"],
            "runtime_alert_count": validation_dashboard["runtime_alerts"]["count"],
        },
        "action_items": [
            "Use live_ops_dashboard to judge current production-like health.",
            "Use validation_ops_dashboard to judge whether the latest controlled replay baseline is still clean.",
        ],
    }

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    live_json_path = out_dir / "latest_live_ops_dashboard.json"
    live_md_path = out_dir / "latest_live_ops_dashboard.md"
    validation_json_path = out_dir / "latest_validation_ops_dashboard.json"
    validation_md_path = out_dir / "latest_validation_ops_dashboard.md"
    combined_json_path = out_dir / "latest_ops_dashboard.json"
    combined_md_path = out_dir / "latest_ops_dashboard.md"
    live_json_path.write_text(json.dumps(live_dashboard, indent=2, sort_keys=True), encoding="utf-8")
    live_md_path.write_text(render_ops_dashboard_markdown(live_dashboard), encoding="utf-8")
    validation_json_path.write_text(json.dumps(validation_dashboard, indent=2, sort_keys=True), encoding="utf-8")
    validation_md_path.write_text(render_ops_dashboard_markdown(validation_dashboard), encoding="utf-8")
    combined_json_path.write_text(json.dumps(combined, indent=2, sort_keys=True), encoding="utf-8")
    combined_md_path.write_text(
        "\n".join(
            [
                "# AutoBTCTrading Ops Dashboard Index",
                "",
                f"- Generated At: {combined['generated_at']}",
                f"- Live Health: {combined['live']['health']}",
                f"- Live Baseline: {combined['live']['baseline_status']}",
                f"- Validation Health: {combined['validation']['health']}",
                f"- Validation Baseline: {combined['validation']['baseline_status']}",
                "",
                "## Action Items",
                "",
                *[f"- {item}" for item in combined["action_items"]],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "live_json_path": str(live_json_path),
                "live_md_path": str(live_md_path),
                "validation_json_path": str(validation_json_path),
                "validation_md_path": str(validation_md_path),
                "index_json_path": str(combined_json_path),
                "index_md_path": str(combined_md_path),
                "live_health": live_dashboard["health"],
                "validation_health": validation_dashboard["health"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
