import argparse
import json
import pathlib
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.ops_dashboard import build_validation_ops_dashboard, render_ops_dashboard_markdown
except ImportError:
    from execution.ops_dashboard import build_validation_ops_dashboard, render_ops_dashboard_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a shadow rollout ops dashboard.")
    parser.add_argument(
        "--runtime-alert-log-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "shadow_runtime_alerts.jsonl"),
    )
    parser.add_argument(
        "--shadow-ledger-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "shadow_execution_ledger.jsonl"),
    )
    parser.add_argument(
        "--latest-replay-grid-report-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "latest_replay_grid_report.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "backend" / "reports" / "daily"),
    )
    args = parser.parse_args()

    dashboard = build_validation_ops_dashboard(
        runtime_alert_log_path=args.runtime_alert_log_path,
        validation_ledger_path=args.shadow_ledger_path,
        latest_replay_grid_report_path=args.latest_replay_grid_report_path,
    )
    dashboard["view"] = "shadow"
    dashboard["inputs"]["shadow_ledger_path"] = str(pathlib.Path(args.shadow_ledger_path))
    dashboard["inputs"]["runtime_alert_log_path"] = str(pathlib.Path(args.runtime_alert_log_path))

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest_shadow_ops_dashboard.json"
    md_path = out_dir / "latest_shadow_ops_dashboard.md"
    json_path.write_text(json.dumps(dashboard, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_ops_dashboard_markdown(dashboard), encoding="utf-8")
    print(
        json.dumps(
            {
                "shadow_json_path": str(json_path),
                "shadow_md_path": str(md_path),
                "shadow_health": dashboard["health"],
                "baseline_status": dashboard["baseline_status"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
