import json
import subprocess
import sys

try:
    from backend.execution.ops_dashboard import build_ops_dashboard, build_validation_ops_dashboard
except ImportError:
    from execution.ops_dashboard import build_ops_dashboard, build_validation_ops_dashboard


def _write_execution_report(path, *, reprice_events=0, max_reprice_count=0, final_equity=100001.0):
    payload = {
        "report": {
            "summary": {
                "final_equity": final_equity,
                "fill_rate": 0.5,
                "cancel_rate": 0.0,
                "reprice_events": reprice_events,
            },
            "profile_regime_breakdown": {
                "conservative|baseline": {
                    "fill_rate": 0.5,
                    "cancel_rate": 0.0,
                    "reprice_events": reprice_events,
                    "max_reprice_count": max_reprice_count,
                    "final_equity": final_equity,
                }
            },
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_replay_report(path):
    payload = {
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
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_runtime_alerts(path):
    rows = [
        {
            "dt": "2026-03-12T01:00:00+00:00",
            "type": "runtime_baseline_alert",
            "order_id": "paper_1",
            "reason": "timeout_reprice",
        },
        {
            "dt": "2026-03-12T01:01:00+00:00",
            "type": "runtime_baseline_alert",
            "order_id": "paper_2",
            "reason": "timeout_reprice",
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_build_ops_dashboard_marks_degraded_when_baseline_or_alerts_exist(tmp_path):
    execution_path = tmp_path / "latest_execution_report.json"
    replay_path = tmp_path / "latest_replay_grid_report.json"
    runtime_path = tmp_path / "runtime_alerts.jsonl"

    _write_execution_report(execution_path, reprice_events=1, max_reprice_count=1, final_equity=99999.0)
    _write_replay_report(replay_path)
    _write_runtime_alerts(runtime_path)

    dashboard = build_ops_dashboard(
        runtime_alert_log_path=str(runtime_path),
        latest_execution_report_path=str(execution_path),
        latest_replay_grid_report_path=str(replay_path),
    )

    assert dashboard["health"] == "degraded"
    assert dashboard["baseline_status"] == "reprice-active path"
    assert dashboard["runtime_alerts"]["count"] == 2
    assert dashboard["runtime_alerts"]["reasons"]["timeout_reprice"] == 2
    assert dashboard["baseline_recommendation"]["max_reprice_attempts"] == 0


def test_build_ops_dashboard_marks_healthy_without_runtime_alerts(tmp_path):
    execution_path = tmp_path / "latest_execution_report.json"
    replay_path = tmp_path / "latest_replay_grid_report.json"
    runtime_path = tmp_path / "runtime_alerts.jsonl"

    _write_execution_report(execution_path, reprice_events=0, max_reprice_count=0, final_equity=100002.0)
    _write_replay_report(replay_path)
    runtime_path.write_text("", encoding="utf-8")

    dashboard = build_ops_dashboard(
        runtime_alert_log_path=str(runtime_path),
        latest_execution_report_path=str(execution_path),
        latest_replay_grid_report_path=str(replay_path),
    )

    assert dashboard["health"] == "healthy"
    assert dashboard["baseline_status"] == "zero-reprice path"
    assert dashboard["runtime_alerts"]["count"] == 0


def test_ops_dashboard_cli_writes_artifacts(tmp_path):
    execution_path = tmp_path / "latest_execution_report.json"
    replay_path = tmp_path / "latest_replay_grid_report.json"
    runtime_path = tmp_path / "runtime_alerts.jsonl"
    validation_ledger_path = tmp_path / "validation_ledger.jsonl"
    output_dir = tmp_path / "reports"

    _write_execution_report(execution_path, reprice_events=0, max_reprice_count=0, final_equity=100002.0)
    _write_replay_report(replay_path)
    _write_runtime_alerts(runtime_path)
    validation_entry = {
        "timestamp": 1710000000.0,
        "event_type": "fill",
        "order_id": "paper_1",
        "status": "FILLED",
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "position": {"equity": 100010.0, "net_amount": 0.0},
        "payload": {"lifecycle": {"reprice_count": 0}},
    }
    validation_ledger_path.write_text(json.dumps(validation_entry) + "\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "D:\\ydj\\AutoBTCTrading\\backend\\execution\\ops_dashboard.py",
            "--runtime-alert-log-path",
            str(runtime_path),
            "--latest-execution-report-path",
            str(execution_path),
            "--latest-replay-grid-report-path",
            str(replay_path),
            "--validation-ledger-path",
            str(validation_ledger_path),
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads(result.stdout)
    latest_json = json.loads((output_dir / "latest_ops_dashboard.json").read_text(encoding="utf-8"))
    latest_md = (output_dir / "latest_ops_dashboard.md").read_text(encoding="utf-8")

    assert payload["live_health"] in {"healthy", "degraded", "critical"}
    assert payload["validation_health"] in {"healthy", "degraded", "critical"}
    assert latest_json["live"]["runtime_alert_count"] == 2
    assert "# AutoBTCTrading Ops Dashboard Index" in latest_md


def test_build_validation_ops_dashboard_uses_validation_ledger(tmp_path):
    execution_path = tmp_path / "validation_ledger.jsonl"
    replay_path = tmp_path / "latest_replay_grid_report.json"
    runtime_path = tmp_path / "runtime_alerts.jsonl"

    entry = {
        "timestamp": 1710000000.0,
        "event_type": "fill",
        "order_id": "paper_1",
        "status": "FILLED",
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "position": {"equity": 100010.0, "net_amount": 0.0},
        "payload": {"lifecycle": {"reprice_count": 0}},
    }
    execution_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    _write_replay_report(replay_path)
    runtime_path.write_text("", encoding="utf-8")

    dashboard = build_validation_ops_dashboard(
        runtime_alert_log_path=str(runtime_path),
        validation_ledger_path=str(execution_path),
        latest_replay_grid_report_path=str(replay_path),
    )

    assert dashboard["view"] == "validation"
    assert dashboard["baseline_status"] == "zero-reprice path"
