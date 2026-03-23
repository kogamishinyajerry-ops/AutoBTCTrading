import json

try:
    from backend.execution.daily_report_job import _notification_text, generate_daily_report
except ImportError:
    from execution.daily_report_job import _notification_text, generate_daily_report


def _sample_ledger_entry():
    return {
        "timestamp": 1704067201.0,
        "event_type": "fill",
        "order_id": "paper_1",
        "status": "FILLED",
        "fee": 0.12,
        "deployment_profile": "conservative",
        "execution_regime": "baseline",
        "position": {"equity": 100010.0, "net_amount": 0.01},
        "payload": {
            "lifecycle": {"reprice_count": 1, "timeout_deadline": 20.0},
            "order": {
                "order_id": "paper_1",
                "client_order_id": "cid_1",
                "status": "FILLED",
            },
        },
    }


def test_generate_daily_report_writes_json_and_markdown(tmp_path):
    ledger_path = tmp_path / "execution_ledger.jsonl"
    output_dir = tmp_path / "reports"
    ledger_path.write_text(json.dumps(_sample_ledger_entry()) + "\n", encoding="utf-8")

    result = generate_daily_report(str(ledger_path), str(output_dir))

    json_payload = json.loads((output_dir / "latest_execution_report.json").read_text(encoding="utf-8"))
    markdown_payload = (output_dir / "latest_execution_report.md").read_text(encoding="utf-8")

    assert "json_path" in result
    assert "md_path" in result
    assert json_payload["report"]["summary"]["filled_orders"] == 1
    assert json_payload["report"]["profile_regime_breakdown"]["conservative|baseline"]["filled_orders"] == 1
    assert "## Summary" in markdown_payload
    assert "## Baseline Policy Status" in markdown_payload
    assert "Conservative Baseline Status: reprice-active path" in markdown_payload
    assert "## Profile And Regime Breakdown" in markdown_payload
    assert "## Order Durations" in markdown_payload
    assert result["notifications_sent"] == []


def test_notification_text_contains_operational_summary(tmp_path):
    result_paths = {
        "latest_json_path": str(tmp_path / "latest_execution_report.json"),
        "latest_md_path": str(tmp_path / "latest_execution_report.md"),
    }
    report = {
        "profile_regime_breakdown": {
            "conservative|baseline": {
                "fill_rate": 0.5,
                "cancel_rate": 0.0,
                "reprice_events": 0,
                "max_reprice_count": 0,
                "final_equity": 100123.45,
            }
        },
        "summary": {
            "events": 5,
            "accepted_orders": 2,
            "filled_orders": 1,
            "canceled_orders": 1,
            "fill_rate": 0.5,
            "cancel_rate": 0.5,
            "final_equity": 100123.45,
            "final_net_amount": 0.01,
        }
    }
    text = _notification_text(report, __import__("datetime").datetime(2026, 3, 10), "ledger.jsonl", result_paths)
    assert "AutoBTCTrading Daily Execution Report" in text
    assert "Fill Rate: 0.5000" in text
    assert "Conservative Baseline Status: zero-reprice path" in text
    assert "Action Required: none" in text
    assert "Markdown Report:" in text


def test_notification_text_escalates_when_baseline_degrades(tmp_path):
    result_paths = {
        "latest_json_path": str(tmp_path / "latest_execution_report.json"),
        "latest_md_path": str(tmp_path / "latest_execution_report.md"),
    }
    report = {
        "profile_regime_breakdown": {
            "conservative|baseline": {
                "fill_rate": 0.33,
                "cancel_rate": 0.4,
                "reprice_events": 2,
                "max_reprice_count": 1,
                "final_equity": 99995.12,
            }
        },
        "summary": {
            "events": 9,
            "accepted_orders": 4,
            "filled_orders": 1,
            "canceled_orders": 2,
            "fill_rate": 0.25,
            "cancel_rate": 0.5,
            "final_equity": 99995.12,
            "final_net_amount": 0.0,
        },
    }

    text = _notification_text(report, __import__("datetime").datetime(2026, 3, 12), "ledger.jsonl", result_paths)

    assert text.startswith("ALERT: AutoBTCTrading Daily Execution Report")
    assert "Action Required: Conservative baseline degraded to reprice-active path." in text
    assert "Conservative Baseline Status: reprice-active path" in text


def test_notification_text_includes_baseline_diff_when_degraded(tmp_path):
    result_paths = {
        "latest_json_path": str(tmp_path / "latest_execution_report.json"),
        "latest_md_path": str(tmp_path / "latest_execution_report.md"),
    }
    previous_report = {
        "profile_regime_breakdown": {
            "conservative|baseline": {
                "fill_rate": 0.5,
                "cancel_rate": 0.0,
                "reprice_events": 0,
                "max_reprice_count": 0,
                "final_equity": 100123.45,
            }
        },
        "summary": {
            "events": 5,
            "accepted_orders": 2,
            "filled_orders": 1,
            "canceled_orders": 0,
            "fill_rate": 0.5,
            "cancel_rate": 0.0,
            "final_equity": 100123.45,
            "final_net_amount": 0.0,
        },
    }
    current_report = {
        "profile_regime_breakdown": {
            "conservative|baseline": {
                "fill_rate": 0.33,
                "cancel_rate": 0.4,
                "reprice_events": 2,
                "max_reprice_count": 1,
                "final_equity": 99995.12,
            }
        },
        "summary": {
            "events": 9,
            "accepted_orders": 4,
            "filled_orders": 1,
            "canceled_orders": 2,
            "fill_rate": 0.25,
            "cancel_rate": 0.5,
            "final_equity": 99995.12,
            "final_net_amount": 0.0,
        },
    }

    text = _notification_text(
        current_report,
        __import__("datetime").datetime(2026, 3, 12),
        "ledger.jsonl",
        result_paths,
        previous_report=previous_report,
    )

    assert "Baseline Change vs Previous Report:" in text
    assert "Status: zero-reprice path -> reprice-active path" in text
    assert "Reprice Events: 0 -> 2" in text
    assert "Cancel Rate: 0.0000 -> 0.4000" in text
