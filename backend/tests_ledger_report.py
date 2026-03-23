import json
import subprocess
import sys

try:
    from backend.execution.ledger_report import (
        build_equity_curve,
        build_hourly_breakdown,
        build_order_durations,
        build_order_timelines,
        build_profile_regime_breakdown,
        render_report,
        render_profile_regime_breakdown,
        render_summary,
        summarize_ledger,
    )
except ImportError:
    from execution.ledger_report import (
        build_equity_curve,
        build_hourly_breakdown,
        build_order_durations,
        build_order_timelines,
        build_profile_regime_breakdown,
        render_report,
        render_profile_regime_breakdown,
        render_summary,
        summarize_ledger,
    )


def _sample_entries():
    return [
        {
            "timestamp": 1704067201.0,
            "event_type": "accepted",
            "order_id": "paper_1",
            "status": "OPEN",
            "deployment_profile": "conservative",
            "execution_regime": "baseline",
            "position": {"equity": 100000.0, "net_amount": 0.0},
            "payload": {"lifecycle": {"reprice_count": 0, "timeout_deadline": 10.0}},
        },
        {
            "timestamp": 1704067500.0,
            "event_type": "canceled",
            "order_id": "paper_1",
            "status": "CANCELED",
            "reason": "timeout_reprice",
            "deployment_profile": "conservative",
            "execution_regime": "baseline",
            "position": {"equity": 99999.9, "net_amount": 0.0},
            "payload": {"lifecycle": {"reprice_count": 0, "timeout_deadline": 10.0}},
        },
        {
            "timestamp": 1704071100.0,
            "event_type": "accepted",
            "order_id": "paper_2",
            "status": "OPEN",
            "deployment_profile": "aggressive",
            "execution_regime": "trending_breakout",
            "position": {"equity": 99999.9, "net_amount": 0.0},
            "payload": {"lifecycle": {"reprice_count": 1, "timeout_deadline": 20.0}},
        },
        {
            "timestamp": 1704071400.0,
            "event_type": "fill",
            "order_id": "paper_2",
            "status": "FILLED",
            "fee": 0.12,
            "deployment_profile": "aggressive",
            "execution_regime": "trending_breakout",
            "position": {"equity": 100010.0, "net_amount": 0.01},
            "payload": {"lifecycle": {"reprice_count": 1, "timeout_deadline": 20.0}},
        },
    ]


def test_summarize_ledger_extracts_operational_metrics():
    summary = summarize_ledger(_sample_entries())

    assert summary["events"] == 4
    assert summary["orders_seen"] == 2
    assert summary["accepted_orders"] == 2
    assert summary["filled_orders"] == 1
    assert summary["canceled_orders"] == 1
    assert summary["reprice_events"] == 1
    assert summary["fill_rate"] == 0.5
    assert summary["final_equity"] == 100010.0
    assert summary["max_reprice_count"] == 1


def test_render_summary_contains_key_lines():
    output = render_summary(summarize_ledger(_sample_entries()))
    assert "fill_rate: 0.5000" in output
    assert "final_equity: 100010.00000000" in output


def test_build_hourly_breakdown_groups_by_hour():
    breakdown = build_hourly_breakdown(_sample_entries())
    assert "2024-01-01 00:00 UTC" in breakdown
    assert "2024-01-01 01:00 UTC" in breakdown
    assert breakdown["2024-01-01 00:00 UTC"]["events"] == 2
    assert breakdown["2024-01-01 01:00 UTC"]["fill_events"] == 1


def test_build_profile_regime_breakdown_groups_by_execution_context():
    breakdown = build_profile_regime_breakdown(_sample_entries())
    assert "conservative|baseline" in breakdown
    assert "aggressive|trending_breakout" in breakdown
    assert breakdown["conservative|baseline"]["canceled_orders"] == 1
    assert breakdown["aggressive|trending_breakout"]["filled_orders"] == 1


def test_build_order_timelines_groups_events_per_order():
    timelines = build_order_timelines(_sample_entries())
    assert len(timelines["paper_1"]) == 2
    assert timelines["paper_2"][-1]["event_type"] == "fill"
    assert timelines["paper_2"][-1]["reprice_count"] == 1


def test_build_equity_curve_extracts_time_series():
    curve = build_equity_curve(_sample_entries())
    assert len(curve) == 4
    assert curve[0]["equity"] == 100000.0
    assert curve[-1]["net_amount"] == 0.01


def test_build_order_durations_computes_terminal_and_fill_times():
    timelines = build_order_timelines(_sample_entries())
    durations = build_order_durations(timelines)
    assert durations["paper_1"]["terminal_status"] == "CANCELED"
    assert durations["paper_1"]["time_to_terminal_sec"] == 299.0
    assert durations["paper_2"]["time_to_first_fill_sec"] == 300.0


def test_render_report_contains_hourly_and_timeline_sections():
    summary = summarize_ledger(_sample_entries())
    report_text = render_report(
        {
            "summary": summary,
            "profile_regime_breakdown": build_profile_regime_breakdown(_sample_entries()),
            "hourly_breakdown": build_hourly_breakdown(_sample_entries()),
            "equity_curve": build_equity_curve(_sample_entries()),
            "order_durations": build_order_durations(build_order_timelines(_sample_entries())),
            "order_timelines": build_order_timelines(_sample_entries()),
        }
    )
    assert "profile_regime_breakdown:" in report_text
    assert "hourly_breakdown:" in report_text
    assert "equity_curve:" in report_text
    assert "order_durations:" in report_text
    assert "order_timelines:" in report_text
    assert "paper_1:" in report_text


def test_ledger_report_cli_json_output(tmp_path):
    ledger_path = tmp_path / "execution_ledger.jsonl"
    ledger_path.write_text("".join(json.dumps(entry) + "\n" for entry in _sample_entries()), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "D:\\ydj\\AutoBTCTrading\\backend\\execution\\ledger_report.py", str(ledger_path), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout)
    assert payload["summary"]["orders_seen"] == 2
    assert payload["profile_regime_breakdown"]["aggressive|trending_breakout"]["filled_orders"] == 1
    assert payload["summary"]["reprice_events"] == 1
    assert payload["hourly_breakdown"]["2024-01-01 00:00 UTC"]["events"] == 2
    assert payload["equity_curve"][-1]["equity"] == 100010.0
    assert payload["order_durations"]["paper_2"]["time_to_terminal_sec"] == 300.0
    assert payload["order_timelines"]["paper_2"][-1]["event_type"] == "fill"
