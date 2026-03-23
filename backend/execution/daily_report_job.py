import argparse
import json
import os
import pathlib
import sys
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.ledger_replay import load_ledger_entries
    from backend.execution.ledger_report import build_report, render_report
except ImportError:
    from execution.ledger_replay import load_ledger_entries
    from execution.ledger_report import build_report, render_report


def _timestamp_label(now: datetime) -> str:
    return now.strftime("%Y%m%d_%H%M%S")


def _baseline_policy_details(report: Dict[str, object]) -> Dict[str, object]:
    breakdown = report.get("profile_regime_breakdown") or {}
    baseline = breakdown.get("conservative|baseline")
    if not baseline:
        return {
            "status": "unavailable",
            "degraded": False,
            "lines": ["- Conservative Baseline Status: unavailable"],
        }

    zero_reprice = baseline.get("reprice_events", 0) == 0 and baseline.get("max_reprice_count", 0) == 0
    status = "zero-reprice path" if zero_reprice else "reprice-active path"
    return {
        "status": status,
        "degraded": not zero_reprice,
        "lines": [
            f"- Conservative Baseline Status: {status}",
            f"- Conservative Baseline Fill Rate: {baseline['fill_rate']:.4f}",
            f"- Conservative Baseline Cancel Rate: {baseline['cancel_rate']:.4f}",
            f"- Conservative Baseline Reprice Events: {baseline['reprice_events']}",
            f"- Conservative Baseline Max Reprice Count: {baseline['max_reprice_count']}",
            f"- Conservative Baseline Final Equity: {baseline['final_equity']:.8f}",
        ],
    }


def _baseline_policy_summary(report: Dict[str, object]) -> List[str]:
    return list(_baseline_policy_details(report)["lines"])


def _load_previous_report(latest_json_path: pathlib.Path) -> Dict[str, object] | None:
    if not latest_json_path.exists():
        return None
    try:
        payload = json.loads(latest_json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    report = payload.get("report")
    return report if isinstance(report, dict) else None


def _baseline_policy_diff(current_report: Dict[str, object], previous_report: Dict[str, object] | None) -> List[str]:
    if not previous_report:
        return []

    current = _baseline_policy_details(current_report)
    previous = _baseline_policy_details(previous_report)
    current_breakdown = (current_report.get("profile_regime_breakdown") or {}).get("conservative|baseline") or {}
    previous_breakdown = (previous_report.get("profile_regime_breakdown") or {}).get("conservative|baseline") or {}
    if not current_breakdown or not previous_breakdown:
        return []

    return [
        "Baseline Change vs Previous Report:",
        f"- Status: {previous['status']} -> {current['status']}",
        f"- Reprice Events: {previous_breakdown.get('reprice_events', 0)} -> {current_breakdown.get('reprice_events', 0)}",
        f"- Cancel Rate: {float(previous_breakdown.get('cancel_rate', 0.0)):.4f} -> {float(current_breakdown.get('cancel_rate', 0.0)):.4f}",
        f"- Final Equity: {float(previous_breakdown.get('final_equity', 0.0)):.8f} -> {float(current_breakdown.get('final_equity', 0.0)):.8f}",
    ]


def _markdown_report(report: Dict[str, object], generated_at: datetime, ledger_path: str) -> str:
    summary = report["summary"]
    profile_regime = report["profile_regime_breakdown"]
    hourly = report["hourly_breakdown"]
    durations = report["order_durations"]

    lines = [
        "# AutoBTCTrading Daily Execution Report",
        "",
        f"- Generated At: {generated_at.isoformat()}",
        f"- Ledger Path: `{ledger_path}`",
        "",
        "## Summary",
        "",
        f"- Events: {summary['events']}",
        f"- Orders Seen: {summary['orders_seen']}",
        f"- Accepted Orders: {summary['accepted_orders']}",
        f"- Filled Orders: {summary['filled_orders']}",
        f"- Fill Events: {summary['fill_events']}",
        f"- Canceled Orders: {summary['canceled_orders']}",
        f"- Rejected Orders: {summary['rejected_orders']}",
        f"- Reprice Events: {summary['reprice_events']}",
        f"- Fill Rate: {summary['fill_rate']:.4f}",
        f"- Cancel Rate: {summary['cancel_rate']:.4f}",
        f"- Total Fees: {summary['total_fees']:.8f}",
        f"- Final Equity: {summary['final_equity']:.8f}",
        f"- Final Net Amount: {summary['final_net_amount']:.8f}",
        "",
        "## Baseline Policy Status",
        "",
    ]

    lines.extend(_baseline_policy_summary(report))

    lines.extend(
        [
        "",
        "## Profile And Regime Breakdown",
        "",
        ]
    )

    if profile_regime:
        for bucket, row in profile_regime.items():
            lines.append(
                f"- {bucket}: events={row['events']} accepted={row['accepted_orders']} fills={row['fill_events']} "
                f"cancels={row['canceled_orders']} reprices={row['reprice_events']} "
                f"fill_rate={row['fill_rate']:.4f} cancel_rate={row['cancel_rate']:.4f} "
                f"equity={row['final_equity']:.8f}"
            )
    else:
        lines.append("- <empty>")

    lines.extend(
        [
            "",
        "## Hourly Breakdown",
        "",
        ]
    )

    if hourly:
        for bucket, row in hourly.items():
            lines.append(
                f"- {bucket}: events={row['events']} accepted={row['accepted_orders']} fills={row['fill_events']} "
                f"cancels={row['canceled_orders']} reprices={row['reprice_events']} "
                f"fees={row['total_fees']:.8f} equity={row['last_equity']:.8f}"
            )
    else:
        lines.append("- <empty>")

    lines.extend(
        [
            "",
            "## Order Durations",
            "",
        ]
    )
    if durations:
        for order_id, row in durations.items():
            lines.append(
                f"- {order_id}: status={row['terminal_status']} first_fill={row['time_to_first_fill_sec']}s "
                f"terminal={row['time_to_terminal_sec']}s"
            )
    else:
        lines.append("- <empty>")

    lines.extend(
        [
            "",
            "## Raw Text Summary",
            "",
            "```text",
            render_report(report),
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def _notification_text(
    report: Dict[str, object],
    generated_at: datetime,
    ledger_path: str,
    output_paths: Dict[str, str],
    previous_report: Dict[str, object] | None = None,
) -> str:
    summary = report["summary"]
    baseline = _baseline_policy_details(report)
    baseline_lines = list(baseline["lines"])
    baseline_diff_lines = _baseline_policy_diff(report, previous_report) if baseline["degraded"] else []
    title = "ALERT: AutoBTCTrading Daily Execution Report" if baseline["degraded"] else "AutoBTCTrading Daily Execution Report"
    action_line = (
        "Action Required: Conservative baseline degraded to reprice-active path. Review executor settings and latest ledger immediately."
        if baseline["degraded"]
        else "Action Required: none"
    )
    return "\n".join(
        [
            title,
            f"Generated At: {generated_at.isoformat()}",
            f"Ledger: {ledger_path}",
            f"Events: {summary['events']}",
            f"Accepted Orders: {summary['accepted_orders']}",
            f"Filled Orders: {summary['filled_orders']}",
            f"Canceled Orders: {summary['canceled_orders']}",
            f"Fill Rate: {summary['fill_rate']:.4f}",
            f"Cancel Rate: {summary['cancel_rate']:.4f}",
            f"Final Equity: {summary['final_equity']:.8f}",
            f"Final Net Amount: {summary['final_net_amount']:.8f}",
            action_line,
            *[line.replace("- ", "") for line in baseline_lines],
            *baseline_diff_lines,
            f"Markdown Report: {output_paths['latest_md_path']}",
            f"JSON Report: {output_paths['latest_json_path']}",
        ]
    )


def _post_json(url: str, payload: Dict[str, object]) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        response.read()


def _send_notifications(message: str) -> List[str]:
    sent: List[str] = []
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if telegram_token and telegram_chat_id:
        _post_json(
            f"https://api.telegram.org/bot{telegram_token}/sendMessage",
            {"chat_id": telegram_chat_id, "text": message},
        )
        sent.append("telegram")

    feishu_webhook = os.getenv("FEISHU_WEBHOOK_URL") or os.getenv("FEISHU_BOT_WEBHOOK")
    if feishu_webhook:
        _post_json(feishu_webhook, {"msg_type": "text", "content": {"text": message}})
        sent.append("feishu")

    return sent


def generate_daily_report(ledger_path: str, output_dir: str) -> Dict[str, object]:
    now = datetime.now(timezone.utc)
    entries = load_ledger_entries(ledger_path)
    report = build_report(entries)

    out_dir = pathlib.Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp_label(now)

    json_path = out_dir / f"execution_report_{stamp}.json"
    md_path = out_dir / f"execution_report_{stamp}.md"
    latest_json_path = out_dir / "latest_execution_report.json"
    latest_md_path = out_dir / "latest_execution_report.md"
    previous_report = _load_previous_report(latest_json_path)

    json_payload = {
        "generated_at": now.isoformat(),
        "ledger_path": ledger_path,
        "report": report,
    }
    markdown_payload = _markdown_report(report, now, ledger_path)

    json_path.write_text(json.dumps(json_payload, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(markdown_payload, encoding="utf-8")
    latest_json_path.write_text(json.dumps(json_payload, indent=2, sort_keys=True), encoding="utf-8")
    latest_md_path.write_text(markdown_payload, encoding="utf-8")

    result: Dict[str, object] = {
        "json_path": str(json_path),
        "md_path": str(md_path),
        "latest_json_path": str(latest_json_path),
        "latest_md_path": str(latest_md_path),
    }
    message = _notification_text(report, now, ledger_path, result, previous_report=previous_report)
    try:
        result["notifications_sent"] = _send_notifications(message)
    except Exception as exc:
        result["notifications_sent"] = []
        result["notification_error"] = str(exc)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a daily execution report from execution_ledger.jsonl.")
    parser.add_argument(
        "--ledger-path",
        default=str(ROOT_DIR / "backend" / "execution_ledger.jsonl"),
        help="Path to execution_ledger.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "backend" / "reports" / "daily"),
        help="Directory to write JSON and Markdown reports into",
    )
    args = parser.parse_args()

    result = generate_daily_report(args.ledger_path, args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
