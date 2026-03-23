import argparse
import html
import json
import pathlib
from datetime import datetime, timezone
from typing import Any


ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "backend" / "reports" / "daily"


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_last_jsonl_rows(path: pathlib.Path, limit: int = 8) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows[-limit:]


def _fmt_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):,.{digits}f}"
    except Exception:
        return str(value)


def _status_tone(value: str) -> str:
    value = (value or "").lower()
    if value in {"healthy", "ready_for_extended_validation", "zero-reprice path", "ok", "true"}:
        return "good"
    if value in {"observe", "degraded"}:
        return "warn"
    return "bad"


def build_html(
    *,
    health: dict[str, Any],
    readiness: dict[str, Any],
    ops: dict[str, Any],
    ledger_rows: list[dict[str, Any]],
) -> str:
    latest_events = []
    for row in reversed(ledger_rows):
        latest_events.append(
            f"""
            <tr>
              <td>{html.escape(str(row.get("event_type", "-")))}</td>
              <td>{html.escape(str(row.get("execution_regime", "-")))}</td>
              <td>{html.escape(str(row.get("side", "-")))}</td>
              <td>{_fmt_number(row.get("order_price"), 2)}</td>
              <td>{_fmt_number(row.get("fill_amount"), 6)}</td>
              <td>{html.escape(str(row.get("status", "-")))}</td>
              <td>{html.escape(str(row.get("champion_candidate_id", "-")))}</td>
            </tr>
            """
        )

    checks = readiness.get("checks", {})
    check_rows = []
    for key, value in checks.items():
        tone = _status_tone(str(value).lower())
        check_rows.append(f'<div class="check {tone}"><span>{html.escape(key)}</span><strong>{html.escape(str(value))}</strong></div>')

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>AutoBTCTrading Shadow Monitor</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    :root {{
      --bg: #f3efe6;
      --panel: #fffaf1;
      --ink: #1b1a17;
      --muted: #6d685d;
      --good: #165b33;
      --good-bg: #ddf3e3;
      --warn: #8a5a00;
      --warn-bg: #fff0cc;
      --bad: #8b1e1e;
      --bad-bg: #ffdede;
      --line: #d7cfbf;
      --accent: #1947b3;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top right, #d8e7ff 0, transparent 25%),
        radial-gradient(circle at bottom left, #f7d7b9 0, transparent 30%),
        var(--bg);
    }}
    .wrap {{
      max-width: 1400px;
      margin: 0 auto;
      padding: 24px;
    }}
    .hero {{
      display: grid;
      grid-template-columns: 2fr 1fr;
      gap: 16px;
      margin-bottom: 16px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 10px 30px rgba(27, 26, 23, 0.06);
    }}
    .kpis, .checks {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    .kpi, .check {{
      border-radius: 14px;
      padding: 14px;
      border: 1px solid var(--line);
      background: #fff;
    }}
    .kpi span, .check span {{
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi strong, .check strong {{
      font-size: 24px;
    }}
    .good {{ background: var(--good-bg); color: var(--good); }}
    .warn {{ background: var(--warn-bg); color: var(--warn); }}
    .bad {{ background: var(--bad-bg); color: var(--bad); }}
    .grid {{
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 16px;
      margin-bottom: 16px;
    }}
    .meta {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    .meta div {{
      padding: 10px 12px;
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 12px;
    }}
    .meta label {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
      text-transform: uppercase;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
    }}
    th {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .footer {{
      color: var(--muted);
      font-size: 13px;
    }}
    @media (max-width: 980px) {{
      .hero, .grid, .kpis, .checks, .meta {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div class="panel">
        <h1 style="margin:0 0 8px 0;">Shadow Session Monitor</h1>
        <p style="margin:0;color:var(--muted);">盯当前 shadow rollout 的健康度、readiness、baseline 稳定性和最近成交。</p>
      </div>
      <div class="panel">
        <div class="footer">生成时间</div>
        <div style="font-size:22px;font-weight:700;margin-top:6px;">{html.escape(datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"))}</div>
      </div>
    </div>

    <div class="panel" style="margin-bottom:16px;">
      <div class="kpis">
        <div class="kpi {_status_tone(ops.get("health", ""))}">
          <span>Shadow Health</span>
          <strong>{html.escape(str(ops.get("health", "-")))}</strong>
        </div>
        <div class="kpi {_status_tone(ops.get("baseline_status", ""))}">
          <span>Baseline Status</span>
          <strong>{html.escape(str(ops.get("baseline_status", "-")))}</strong>
        </div>
        <div class="kpi {_status_tone(readiness.get("readiness_status", ""))}">
          <span>Readiness</span>
          <strong>{html.escape(str(readiness.get("readiness_status", "-")))}</strong>
        </div>
        <div class="kpi {_status_tone(str(health.get("healthy", False)).lower())}">
          <span>Cluster Healthy</span>
          <strong>{html.escape(str(health.get("healthy", "-")))}</strong>
        </div>
      </div>
    </div>

    <div class="grid">
      <div class="panel">
        <h2 style="margin-top:0;">Session Snapshot</h2>
        <div class="kpis">
          <div class="kpi"><span>Final Equity</span><strong>{_fmt_number(readiness.get("session_summary", {}).get("final_equity"), 2)}</strong></div>
          <div class="kpi"><span>Fill Rate</span><strong>{_fmt_number(readiness.get("session_summary", {}).get("fill_rate"), 4)}</strong></div>
          <div class="kpi"><span>Cancel Rate</span><strong>{_fmt_number(readiness.get("session_summary", {}).get("cancel_rate"), 4)}</strong></div>
          <div class="kpi"><span>Reprice Events</span><strong>{html.escape(str(readiness.get("session_summary", {}).get("reprice_events", "-")))}</strong></div>
        </div>
        <div class="meta" style="margin-top:14px;">
          <div><label>Candidate</label><strong>{html.escape(str(readiness.get("candidate_id", "-")))}</strong></div>
          <div><label>Strategy</label><strong>{html.escape(str(readiness.get("strategy_type", "-")))}</strong></div>
          <div><label>Preferred Regime</label><strong>{html.escape(str(readiness.get("preferred_regime", "-")))}</strong></div>
          <div><label>Observed Regime</label><strong>{html.escape(str(health.get("observed_execution_regime", "-")))}</strong></div>
          <div><label>Execution Mode</label><strong>{html.escape(str(health.get("observed_mode", "-")))}</strong></div>
          <div><label>Runtime Alerts</label><strong>{html.escape(str(ops.get("runtime_alerts", {}).get("count", "-")))}</strong></div>
        </div>
      </div>

      <div class="panel">
        <h2 style="margin-top:0;">Gate Checks</h2>
        <div class="checks">
          {''.join(check_rows)}
        </div>
      </div>
    </div>

    <div class="grid">
      <div class="panel">
        <h2 style="margin-top:0;">Baseline Guardrails</h2>
        <div class="meta">
          <div><label>Baseline Fill Rate</label><strong>{_fmt_number(readiness.get("baseline_summary", {}).get("fill_rate"), 4)}</strong></div>
          <div><label>Baseline Cancel Rate</label><strong>{_fmt_number(readiness.get("baseline_summary", {}).get("cancel_rate"), 4)}</strong></div>
          <div><label>Baseline Reprice Events</label><strong>{html.escape(str(readiness.get("baseline_summary", {}).get("reprice_events", "-")))}</strong></div>
          <div><label>Baseline Final Equity</label><strong>{_fmt_number(readiness.get("baseline_summary", {}).get("final_equity"), 2)}</strong></div>
        </div>
      </div>
      <div class="panel">
        <h2 style="margin-top:0;">Preferred Regime</h2>
        <div class="meta">
          <div><label>Preferred Fill Rate</label><strong>{_fmt_number(readiness.get("preferred_regime_summary", {}).get("fill_rate"), 4)}</strong></div>
          <div><label>Preferred Cancel Rate</label><strong>{_fmt_number(readiness.get("preferred_regime_summary", {}).get("cancel_rate"), 4)}</strong></div>
          <div><label>Preferred Reprice Events</label><strong>{html.escape(str(readiness.get("preferred_regime_summary", {}).get("reprice_events", "-")))}</strong></div>
          <div><label>Preferred Final Equity</label><strong>{_fmt_number(readiness.get("preferred_regime_summary", {}).get("final_equity"), 2)}</strong></div>
        </div>
      </div>
    </div>

    <div class="panel">
      <h2 style="margin-top:0;">Latest Shadow Ledger Events</h2>
      <table>
        <thead>
          <tr>
            <th>Event</th>
            <th>Regime</th>
            <th>Side</th>
            <th>Price</th>
            <th>Fill</th>
            <th>Status</th>
            <th>Candidate</th>
          </tr>
        </thead>
        <tbody>
          {''.join(latest_events) if latest_events else '<tr><td colspan="7">No shadow ledger events yet.</td></tr>'}
        </tbody>
      </table>
    </div>
  </div>
</body>
</html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a local HTML monitor window for the shadow session.")
    parser.add_argument("--health-path", default=str(REPORT_DIR / "latest_shadow_champion_cluster_health.json"))
    parser.add_argument("--readiness-path", default=str(REPORT_DIR / "latest_shadow_champion_readiness_report.json"))
    parser.add_argument("--ops-path", default=str(REPORT_DIR / "latest_shadow_ops_dashboard.json"))
    parser.add_argument("--ledger-path", default=str(REPORT_DIR / "shadow_execution_ledger.jsonl"))
    parser.add_argument("--output-path", default=str(REPORT_DIR / "latest_shadow_monitor_window.html"))
    args = parser.parse_args()

    health = _read_json(pathlib.Path(args.health_path))
    readiness = _read_json(pathlib.Path(args.readiness_path))
    ops = _read_json(pathlib.Path(args.ops_path))
    ledger_rows = _read_last_jsonl_rows(pathlib.Path(args.ledger_path))
    output_path = pathlib.Path(args.output_path)
    output_path.write_text(
        build_html(health=health, readiness=readiness, ops=ops, ledger_rows=ledger_rows),
        encoding="utf-8",
    )
    print(json.dumps({"output_path": str(output_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
