import argparse
import csv
import html
import json
import pathlib
from datetime import datetime, timezone
from typing import Any


ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "backend" / "reports" / "daily"
KLINES_PATH = ROOT_DIR / "backend" / "klines_history.csv"


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_last_jsonl_rows(path: pathlib.Path, limit: int = 120) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows[-limit:]


def _read_recent_klines(path: pathlib.Path, limit: int = 48) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for parts in reader:
            if len(parts) < 8:
                continue
            try:
                rows.append(
                    {
                        "timestamp": float(parts[0]),
                        "symbol": parts[1],
                        "open": float(parts[2]),
                        "high": float(parts[3]),
                        "low": float(parts[4]),
                        "close": float(parts[5]),
                        "volume": float(parts[6]),
                        "trades": int(float(parts[7])),
                    }
                )
            except ValueError:
                continue
    return rows[-limit:]


def _fmt_number(value: Any, digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
        sign = "+" if signed and number > 0 else ""
        return f"{sign}{number:,.{digits}f}"
    except Exception:
        return str(value)


def _fmt_ts(value: Any) -> str:
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).astimezone().strftime("%H:%M:%S")
    except Exception:
        return "-"


def _status_tone(value: str) -> str:
    value = (value or "").lower()
    if value in {"healthy", "ready_for_extended_validation", "zero-reprice path", "ok", "true"}:
        return "good"
    if value in {"observe", "degraded"}:
        return "warn"
    return "bad"


def _decision_state(row: dict[str, Any]) -> tuple[str, str]:
    side = str(row.get("side", "")).lower()
    score = row.get("signal_score")
    try:
        score_value = float(score)
    except Exception:
        score_value = 0.0
    if side == "buy" or score_value > 0.08:
        return "BUY", "positive"
    if side == "sell" or score_value < -0.08:
        return "SELL", "negative"
    return "FLAT", "neutral"


def _position_state(position: dict[str, Any]) -> tuple[str, str]:
    try:
        amount = float(position.get("net_amount", 0.0))
    except Exception:
        amount = 0.0
    if amount > 0.0001:
        return "LONG", "positive"
    if amount < -0.0001:
        return "SHORT", "negative"
    return "FLAT", "neutral"


def _ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    multiplier = 2 / (period + 1)
    result = [values[0]]
    for value in values[1:]:
        result.append((value - result[-1]) * multiplier + result[-1])
    return result


def _rolling_vwap(candles: list[dict[str, Any]], period: int = 12) -> list[float]:
    values: list[float] = []
    for index in range(len(candles)):
        start = max(0, index - period + 1)
        window = candles[start : index + 1]
        total_volume = sum(item["volume"] for item in window)
        if total_volume <= 0:
            values.append(candles[index]["close"])
            continue
        values.append(sum(item["close"] * item["volume"] for item in window) / total_volume)
    return values


def _build_polyline(values: list[float], width: int, height: int, color: str, min_value: float, max_value: float) -> str:
    if len(values) < 2 or max_value <= min_value:
        return ""
    points = []
    x_step = width / max(1, len(values) - 1)
    scale = max_value - min_value
    for index, value in enumerate(values):
        x = index * x_step
        y = height - ((value - min_value) / scale * height)
        points.append(f"{x:.2f},{y:.2f}")
    return f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{" ".join(points)}" />'


def _build_candlestick_svg(candles: list[dict[str, Any]], ledger_rows: list[dict[str, Any]]) -> str:
    if not candles:
        return '<div class="empty">No candle data yet.</div>'
    width = 920
    height = 300
    pad = 18
    highs = [row["high"] for row in candles]
    lows = [row["low"] for row in candles]
    closes = [row["close"] for row in candles]
    ema_fast = _ema(closes, 6)
    ema_slow = _ema(closes, 14)
    vwap = _rolling_vwap(candles, 12)
    min_price = min(lows)
    max_price = max(highs)
    if max_price <= min_price:
        max_price = min_price + 1
    inner_width = width - pad * 2
    inner_height = height - pad * 2
    candle_width = max(6, inner_width / max(1, len(candles)) * 0.62)

    def map_y(value: float) -> float:
        return pad + inner_height - ((value - min_price) / (max_price - min_price) * inner_height)

    candles_svg = []
    x_step = inner_width / max(1, len(candles))
    for index, candle in enumerate(candles):
        center_x = pad + index * x_step + x_step / 2
        open_y = map_y(candle["open"])
        close_y = map_y(candle["close"])
        high_y = map_y(candle["high"])
        low_y = map_y(candle["low"])
        body_top = min(open_y, close_y)
        body_height = max(abs(close_y - open_y), 2)
        tone = "#2dd4bf" if candle["close"] >= candle["open"] else "#f97316"
        candles_svg.append(
            f'<line x1="{center_x:.2f}" y1="{high_y:.2f}" x2="{center_x:.2f}" y2="{low_y:.2f}" stroke="{tone}" stroke-width="1.2" opacity="0.9" />'
        )
        candles_svg.append(
            f'<rect x="{center_x - candle_width / 2:.2f}" y="{body_top:.2f}" width="{candle_width:.2f}" height="{body_height:.2f}" rx="2" fill="{tone}" opacity="0.9" />'
        )

    guides = []
    for step in range(5):
        price = min_price + (max_price - min_price) * step / 4
        y = map_y(price)
        guides.append(f'<line x1="{pad}" y1="{y:.2f}" x2="{width - pad}" y2="{y:.2f}" stroke="rgba(148,163,184,0.16)" stroke-width="1" />')
        guides.append(f'<text x="{width - 8}" y="{y - 4:.2f}" text-anchor="end" fill="#94a3b8" font-size="11">{price:,.2f}</text>')
    last_price = closes[-1]
    last_price_y = map_y(last_price)
    guides.append(
        f'<line x1="{pad}" y1="{last_price_y:.2f}" x2="{width - pad}" y2="{last_price_y:.2f}" stroke="#f8fafc" stroke-width="1.2" stroke-dasharray="6 6" opacity="0.9" />'
    )
    guides.append(
        f'<rect x="{width - 102}" y="{last_price_y - 11:.2f}" width="86" height="20" rx="10" fill="rgba(248,250,252,0.12)" stroke="rgba(248,250,252,0.35)" />'
    )
    guides.append(
        f'<text x="{width - 59}" y="{last_price_y + 4:.2f}" text-anchor="middle" fill="#f8fafc" font-size="11">{last_price:,.2f}</text>'
    )

    overlays = [
        _build_polyline(ema_fast, inner_width, inner_height, "#facc15", min_price, max_price),
        _build_polyline(ema_slow, inner_width, inner_height, "#60a5fa", min_price, max_price),
        _build_polyline(vwap, inner_width, inner_height, "#f472b6", min_price, max_price),
    ]
    overlays = [item.replace('points="', f'transform="translate({pad},{pad})" points="', 1) for item in overlays if item]

    time_labels = []
    if len(candles) > 1:
        marker_indexes = sorted({0, len(candles) // 2, len(candles) - 1})
        for index in marker_indexes:
            candle = candles[index]
            center_x = pad + index * x_step + x_step / 2
            time_labels.append(
                f'<text x="{center_x:.2f}" y="{height - 4}" text-anchor="middle" fill="#94a3b8" font-size="11">{_fmt_ts(candle["timestamp"])}</text>'
            )

    markers = []
    fills = [row for row in ledger_rows if str(row.get("event_type", "")).lower() == "fill"][-3:]
    for row in fills:
        try:
            timestamp = float(row.get("timestamp"))
            price = float(row.get("fill_price") or row.get("order_price") or 0.0)
        except Exception:
            continue
        nearest_index = min(range(len(candles)), key=lambda idx: abs(candles[idx]["timestamp"] - timestamp))
        center_x = pad + nearest_index * x_step + x_step / 2
        y = map_y(price)
        side = str(row.get("side", "")).lower()
        tone = "#22c55e" if side == "buy" else "#fb7185"
        markers.append(f'<circle cx="{center_x:.2f}" cy="{y:.2f}" r="5.5" fill="{tone}" stroke="#f8fafc" stroke-width="1.2" />')
        markers.append(f'<text x="{center_x:.2f}" y="{y - 10:.2f}" text-anchor="middle" fill="{tone}" font-size="10">{html.escape(side.upper() or "FILL")}</text>')

    direction_label = "UP" if closes[-1] >= closes[0] else "DOWN"
    direction_tone = "#22c55e" if direction_label == "UP" else "#fb7185"

    return f"""
    <svg viewBox="0 0 {width} {height}" class="viz-svg" role="img" aria-label="candlestick chart">
      <rect x="0" y="0" width="{width}" height="{height}" rx="18" fill="url(#chart-bg)" />
      <defs>
        <linearGradient id="chart-bg" x1="0" x2="1" y1="0" y2="1">
          <stop offset="0%" stop-color="#101a2c" />
          <stop offset="100%" stop-color="#172554" />
        </linearGradient>
      </defs>
      {''.join(guides)}
      {''.join(candles_svg)}
      {''.join(overlays)}
      {''.join(markers)}
      <text x="22" y="24" fill="{direction_tone}" font-size="12">trend {direction_label}</text>
      {''.join(time_labels)}
    </svg>
    """


def _build_equity_svg(ledger_rows: list[dict[str, Any]]) -> str:
    if not ledger_rows:
        return '<div class="empty">No position data yet.</div>'
    width = 920
    height = 220
    pad = 18
    equities = []
    pnls = []
    for row in ledger_rows[-40:]:
        position = row.get("position", {})
        equities.append(float(position.get("equity", 0.0)))
        pnls.append(float(position.get("unrealized_pnl", 0.0)))
    all_values = equities + pnls
    min_value = min(all_values)
    max_value = max(all_values)
    if max_value <= min_value:
        max_value = min_value + 1
    inner_width = width - pad * 2
    inner_height = height - pad * 2
    equity_line = _build_polyline(equities, inner_width, inner_height, "#fb7185", min_value, max_value)
    pnl_line = _build_polyline(pnls, inner_width, inner_height, "#38bdf8", min_value, max_value)
    equity_line = equity_line.replace('points="', f'transform="translate({pad},{pad})" points="', 1) if equity_line else ""
    pnl_line = pnl_line.replace('points="', f'transform="translate({pad},{pad})" points="', 1) if pnl_line else ""
    zero_y = pad + inner_height - ((0 - min_value) / (max_value - min_value) * inner_height)
    return f"""
    <svg viewBox="0 0 {width} {height}" class="viz-svg" role="img" aria-label="equity and unrealized pnl chart">
      <rect x="0" y="0" width="{width}" height="{height}" rx="18" fill="#131a24" />
      <line x1="{pad}" y1="{zero_y:.2f}" x2="{width - pad}" y2="{zero_y:.2f}" stroke="rgba(226,232,240,0.18)" stroke-dasharray="4 6" />
      {equity_line}
      {pnl_line}
      <text x="{width - 16}" y="28" text-anchor="end" fill="#fb7185" font-size="12">equity</text>
      <text x="{width - 16}" y="46" text-anchor="end" fill="#38bdf8" font-size="12">unrealized pnl</text>
    </svg>
    """


def _build_signal_timeline_svg(ledger_rows: list[dict[str, Any]]) -> str:
    if not ledger_rows:
        return '<div class="empty">No timeline data yet.</div>'
    width = 920
    height = 240
    pad = 20
    recent = ledger_rows[-36:]
    signals = []
    positions = []
    pnls = []
    for row in recent:
        try:
            signals.append(float(row.get("signal_score", 0.0)))
        except Exception:
            signals.append(0.0)
        position = row.get("position", {})
        try:
            positions.append(float(position.get("net_amount", 0.0)))
        except Exception:
            positions.append(0.0)
        try:
            pnls.append(float(position.get("unrealized_pnl", 0.0)))
        except Exception:
            pnls.append(0.0)
    all_values = signals + positions + pnls
    min_value = min(all_values)
    max_value = max(all_values)
    if max_value <= min_value:
        max_value = min_value + 1.0
    inner_width = width - pad * 2
    inner_height = height - pad * 2
    signal_line = _build_polyline(signals, inner_width, inner_height, "#facc15", min_value, max_value)
    position_line = _build_polyline(positions, inner_width, inner_height, "#22c55e", min_value, max_value)
    pnl_line = _build_polyline(pnls, inner_width, inner_height, "#38bdf8", min_value, max_value)
    signal_line = signal_line.replace('points="', f'transform="translate({pad},{pad})" points="', 1) if signal_line else ""
    position_line = position_line.replace('points="', f'transform="translate({pad},{pad})" points="', 1) if position_line else ""
    pnl_line = pnl_line.replace('points="', f'transform="translate({pad},{pad})" points="', 1) if pnl_line else ""
    zero_y = pad + inner_height - ((0 - min_value) / (max_value - min_value) * inner_height)
    return f"""
    <svg viewBox="0 0 {width} {height}" class="viz-svg" role="img" aria-label="signal position pnl timeline">
      <rect x="0" y="0" width="{width}" height="{height}" rx="18" fill="#101721" />
      <line x1="{pad}" y1="{zero_y:.2f}" x2="{width - pad}" y2="{zero_y:.2f}" stroke="rgba(226,232,240,0.16)" stroke-dasharray="4 6" />
      {signal_line}
      {position_line}
      {pnl_line}
      <text x="{width - 18}" y="26" text-anchor="end" fill="#facc15" font-size="12">signal</text>
      <text x="{width - 18}" y="44" text-anchor="end" fill="#22c55e" font-size="12">position</text>
      <text x="{width - 18}" y="62" text-anchor="end" fill="#38bdf8" font-size="12">unrealized pnl</text>
    </svg>
    """


def _decision_rows(ledger_rows: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in reversed(ledger_rows):
        rows.append(
            {
                "time": _fmt_ts(row.get("timestamp")),
                "event": str(row.get("event_type", "-")),
                "side": str(row.get("side", "-")).upper(),
                "score": _fmt_number(row.get("signal_score"), 2, signed=True),
                "price": _fmt_number(row.get("order_price"), 2),
                "amount": _fmt_number(row.get("fill_amount") or row.get("order_amount"), 6),
                "regime": str(row.get("execution_regime", "-")),
                "explanation": str(row.get("explanation", "-")),
                "rationale": str(row.get("rationale", "-")),
                "status": str(row.get("status", "-")),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def build_html(
    *,
    health: dict[str, Any],
    readiness: dict[str, Any],
    ops: dict[str, Any],
    ledger_rows: list[dict[str, Any]],
    candles: list[dict[str, Any]],
) -> str:
    session_summary = readiness.get("session_summary", {})
    baseline_summary = readiness.get("baseline_summary", {})
    preferred_summary = readiness.get("preferred_regime_summary", {})
    latest_row = ledger_rows[-1] if ledger_rows else {}
    latest_position = latest_row.get("position", {})
    latest_candle = candles[-1] if candles else {}
    decision_label, decision_tone = _decision_state(latest_row)
    position_label, position_tone = _position_state(latest_position)
    risk_reasons = []
    try:
        if float(latest_position.get("unrealized_pnl", 0.0)) < -25:
            risk_reasons.append("unrealized drawdown")
    except Exception:
        pass
    try:
        if abs(float(latest_position.get("net_amount", 0.0))) > 1.5:
            risk_reasons.append("position size elevated")
    except Exception:
        pass
    if int(ops.get("runtime_alerts", {}).get("count", 0) or 0) > 0:
        risk_reasons.append("runtime alerts active")
    risk_label = "RISK HOT" if risk_reasons else "RISK NORMAL"
    risk_tone = "negative" if risk_reasons else "positive"
    risk_note = ", ".join(risk_reasons) if risk_reasons else "no active stress flags"

    checks = readiness.get("checks", {})
    check_rows = []
    for key, value in checks.items():
        tone = _status_tone(str(value).lower())
        check_rows.append(
            f'<div class="check {tone}"><span>{html.escape(key.replace("_", " "))}</span><strong>{html.escape(str(value))}</strong></div>'
        )

    latest_events = []
    for row in reversed(ledger_rows[-10:]):
        event_type = str(row.get("event_type", "-")).lower()
        event_tone = "positive" if event_type in {"fill", "accepted"} else "negative" if event_type in {"rejected", "canceled"} else "neutral"
        latest_events.append(
            f"""
            <tr class="tape-row {event_tone}">
              <td>{_fmt_ts(row.get("timestamp"))}</td>
              <td><span class="event-pill {event_tone}">{html.escape(str(row.get("event_type", "-")))}</span></td>
              <td>{html.escape(str(row.get("execution_regime", "-")))}</td>
              <td>{html.escape(str(row.get("side", "-")))}</td>
              <td class="price-cell">{_fmt_number(row.get("order_price"), 2)}</td>
              <td>{_fmt_number(row.get("fill_amount"), 6)}</td>
              <td>{html.escape(str(row.get("status", "-")))}</td>
            </tr>
            """
        )

    decision_cards = []
    for item in _decision_rows(ledger_rows):
        tone = "positive" if item["side"] == "BUY" else "negative" if item["side"] == "SELL" else "neutral"
        decision_cards.append(
            f"""
            <div class="decision-card {tone}">
              <div class="decision-head">
                <span>{html.escape(item["time"])}</span>
                <strong>{html.escape(item["event"])}</strong>
                <span>{html.escape(item["status"])}</span>
              </div>
              <div class="decision-meta">
                <b>{html.escape(item["side"])}</b>
                <b>{html.escape(item["regime"])}</b>
                <b>score {html.escape(item["score"])}</b>
                <b>{html.escape(item["price"])}</b>
                <b>{html.escape(item["amount"])}</b>
              </div>
              <p>{html.escape(item["explanation"])}</p>
              <small>{html.escape(item["rationale"])}</small>
            </div>
            """
        )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>AutoBTCTrading Shadow Trading Deck</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="refresh" content="5">
  <style>
    :root {{
      --bg: #06111f;
      --panel: rgba(9, 18, 33, 0.88);
      --panel-soft: rgba(14, 28, 47, 0.92);
      --line: rgba(148, 163, 184, 0.18);
      --ink: #edf2f7;
      --muted: #93a4b8;
      --good: #22c55e;
      --warn: #f59e0b;
      --bad: #fb7185;
      --aqua: #38bdf8;
      --card-shadow: 0 22px 60px rgba(0, 0, 0, 0.32);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      font-family: "Bahnschrift", "Microsoft YaHei", sans-serif;
      background:
        radial-gradient(circle at top left, rgba(56, 189, 248, 0.14), transparent 26%),
        radial-gradient(circle at bottom right, rgba(244, 114, 182, 0.12), transparent 24%),
        linear-gradient(135deg, #040b15 0%, #081424 52%, #0b1930 100%);
    }}
    .wrap {{
      max-width: 1520px;
      margin: 0 auto;
      padding: 22px;
    }}
    .alert-bar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      margin-bottom: 16px;
      padding: 14px 18px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.04);
      box-shadow: var(--card-shadow);
    }}
    .alert-bar.positive {{
      border-color: rgba(34,197,94,0.28);
      background: linear-gradient(90deg, rgba(34,197,94,0.18), rgba(9,18,33,0.92));
    }}
    .alert-bar.negative {{
      border-color: rgba(251,113,133,0.34);
      background: linear-gradient(90deg, rgba(251,113,133,0.20), rgba(9,18,33,0.92));
    }}
    .alert-bar strong {{
      font-size: 20px;
      letter-spacing: 0.06em;
    }}
    .alert-bar span {{
      color: var(--muted);
      font-size: 13px;
    }}
    .hero {{
      display: grid;
      grid-template-columns: 1.4fr 1fr;
      gap: 16px;
      margin-bottom: 16px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 20px;
      box-shadow: var(--card-shadow);
      backdrop-filter: blur(14px);
    }}
    .hero-title {{
      font-family: "Georgia", "Times New Roman", serif;
      font-size: 38px;
      line-height: 1;
      margin: 0 0 10px 0;
    }}
    .subtitle {{
      margin: 0;
      color: var(--muted);
      font-size: 15px;
      line-height: 1.6;
      max-width: 78ch;
    }}
    .tags {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 18px;
    }}
    .tag {{
      padding: 8px 12px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.04);
      color: var(--ink);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .tag.good {{ color: var(--good); border-color: rgba(34,197,94,0.24); background: rgba(34,197,94,0.08); }}
    .tag.warn {{ color: var(--warn); border-color: rgba(245,158,11,0.24); background: rgba(245,158,11,0.08); }}
    .tag.bad {{ color: var(--bad); border-color: rgba(251,113,133,0.24); background: rgba(251,113,133,0.08); }}
    .hero-side {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      align-content: start;
    }}
    .hero-side .signal-box {{
      min-height: 124px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      position: relative;
      overflow: hidden;
    }}
    .signal-box::after {{
      content: "";
      position: absolute;
      inset: auto -10% -35% auto;
      width: 140px;
      height: 140px;
      border-radius: 999px;
      background: radial-gradient(circle, rgba(255,255,255,0.16), transparent 68%);
      opacity: 0.75;
    }}
    .metric-box {{
      padding: 14px 16px;
      background: rgba(14, 28, 47, 0.92);
      border: 1px solid var(--line);
      border-radius: 18px;
    }}
    .metric-box span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 8px;
    }}
    .metric-box strong {{
      display: block;
      font-size: 28px;
      line-height: 1.1;
    }}
    .metric-box small {{
      display: block;
      margin-top: 6px;
      color: var(--muted);
      font-size: 12px;
    }}
    .metric-box.positive {{
      border-color: rgba(34,197,94,0.28);
      background: linear-gradient(135deg, rgba(34,197,94,0.18), rgba(14,28,47,0.96));
    }}
    .metric-box.negative {{
      border-color: rgba(251,113,133,0.28);
      background: linear-gradient(135deg, rgba(251,113,133,0.16), rgba(14,28,47,0.96));
    }}
    .metric-box.neutral {{
      border-color: rgba(56,189,248,0.28);
      background: linear-gradient(135deg, rgba(56,189,248,0.16), rgba(14,28,47,0.96));
    }}
    .signal-value {{
      font-size: 42px;
      font-weight: 700;
      letter-spacing: 0.06em;
      line-height: 1;
    }}
    .signal-sub {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      margin-top: 8px;
      color: var(--muted);
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .signal-dot {{
      width: 10px;
      height: 10px;
      border-radius: 999px;
      background: currentColor;
      box-shadow: 0 0 18px currentColor;
      animation: pulse 1.5s ease-in-out infinite;
    }}
    .main-grid {{
      display: grid;
      grid-template-columns: 1.45fr 0.95fr;
      gap: 16px;
      margin-bottom: 16px;
    }}
    .stack {{
      display: grid;
      gap: 16px;
    }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 12px;
    }}
    .section-head h2 {{
      margin: 0;
      font-family: "Georgia", "Times New Roman", serif;
      font-size: 24px;
      font-weight: 600;
    }}
    .section-head span {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .viz-svg {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 18px;
    }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      margin-top: 10px;
      color: var(--muted);
      font-size: 12px;
    }}
    .legend b {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 999px;
      margin-right: 6px;
      vertical-align: middle;
    }}
    .stats-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }}
    .stat-card {{
      padding: 14px 16px;
      border-radius: 16px;
      background: rgba(14, 28, 47, 0.92);
      border: 1px solid var(--line);
    }}
    .stat-card span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 8px;
    }}
    .stat-card strong {{
      font-size: 26px;
      line-height: 1.1;
    }}
    .checks {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    .check {{
      padding: 14px;
      border-radius: 16px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.03);
    }}
    .check span {{
      display: block;
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 8px;
    }}
    .check strong {{ font-size: 18px; }}
    .check.good {{ border-color: rgba(34,197,94,0.24); background: rgba(34,197,94,0.08); color: #bbf7d0; }}
    .check.warn {{ border-color: rgba(245,158,11,0.24); background: rgba(245,158,11,0.08); color: #fde68a; }}
    .check.bad {{ border-color: rgba(251,113,133,0.24); background: rgba(251,113,133,0.08); color: #fecdd3; }}
    .decision-flow {{
      display: grid;
      gap: 10px;
    }}
    .decision-card {{
      padding: 14px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: linear-gradient(135deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02));
    }}
    .decision-card.positive {{ border-left: 4px solid var(--good); }}
    .decision-card.negative {{ border-left: 4px solid var(--bad); }}
    .decision-card.neutral {{ border-left: 4px solid var(--aqua); }}
    .decision-head {{
      display: flex;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .decision-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .decision-meta b {{
      padding: 6px 8px;
      border-radius: 999px;
      background: rgba(255,255,255,0.06);
      font-size: 12px;
      font-weight: 600;
    }}
    .decision-card p {{
      margin: 0 0 6px 0;
      font-size: 14px;
      line-height: 1.5;
    }}
    .decision-card small {{
      color: var(--muted);
      line-height: 1.5;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      text-align: left;
      padding: 11px 8px;
      border-bottom: 1px solid var(--line);
    }}
    th {{
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .tape-row.positive {{
      background: rgba(34,197,94,0.04);
    }}
    .tape-row.negative {{
      background: rgba(251,113,133,0.04);
    }}
    .event-pill {{
      display: inline-block;
      padding: 4px 8px;
      border-radius: 999px;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      border: 1px solid var(--line);
    }}
    .event-pill.positive {{
      color: #bbf7d0;
      border-color: rgba(34,197,94,0.24);
      background: rgba(34,197,94,0.12);
    }}
    .event-pill.negative {{
      color: #fecdd3;
      border-color: rgba(251,113,133,0.24);
      background: rgba(251,113,133,0.12);
    }}
    .event-pill.neutral {{
      color: #bae6fd;
      border-color: rgba(56,189,248,0.24);
      background: rgba(56,189,248,0.12);
    }}
    .price-cell {{
      font-weight: 700;
      color: #f8fafc;
    }}
    .footer {{
      color: var(--muted);
      font-size: 12px;
    }}
    .empty {{
      color: var(--muted);
      padding: 24px 0;
      text-align: center;
    }}
    @keyframes pulse {{
      0% {{ transform: scale(0.92); opacity: 0.7; }}
      50% {{ transform: scale(1.15); opacity: 1; }}
      100% {{ transform: scale(0.92); opacity: 0.7; }}
    }}
    @media (max-width: 1080px) {{
      .hero, .main-grid, .hero-side, .stats-grid, .checks {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="alert-bar {risk_tone}">
      <strong>{html.escape(risk_label)}</strong>
      <span>{html.escape(risk_note)} | runtime alerts: {html.escape(str(ops.get("runtime_alerts", {}).get("count", 0)))}</span>
    </div>
    <div class="hero">
      <div class="panel">
        <h1 class="hero-title">Shadow Trading Deck</h1>
        <p class="subtitle">这不是汇总报表，而是一块实时盯盘板。上半屏给你行情与技术指标，下半屏给你决策流、持仓和盈亏跳动。窗口每 5 秒自动刷新，适合直接挂在副屏观察 shadow session。</p>
        <div class="tags">
          <div class="tag {_status_tone(ops.get("health", ""))}">health: {html.escape(str(ops.get("health", "-")))}</div>
          <div class="tag {_status_tone(ops.get("baseline_status", ""))}">baseline: {html.escape(str(ops.get("baseline_status", "-")))}</div>
          <div class="tag {_status_tone(readiness.get("readiness_status", ""))}">readiness: {html.escape(str(readiness.get("readiness_status", "-")))}</div>
          <div class="tag">regime: {html.escape(str(health.get("observed_execution_regime", "-")))}</div>
          <div class="tag">strategy: {html.escape(str(readiness.get("strategy_type", "-")))}</div>
          <div class="tag">candidate: {html.escape(str(readiness.get("candidate_id", "-")))}</div>
        </div>
      </div>
      <div class="hero-side">
        <div class="metric-box signal-box {decision_tone}">
          <span>Decision Light</span>
          <strong class="signal-value">{html.escape(decision_label)}</strong>
          <div class="signal-sub"><i class="signal-dot"></i>{html.escape(str(health.get("observed_execution_regime", "-")))}</div>
        </div>
        <div class="metric-box signal-box {position_tone}">
          <span>Position Light</span>
          <strong class="signal-value">{html.escape(position_label)}</strong>
          <div class="signal-sub"><i class="signal-dot"></i>{_fmt_number(latest_position.get("net_amount"), 6, signed=True)} BTC</div>
        </div>
        <div class="metric-box">
          <span>Last Price</span>
          <strong>{_fmt_number(latest_candle.get("close"), 2)}</strong>
          <small>{html.escape(_fmt_ts(latest_candle.get("timestamp")))}</small>
        </div>
        <div class="metric-box">
          <span>Signal Score</span>
          <strong>{_fmt_number(latest_row.get("signal_score"), 2, signed=True)}</strong>
          <small>{html.escape(str(latest_row.get("explanation", "-")))}</small>
        </div>
        <div class="metric-box">
          <span>Final Equity</span>
          <strong>{_fmt_number(session_summary.get("final_equity"), 2)}</strong>
          <small>delta {_fmt_number(readiness.get("session_equity_delta"), 2, signed=True)}</small>
        </div>
        <div class="metric-box">
          <span>Unrealized PnL</span>
          <strong>{_fmt_number(latest_position.get("unrealized_pnl"), 2, signed=True)}</strong>
          <small>net {_fmt_number(latest_position.get("net_amount"), 6, signed=True)} BTC</small>
        </div>
      </div>
    </div>

    <div class="main-grid">
      <div class="stack">
        <div class="panel">
          <div class="section-head">
            <h2>Recent Candles + Technical Context</h2>
            <span>EMA(6) / EMA(14) / rolling VWAP</span>
          </div>
          {_build_candlestick_svg(candles, ledger_rows)}
          <div class="legend">
            <span><b style="background:#2dd4bf;"></b>bull candle</span>
            <span><b style="background:#f97316;"></b>bear candle</span>
            <span><b style="background:#facc15;"></b>ema fast</span>
            <span><b style="background:#60a5fa;"></b>ema slow</span>
            <span><b style="background:#f472b6;"></b>rolling vwap</span>
          </div>
        </div>

        <div class="panel">
          <div class="section-head">
            <h2>Position + PnL Pulse</h2>
            <span>equity and unrealized pnl</span>
          </div>
          {_build_equity_svg(ledger_rows)}
          <div class="stats-grid" style="margin-top:12px;">
            <div class="stat-card"><span>Market Value</span><strong>{_fmt_number(latest_position.get("market_value"), 2, signed=True)}</strong></div>
            <div class="stat-card"><span>Realized PnL</span><strong>{_fmt_number(latest_position.get("realized_pnl"), 2, signed=True)}</strong></div>
            <div class="stat-card"><span>Cash Balance</span><strong>{_fmt_number(latest_position.get("cash_balance"), 2)}</strong></div>
          </div>
        </div>

        <div class="panel">
          <div class="section-head">
            <h2>Signal -> Position -> PnL</h2>
            <span>same timeline</span>
          </div>
          {_build_signal_timeline_svg(ledger_rows)}
        </div>
      </div>

      <div class="stack">
        <div class="panel">
          <div class="section-head">
            <h2>Risk Radar</h2>
            <span>live shadow stress check</span>
          </div>
          <div class="metric-box signal-box {risk_tone}" style="min-height:0;margin-bottom:12px;">
            <span>Risk Status</span>
            <strong class="signal-value">{html.escape(risk_label)}</strong>
            <div class="signal-sub"><i class="signal-dot"></i>{html.escape(risk_note)}</div>
          </div>
        </div>

        <div class="panel">
          <div class="section-head">
            <h2>Trading Decision Flow</h2>
            <span>latest actions</span>
          </div>
          <div class="decision-flow">
            {''.join(decision_cards) if decision_cards else '<div class="empty">No recent decisions yet.</div>'}
          </div>
        </div>

        <div class="panel">
          <div class="section-head">
            <h2>Guardrails</h2>
            <span>readiness checks</span>
          </div>
          <div class="checks">
            {''.join(check_rows)}
          </div>
        </div>
      </div>
    </div>

    <div class="main-grid">
      <div class="panel">
        <div class="section-head">
          <h2>Execution Pulse</h2>
          <span>session / baseline / preferred regime</span>
        </div>
        <div class="stats-grid">
          <div class="stat-card"><span>Session Fill Rate</span><strong>{_fmt_number(session_summary.get("fill_rate"), 4)}</strong></div>
          <div class="stat-card"><span>Session Cancel Rate</span><strong>{_fmt_number(session_summary.get("cancel_rate"), 4)}</strong></div>
          <div class="stat-card"><span>Session Reprice</span><strong>{html.escape(str(session_summary.get("reprice_events", "-")))}</strong></div>
          <div class="stat-card"><span>Baseline Equity</span><strong>{_fmt_number(baseline_summary.get("final_equity"), 2)}</strong></div>
          <div class="stat-card"><span>Baseline Fill Rate</span><strong>{_fmt_number(baseline_summary.get("fill_rate"), 4)}</strong></div>
          <div class="stat-card"><span>Baseline Reprice</span><strong>{html.escape(str(baseline_summary.get("reprice_events", "-")))}</strong></div>
          <div class="stat-card"><span>Preferred Regime</span><strong>{html.escape(str(readiness.get("preferred_regime", "-")))}</strong></div>
          <div class="stat-card"><span>Preferred Equity</span><strong>{_fmt_number(preferred_summary.get("final_equity"), 2)}</strong></div>
          <div class="stat-card"><span>Runtime Alerts</span><strong>{html.escape(str(ops.get("runtime_alerts", {}).get("count", "-")))}</strong></div>
        </div>
      </div>

      <div class="panel">
        <div class="section-head">
          <h2>Session Context</h2>
          <span>live block still active</span>
        </div>
        <div class="stats-grid">
          <div class="stat-card"><span>Mode</span><strong>{html.escape(str(health.get("observed_mode", "-")))}</strong></div>
          <div class="stat-card"><span>Services</span><strong>{html.escape(str(health.get("service_count", "-")))}</strong></div>
          <div class="stat-card"><span>Started</span><strong>{html.escape(_fmt_ts(health.get("started_at")))}</strong></div>
          <div class="stat-card"><span>Profile</span><strong>{html.escape(str(readiness.get("deployment_profile", "-")))}</strong></div>
          <div class="stat-card"><span>Best Preferred</span><strong>{html.escape(str(readiness.get("preferred_regime", "-")))}</strong></div>
          <div class="stat-card"><span>Observed Regime</span><strong>{html.escape(str(health.get("observed_execution_regime", "-")))}</strong></div>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="section-head">
        <h2>Latest Ledger Tape</h2>
        <span>most recent 10 shadow events</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Time</th>
            <th>Event</th>
            <th>Regime</th>
            <th>Side</th>
            <th>Price</th>
            <th>Fill</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {''.join(latest_events) if latest_events else '<tr><td colspan="7">No shadow ledger events yet.</td></tr>'}
        </tbody>
      </table>
      <div class="footer" style="margin-top:12px;">Generated {html.escape(datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"))}. Auto-refresh every 5 seconds.</div>
    </div>
  </div>
</body>
</html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a richer local HTML deck for the shadow session.")
    parser.add_argument("--health-path", default=str(REPORT_DIR / "latest_shadow_champion_cluster_health.json"))
    parser.add_argument("--readiness-path", default=str(REPORT_DIR / "latest_shadow_champion_readiness_report.json"))
    parser.add_argument("--ops-path", default=str(REPORT_DIR / "latest_shadow_ops_dashboard.json"))
    parser.add_argument("--ledger-path", default=str(REPORT_DIR / "shadow_execution_ledger.jsonl"))
    parser.add_argument("--klines-path", default=str(KLINES_PATH))
    parser.add_argument("--output-path", default=str(REPORT_DIR / "latest_shadow_monitor_window.html"))
    args = parser.parse_args()

    health = _read_json(pathlib.Path(args.health_path))
    readiness = _read_json(pathlib.Path(args.readiness_path))
    ops = _read_json(pathlib.Path(args.ops_path))
    ledger_rows = _read_last_jsonl_rows(pathlib.Path(args.ledger_path))
    candles = _read_recent_klines(pathlib.Path(args.klines_path))
    output_path = pathlib.Path(args.output_path)
    output_path.write_text(
        build_html(health=health, readiness=readiness, ops=ops, ledger_rows=ledger_rows, candles=candles),
        encoding="utf-8",
    )
    print(json.dumps({"output_path": str(output_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
