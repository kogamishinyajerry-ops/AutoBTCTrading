import argparse
import json
import pathlib
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.ledger_replay import load_ledger_entries
except ImportError:
    from execution.ledger_replay import load_ledger_entries


def summarize_ledger(entries: List[Dict[str, object]]) -> Dict[str, object]:
    if not entries:
        return {
            "events": 0,
            "orders_seen": 0,
            "accepted_orders": 0,
            "filled_orders": 0,
            "fill_events": 0,
            "canceled_orders": 0,
            "rejected_orders": 0,
            "timeout_cancels": 0,
            "reprice_events": 0,
            "fill_rate": 0.0,
            "cancel_rate": 0.0,
            "total_fees": 0.0,
            "final_equity": 0.0,
            "final_net_amount": 0.0,
            "max_reprice_count": 0,
            "latest_timestamp": None,
        }

    accepted_orders = set()
    filled_orders = set()
    canceled_orders = set()
    rejected_orders = set()
    orders_seen = set()
    fill_events = 0
    timeout_cancels = 0
    reprice_events = 0
    total_fees = 0.0
    final_equity = 0.0
    final_net_amount = 0.0
    max_reprice_count = 0
    latest_timestamp = None

    for entry in entries:
        order_id = entry.get("order_id")
        event_type = entry.get("event_type")
        reason = entry.get("reason") or ""
        lifecycle = entry.get("payload", {}).get("lifecycle") or entry.get("lifecycle") or {}
        position = entry.get("position") or {}

        if order_id:
            orders_seen.add(order_id)
        if event_type == "accepted" and order_id:
            accepted_orders.add(order_id)
        if event_type == "fill":
            fill_events += 1
            total_fees += float(entry.get("fee") or 0.0)
            if order_id and entry.get("status") == "FILLED":
                filled_orders.add(order_id)
        if event_type == "canceled" and order_id:
            canceled_orders.add(order_id)
            if reason == "timeout_cancel":
                timeout_cancels += 1
        if event_type == "rejected" and order_id:
            rejected_orders.add(order_id)
        if reason == "timeout_reprice":
            reprice_events += 1

        if lifecycle:
            max_reprice_count = max(max_reprice_count, int(lifecycle.get("reprice_count", 0)))
        if position:
            final_equity = float(position.get("equity", final_equity))
            final_net_amount = float(position.get("net_amount", final_net_amount))
        if entry.get("timestamp") is not None:
            latest_timestamp = entry["timestamp"]

    accepted_count = len(accepted_orders)
    canceled_count = len(canceled_orders)
    filled_count = len(filled_orders)

    return {
        "events": len(entries),
        "orders_seen": len(orders_seen),
        "accepted_orders": accepted_count,
        "filled_orders": filled_count,
        "fill_events": fill_events,
        "canceled_orders": canceled_count,
        "rejected_orders": len(rejected_orders),
        "timeout_cancels": timeout_cancels,
        "reprice_events": reprice_events,
        "fill_rate": (filled_count / accepted_count) if accepted_count else 0.0,
        "cancel_rate": (canceled_count / accepted_count) if accepted_count else 0.0,
        "total_fees": total_fees,
        "final_equity": final_equity,
        "final_net_amount": final_net_amount,
        "max_reprice_count": max_reprice_count,
        "latest_timestamp": latest_timestamp,
    }


def build_profile_regime_breakdown(entries: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for entry in entries:
        profile = entry.get("deployment_profile") or "unknown"
        regime = entry.get("execution_regime") or "unknown"
        buckets[f"{profile}|{regime}"].append(entry)
    return {
        key: summarize_ledger(group_entries)
        for key, group_entries in sorted(buckets.items(), key=lambda item: item[0])
    }


def build_order_timelines(entries: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    timelines: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for entry in entries:
        order_id = entry.get("order_id")
        if not order_id:
            continue
        timelines[order_id].append(
            {
                "timestamp": entry.get("timestamp"),
                "event_type": entry.get("event_type"),
                "status": entry.get("status"),
                "reason": entry.get("reason"),
                "fill_amount": entry.get("fill_amount") or entry.get("payload", {}).get("fill", {}).get("amount"),
                "equity": (entry.get("position") or {}).get("equity"),
                "reprice_count": (entry.get("payload", {}).get("lifecycle") or entry.get("lifecycle") or {}).get(
                    "reprice_count", 0
                ),
            }
        )
    for order_id in timelines:
        timelines[order_id].sort(key=lambda item: (item["timestamp"] is None, item["timestamp"]))
    return dict(timelines)


def build_hourly_breakdown(entries: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    buckets: Dict[str, Dict[str, object]] = defaultdict(
        lambda: {
            "events": 0,
            "accepted_orders": 0,
            "fill_events": 0,
            "canceled_orders": 0,
            "rejected_orders": 0,
            "reprice_events": 0,
            "total_fees": 0.0,
            "last_equity": 0.0,
        }
    )

    for entry in entries:
        bucket = _hour_bucket(entry.get("timestamp"))
        row = buckets[bucket]
        row["events"] += 1
        if entry.get("event_type") == "accepted":
            row["accepted_orders"] += 1
        if entry.get("event_type") == "fill":
            row["fill_events"] += 1
            row["total_fees"] += float(entry.get("fee") or 0.0)
        if entry.get("event_type") == "canceled":
            row["canceled_orders"] += 1
        if entry.get("event_type") == "rejected":
            row["rejected_orders"] += 1
        if (entry.get("reason") or "") == "timeout_reprice":
            row["reprice_events"] += 1
        if entry.get("position"):
            row["last_equity"] = float(entry["position"].get("equity", row["last_equity"]))

    return dict(sorted(buckets.items(), key=lambda item: item[0]))


def build_equity_curve(entries: List[Dict[str, object]]) -> List[Dict[str, float]]:
    curve: List[Dict[str, float]] = []
    for entry in entries:
        position = entry.get("position") or {}
        if entry.get("timestamp") is None or "equity" not in position:
            continue
        curve.append(
            {
                "timestamp": float(entry["timestamp"]),
                "equity": float(position["equity"]),
                "net_amount": float(position.get("net_amount", 0.0)),
            }
        )
    curve.sort(key=lambda point: point["timestamp"])
    return curve


def build_order_durations(order_timelines: Dict[str, List[Dict[str, object]]]) -> Dict[str, Dict[str, object]]:
    durations: Dict[str, Dict[str, object]] = {}
    for order_id, events in order_timelines.items():
        accepted_ts = next((event["timestamp"] for event in events if event["event_type"] == "accepted"), None)
        first_fill_ts = next((event["timestamp"] for event in events if event["event_type"] == "fill"), None)
        terminal_event = next(
            (event for event in reversed(events) if event["status"] in {"FILLED", "CANCELED", "REJECTED"}),
            events[-1] if events else None,
        )
        terminal_ts = terminal_event["timestamp"] if terminal_event else None
        durations[order_id] = {
            "accepted_timestamp": accepted_ts,
            "first_fill_timestamp": first_fill_ts,
            "terminal_timestamp": terminal_ts,
            "time_to_first_fill_sec": _duration_seconds(accepted_ts, first_fill_ts),
            "time_to_terminal_sec": _duration_seconds(accepted_ts, terminal_ts),
            "terminal_status": terminal_event["status"] if terminal_event else None,
        }
    return durations


def build_report(entries: List[Dict[str, object]]) -> Dict[str, object]:
    order_timelines = build_order_timelines(entries)
    return {
        "summary": summarize_ledger(entries),
        "profile_regime_breakdown": build_profile_regime_breakdown(entries),
        "hourly_breakdown": build_hourly_breakdown(entries),
        "equity_curve": build_equity_curve(entries),
        "order_timelines": order_timelines,
        "order_durations": build_order_durations(order_timelines),
    }


def render_summary(summary: Dict[str, object]) -> str:
    return "\n".join(
        [
            f"events: {summary['events']}",
            f"orders_seen: {summary['orders_seen']}",
            f"accepted_orders: {summary['accepted_orders']}",
            f"filled_orders: {summary['filled_orders']}",
            f"fill_events: {summary['fill_events']}",
            f"canceled_orders: {summary['canceled_orders']}",
            f"rejected_orders: {summary['rejected_orders']}",
            f"timeout_cancels: {summary['timeout_cancels']}",
            f"reprice_events: {summary['reprice_events']}",
            f"fill_rate: {summary['fill_rate']:.4f}",
            f"cancel_rate: {summary['cancel_rate']:.4f}",
            f"total_fees: {summary['total_fees']:.8f}",
            f"final_equity: {summary['final_equity']:.8f}",
            f"final_net_amount: {summary['final_net_amount']:.8f}",
            f"max_reprice_count: {summary['max_reprice_count']}",
            f"latest_timestamp: {summary['latest_timestamp']}",
        ]
    )


def render_hourly_breakdown(hourly_breakdown: Dict[str, Dict[str, object]]) -> str:
    lines = ["hourly_breakdown:"]
    if not hourly_breakdown:
        lines.append("  <empty>")
        return "\n".join(lines)
    for bucket, row in hourly_breakdown.items():
        lines.append(
            "  "
            + f"{bucket} events={row['events']} accepted={row['accepted_orders']} fills={row['fill_events']} "
            + f"cancels={row['canceled_orders']} reprices={row['reprice_events']} "
            + f"fees={row['total_fees']:.8f} equity={row['last_equity']:.8f}"
        )
    return "\n".join(lines)


def render_profile_regime_breakdown(profile_regime_breakdown: Dict[str, Dict[str, object]]) -> str:
    lines = ["profile_regime_breakdown:"]
    if not profile_regime_breakdown:
        lines.append("  <empty>")
        return "\n".join(lines)
    for bucket, row in profile_regime_breakdown.items():
        lines.append(
            "  "
            + f"{bucket} events={row['events']} accepted={row['accepted_orders']} fills={row['fill_events']} "
            + f"cancels={row['canceled_orders']} reprices={row['reprice_events']} "
            + f"fill_rate={row['fill_rate']:.4f} cancel_rate={row['cancel_rate']:.4f} "
            + f"equity={row['final_equity']:.8f}"
        )
    return "\n".join(lines)


def render_order_timelines(order_timelines: Dict[str, List[Dict[str, object]]]) -> str:
    lines = ["order_timelines:"]
    if not order_timelines:
        lines.append("  <empty>")
        return "\n".join(lines)
    for order_id, events in order_timelines.items():
        lines.append(f"  {order_id}:")
        for event in events:
            lines.append(
                "    "
                + f"{event['timestamp']} {event['event_type']} status={event['status']} "
                + f"reason={event['reason']} fill_amount={event['fill_amount']} "
                + f"reprice_count={event['reprice_count']} equity={event['equity']}"
            )
    return "\n".join(lines)


def render_equity_curve(equity_curve: List[Dict[str, float]]) -> str:
    lines = ["equity_curve:"]
    if not equity_curve:
        lines.append("  <empty>")
        return "\n".join(lines)
    for point in equity_curve:
        lines.append(
            "  "
            + f"{point['timestamp']} equity={point['equity']:.8f} net_amount={point['net_amount']:.8f}"
        )
    return "\n".join(lines)


def render_order_durations(order_durations: Dict[str, Dict[str, object]]) -> str:
    lines = ["order_durations:"]
    if not order_durations:
        lines.append("  <empty>")
        return "\n".join(lines)
    for order_id, duration in order_durations.items():
        lines.append(
            "  "
            + f"{order_id} terminal_status={duration['terminal_status']} "
            + f"time_to_first_fill_sec={duration['time_to_first_fill_sec']} "
            + f"time_to_terminal_sec={duration['time_to_terminal_sec']}"
        )
    return "\n".join(lines)


def render_report(report: Dict[str, object]) -> str:
    return "\n\n".join(
        [
            render_summary(report["summary"]),
            render_profile_regime_breakdown(report["profile_regime_breakdown"]),
            render_hourly_breakdown(report["hourly_breakdown"]),
            render_equity_curve(report["equity_curve"]),
            render_order_durations(report["order_durations"]),
            render_order_timelines(report["order_timelines"]),
        ]
    )


def _hour_bucket(timestamp: object) -> str:
    if timestamp is None:
        return "unknown"
    dt = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:00 UTC")


def _duration_seconds(start: object, end: object) -> float | None:
    if start is None or end is None:
        return None
    return round(float(end) - float(start), 6)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize AutoBTCTrading execution ledger metrics.")
    parser.add_argument("ledger_path", help="Path to execution_ledger.jsonl")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print summary as JSON")
    args = parser.parse_args()

    report = build_report(load_ledger_entries(args.ledger_path))
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
