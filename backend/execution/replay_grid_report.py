import argparse
import asyncio
import json
import pathlib
import sys
from datetime import datetime, timezone
from typing import Dict, List

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.virtual_account import build_replay_regimes, run_replay_parameter_grid
except ImportError:
    from execution.virtual_account import build_replay_regimes, run_replay_parameter_grid


def _timestamp_label(now: datetime) -> str:
    return now.strftime("%Y%m%d_%H%M%S")


def _default_parameter_grid() -> List[Dict[str, object]]:
    return [
        {"fill_ratio_per_tick": 0.2, "order_timeout_sec": 0.05, "max_reprice_attempts": 0},
        {"fill_ratio_per_tick": 0.3, "order_timeout_sec": 0.08, "max_reprice_attempts": 0},
        {"fill_ratio_per_tick": 0.2, "order_timeout_sec": 0.01, "max_reprice_attempts": 1},
        {"fill_ratio_per_tick": 0.3, "order_timeout_sec": 0.01, "max_reprice_attempts": 1},
        {"fill_ratio_per_tick": 0.5, "order_timeout_sec": 0.01, "max_reprice_attempts": 1},
        {"fill_ratio_per_tick": 0.3, "order_timeout_sec": 0.05, "max_reprice_attempts": 1},
        {"fill_ratio_per_tick": 0.3, "order_timeout_sec": 0.01, "max_reprice_attempts": 2},
    ]


def build_regime_recommendations(rows: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    def aggressive_score(row: Dict[str, object]) -> tuple:
        return (
            row["return_usd"],
            row["fill_rate"],
            -row["cancel_rate"],
            -row["reprice_events"],
            -row["max_reprice_attempts"],
        )

    def conservative_score(row: Dict[str, object]) -> tuple:
        if row["regime"] == "baseline":
            return (
                -row["reprice_events"],
                -row["cancel_rate"],
                -row["max_reprice_attempts"],
                row["order_timeout_sec"],
                row["fill_rate"],
                row["return_usd"],
                -row["fill_ratio_per_tick"],
            )
        return (
            -row["cancel_rate"],
            -row["reprice_events"],
            row["fill_rate"],
            row["return_usd"],
            row["order_timeout_sec"],
            -row["max_reprice_attempts"],
        )

    scoring_policies = {
        "aggressive": aggressive_score,
        "conservative": conservative_score,
    }

    recommendations: Dict[str, List[Dict[str, object]]] = {}
    for policy_name, score_fn in scoring_policies.items():
        policy_rows: List[Dict[str, object]] = []
        for regime in sorted({row["regime"] for row in rows}):
            candidates = [row for row in rows if row["regime"] == regime]
            best = max(candidates, key=score_fn)
            policy_rows.append(
                {
                    "regime": regime,
                    "recommended_parameters": {
                        "fill_ratio_per_tick": best["fill_ratio_per_tick"],
                        "order_timeout_sec": best["order_timeout_sec"],
                        "max_reprice_attempts": best["max_reprice_attempts"],
                    },
                    "expected_metrics": {
                        "return_usd": best["return_usd"],
                        "fill_rate": best["fill_rate"],
                        "cancel_rate": best["cancel_rate"],
                        "reprice_events": best["reprice_events"],
                    },
                }
            )
        recommendations[policy_name] = policy_rows
    return recommendations


def _markdown_table(
    rows: List[Dict[str, object]],
    recommendations: Dict[str, List[Dict[str, object]]],
    generated_at: datetime,
    regimes: List[str],
) -> str:
    lines = [
        "# AutoBTCTrading Replay Grid Report",
        "",
        f"- Generated At: {generated_at.isoformat()}",
        f"- Regimes: {', '.join(regimes)}",
        "",
        "## Regime Recommendations",
        "",
    ]
    for policy_name, policy_rows in recommendations.items():
        lines.append(f"### {policy_name.title()}")
        lines.append("")
        for item in policy_rows:
            params = item["recommended_parameters"]
            metrics = item["expected_metrics"]
            lines.append(
                f"- {item['regime']}: fill_ratio={params['fill_ratio_per_tick']:.2f}, "
                f"timeout={params['order_timeout_sec']:.2f}, reprices={params['max_reprice_attempts']} "
                f"=> return={metrics['return_usd']:.8f}, fill_rate={metrics['fill_rate']:.4f}, "
                f"cancel_rate={metrics['cancel_rate']:.4f}, reprice_events={metrics['reprice_events']}"
            )
        lines.append("")

    lines.extend(
        [
            "## Raw Grid",
            "",
            "| Regime | Fill Ratio | Timeout Sec | Reprices Max | Return USD | Fill Rate | Cancel Rate | Reprice Events |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['regime']} | {row['fill_ratio_per_tick']:.2f} | {row['order_timeout_sec']:.2f} | "
            f"{row['max_reprice_attempts']} | {row['return_usd']:.8f} | {row['fill_rate']:.4f} | "
            f"{row['cancel_rate']:.4f} | {row['reprice_events']} |"
        )
    return "\n".join(lines) + "\n"


async def _run(regimes: List[str], initial_balance: float) -> Dict[str, object]:
    rows = await run_replay_parameter_grid(
        regimes=regimes,
        parameter_grid=_default_parameter_grid(),
        initial_balance=initial_balance,
    )
    recommendations = build_regime_recommendations(rows)
    return {"rows": rows, "recommendations": recommendations}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a replay parameter grid across one or more replay regimes.")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "backend" / "reports" / "daily"),
        help="Directory to write the replay grid JSON and Markdown reports into",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["baseline", "trending_breakout", "choppy_reversal", "range_reversion"],
        help="Replay regimes to include in the grid report",
    )
    parser.add_argument(
        "--initial-balance",
        type=float,
        default=100000.0,
        help="Initial virtual account balance in USDT",
    )
    args = parser.parse_args()

    available_regimes = build_replay_regimes().keys()
    invalid = [regime for regime in args.regimes if regime not in available_regimes]
    if invalid:
        raise SystemExit(f"Unknown replay regimes: {', '.join(invalid)}")

    generated_at = datetime.now(timezone.utc)
    payload = asyncio.run(_run(args.regimes, args.initial_balance))

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp_label(generated_at)
    json_path = out_dir / f"replay_grid_report_{stamp}.json"
    md_path = out_dir / f"replay_grid_report_{stamp}.md"
    latest_json_path = out_dir / "latest_replay_grid_report.json"
    latest_md_path = out_dir / "latest_replay_grid_report.md"

    json_payload = {
        "generated_at": generated_at.isoformat(),
        "regimes": args.regimes,
        "rows": payload["rows"],
        "recommendations": payload["recommendations"],
    }
    markdown_payload = _markdown_table(payload["rows"], payload["recommendations"], generated_at, args.regimes)

    json_path.write_text(json.dumps(json_payload, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(markdown_payload, encoding="utf-8")
    latest_json_path.write_text(json.dumps(json_payload, indent=2, sort_keys=True), encoding="utf-8")
    latest_md_path.write_text(markdown_payload, encoding="utf-8")

    print(
        json.dumps(
            {
                "json_path": str(json_path),
                "md_path": str(md_path),
                "latest_json_path": str(latest_json_path),
                "latest_md_path": str(latest_md_path),
                "rows": len(payload["rows"]),
                "regimes": args.regimes,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
