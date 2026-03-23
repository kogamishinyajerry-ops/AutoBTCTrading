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
    from backend.execution.long_paper_validation import run_long_paper_validation
except ImportError:
    from execution.long_paper_validation import run_long_paper_validation

def build_candidate_validation_plan(
    candidate: Dict[str, object],
    *,
    base_cycles: int,
    fallback_regimes: List[str],
) -> Dict[str, object]:
    parameters = dict(candidate.get("parameters") or {})
    strategy_type = parameters.get("strategy_type", candidate.get("best_strategy", "ema_cross"))
    if strategy_type == "vwap_reversion":
        regimes = ["baseline", "range_reversion", "baseline", "trending_breakout"]
        preferred = ["baseline", "range_reversion"]
        cycles = max(base_cycles, 12)
    elif strategy_type == "bollinger_reversion":
        regimes = ["range_reversion", "baseline", "range_reversion", "choppy_reversal"]
        preferred = ["range_reversion", "baseline"]
        cycles = max(base_cycles, 12)
    elif strategy_type == "donchian_breakout":
        regimes = ["trending_breakout", "trending_breakout", "baseline", "range_reversion"]
        preferred = ["trending_breakout"]
        cycles = max(base_cycles, 10)
    elif strategy_type == "macd":
        regimes = ["trending_breakout", "baseline", "choppy_reversal", "baseline"]
        preferred = ["trending_breakout", "baseline"]
        cycles = max(base_cycles, 10)
    else:
        regimes = list(fallback_regimes)
        preferred = ["baseline", "trending_breakout"]
        cycles = base_cycles
    return {
        "strategy_type": strategy_type,
        "regimes": regimes,
        "cycles": cycles,
        "preferred_regimes": preferred,
    }


def load_candidate_registry(path: str) -> List[Dict[str, object]]:
    registry_path = pathlib.Path(path)
    if not registry_path.exists():
        return []
    rows: List[Dict[str, object]] = []
    for line in registry_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def load_validation_registry(path: str) -> List[Dict[str, object]]:
    registry_path = pathlib.Path(path)
    if not registry_path.exists():
        return []
    rows: List[Dict[str, object]] = []
    for line in registry_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def select_candidate(candidates: List[Dict[str, object]], candidate_id: str | None = None) -> Dict[str, object] | None:
    challenger_rows = [row for row in candidates if row.get("status") == "challenger"]
    if candidate_id:
        for row in challenger_rows:
            if row.get("candidate_id") == candidate_id:
                return row
        return None
    if not challenger_rows:
        return None
    return challenger_rows[-1]


def select_candidates(
    candidates: List[Dict[str, object]],
    *,
    candidate_id: str | None = None,
    latest_n: int = 1,
    only_unvalidated: bool = False,
    validation_rows: List[Dict[str, object]] | None = None,
) -> List[Dict[str, object]]:
    if candidate_id:
        selected = select_candidate(candidates, candidate_id=candidate_id)
        return [selected] if selected else []

    challenger_rows = [row for row in candidates if row.get("status") == "challenger"]
    if only_unvalidated:
        validated_ids = {row.get("candidate_id") for row in (validation_rows or [])}
        challenger_rows = [row for row in challenger_rows if row.get("candidate_id") not in validated_ids]
    if latest_n > 0:
        challenger_rows = challenger_rows[-latest_n:]
    return challenger_rows


def evaluate_validation_result(
    validation_result: Dict[str, object],
    *,
    deployment_profile: str,
    initial_balance: float,
    max_cancel_rate: float,
    max_reprice_events: int,
    strategy_backtest: Dict[str, object] | None = None,
    validation_plan: Dict[str, object] | None = None,
) -> Dict[str, object]:
    report = validation_result.get("report") or {}
    summary = report.get("summary") or {}
    profile_prefix = f"{deployment_profile}|"
    baseline = (report.get("profile_regime_breakdown") or {}).get(f"{profile_prefix}baseline") or {}
    family_summary = build_family_validation_summary(
        report,
        validation_plan or {},
        deployment_profile=deployment_profile,
    )

    global_checks = {
        "equity_floor_pass": float(summary.get("final_equity", 0.0)) >= float(initial_balance),
        "cancel_rate_pass": float(summary.get("cancel_rate", 1.0)) <= float(max_cancel_rate),
        "reprice_pass": int(summary.get("reprice_events", 999999)) <= int(max_reprice_events),
        "flat_close_pass": abs(float(summary.get("final_net_amount", 999999.0))) <= 1e-9,
        "baseline_zero_reprice_pass": int(baseline.get("reprice_events", 999999)) == 0,
    }
    family_fit_checks = {
        "baseline_zero_reprice_pass": global_checks["baseline_zero_reprice_pass"],
        "cancel_rate_pass": global_checks["cancel_rate_pass"],
        "reprice_pass": global_checks["reprice_pass"],
        "flat_close_pass": global_checks["flat_close_pass"],
    }
    if family_summary:
        preferred_equity_pass = float(family_summary.get("preferred_final_equity", 0.0)) >= float(initial_balance)
        global_checks["preferred_regime_equity_pass"] = preferred_equity_pass
        family_fit_checks["preferred_regime_equity_pass"] = preferred_equity_pass
    if strategy_backtest:
        strategy_return_pass = float(strategy_backtest.get("total_return_pct", -999999.0)) >= 0.0
        strategy_sharpe_pass = float(strategy_backtest.get("sharpe_ratio", -999999.0)) > 0.0
        global_checks["strategy_return_pass"] = strategy_return_pass
        global_checks["strategy_sharpe_pass"] = strategy_sharpe_pass
        family_fit_checks["strategy_return_pass"] = strategy_return_pass
        family_fit_checks["strategy_sharpe_pass"] = strategy_sharpe_pass

    global_status = "passed" if all(global_checks.values()) else "failed"
    family_fit_status = "passed" if all(family_fit_checks.values()) else "failed"
    status = global_status
    return {
        "status": status,
        "global_status": global_status,
        "family_fit_status": family_fit_status,
        "checks": global_checks,
        "family_fit_checks": family_fit_checks,
        "summary": {
            "final_equity": summary.get("final_equity"),
            "cancel_rate": summary.get("cancel_rate"),
            "reprice_events": summary.get("reprice_events"),
            "final_net_amount": summary.get("final_net_amount"),
        },
        "baseline_summary": {
            "fill_rate": baseline.get("fill_rate"),
            "cancel_rate": baseline.get("cancel_rate"),
            "reprice_events": baseline.get("reprice_events"),
            "max_reprice_count": baseline.get("max_reprice_count"),
            "final_equity": baseline.get("final_equity"),
        },
        "validation_plan": validation_plan or {},
        "family_summary": family_summary,
        "strategy_backtest": strategy_backtest or {},
    }


def build_family_validation_summary(
    report: Dict[str, object],
    validation_plan: Dict[str, object],
    *,
    deployment_profile: str,
) -> Dict[str, object]:
    if not validation_plan:
        return {}
    breakdown = report.get("profile_regime_breakdown") or {}
    preferred_regimes = validation_plan.get("preferred_regimes") or []
    if not preferred_regimes:
        return {}
    preferred_pairs = [
        (regime, breakdown.get(f"{deployment_profile}|{regime}") or {})
        for regime in preferred_regimes
    ]
    preferred_pairs = [(regime, row) for regime, row in preferred_pairs if row]
    preferred_rows = [row for _, row in preferred_pairs]
    if not preferred_rows:
        return {}
    best_regime, best_row = max(
        preferred_pairs,
        key=lambda item: float(item[1].get("final_equity", 0.0)),
    )
    return {
        "preferred_regimes": preferred_regimes,
        "best_preferred_regime": best_regime,
        "preferred_final_equity": float(best_row.get("final_equity", 0.0)),
        "preferred_fill_rate": float(best_row.get("fill_rate", 0.0)),
        "preferred_cancel_rate": float(best_row.get("cancel_rate", 1.0)),
        "preferred_reprice_events": int(best_row.get("reprice_events", 999999)),
        "preferred_regime_count": len(preferred_rows),
    }


def run_candidate_backtest(candidate: Dict[str, object]) -> Dict[str, object]:
    try:
        import pandas as pd
        from research.ai_trainer import AIOptimizer
        from research.backtester import VectorizedBacktester
    except ImportError:
        return {}

    ai = AIOptimizer()
    bt = VectorizedBacktester()
    df = ai.load_real_data()
    if df is not None and len(df) > 500 and hasattr(df, "copy") and hasattr(df, "columns"):
        clean_df = df.copy()
        for col in ["open", "high", "low", "close", "volume"]:
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
        clean_df = clean_df.dropna(subset=["open", "high", "low", "close"])
        clean_df = clean_df[
            (clean_df["open"] > 0)
            & (clean_df["high"] > 0)
            & (clean_df["low"] > 0)
            & (clean_df["close"] > 0)
        ]
        bt.df = clean_df
    else:
        bt.load_mock_data(size=100000)

    params = dict(candidate.get("parameters") or {})
    strategy_type = params.pop("strategy_type", candidate.get("best_strategy", "ema_cross"))
    portfolio = bt.run_strategy(df=bt.df, strategy_type=strategy_type, **params)
    stats = portfolio.stats()
    return {
        "strategy_type": strategy_type,
        "total_return_pct": float(stats.get("Total Return [%]", 0.0)),
        "sharpe_ratio": float(stats.get("Sharpe Ratio", 0.0)),
        "max_drawdown_pct": float(stats.get("Max Drawdown [%]", 0.0)),
        "total_trades": int(stats.get("Total Trades", 0)),
    }


def append_validation_registry(path: str, row: Dict[str, object]) -> None:
    registry_path = pathlib.Path(path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


async def validate_candidate(
    *,
    candidate: Dict[str, object],
    output_dir: str,
    deployment_profile: str,
    regimes: List[str],
    cycles: int,
    initial_balance: float,
    replay_grid_report_path: str,
    validation_registry_path: str,
    max_cancel_rate: float,
    max_reprice_events: int,
) -> Dict[str, object]:
    out_dir = pathlib.Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_id = str(candidate["candidate_id"])
    ledger_path = out_dir / f"challenger_validation_{candidate_id}.jsonl"
    validation_plan = build_candidate_validation_plan(
        candidate,
        base_cycles=cycles,
        fallback_regimes=regimes,
    )

    validation_result = await run_long_paper_validation(
        ledger_path=str(ledger_path),
        output_dir=str(out_dir),
        cycles=int(validation_plan["cycles"]),
        regimes=list(validation_plan["regimes"]),
        initial_balance=initial_balance,
        deployment_profile=deployment_profile,
        replay_grid_report_path=replay_grid_report_path,
        candidate=candidate,
    )
    strategy_backtest = run_candidate_backtest(candidate)
    evaluation = evaluate_validation_result(
        validation_result,
        deployment_profile=deployment_profile,
        initial_balance=initial_balance,
        max_cancel_rate=max_cancel_rate,
        max_reprice_events=max_reprice_events,
        strategy_backtest=strategy_backtest,
        validation_plan=validation_plan,
    )
    row = {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "candidate_id": candidate_id,
        "candidate_status": candidate.get("status"),
        "deployment_profile": deployment_profile,
        "regimes": list(validation_plan["regimes"]),
        "cycles": int(validation_plan["cycles"]),
        "ledger_path": str(ledger_path),
        "daily_report_path": str(pathlib.Path(output_dir) / "latest_execution_report.json"),
        "replay_grid_report_path": replay_grid_report_path,
        "candidate_context": {
            "candidate_id": candidate_id,
            "best_strategy": candidate.get("best_strategy"),
            "parameters": dict(candidate.get("parameters") or {}),
        },
        "validation_plan": validation_plan,
        "validation": evaluation,
    }
    append_validation_registry(validation_registry_path, row)
    return row


async def validate_candidates_batch(
    *,
    candidates: List[Dict[str, object]],
    output_dir: str,
    deployment_profile: str,
    regimes: List[str],
    cycles: int,
    initial_balance: float,
    replay_grid_report_path: str,
    validation_registry_path: str,
    max_cancel_rate: float,
    max_reprice_events: int,
) -> List[Dict[str, object]]:
    rows = []
    for candidate in candidates:
        row = await validate_candidate(
            candidate=candidate,
            output_dir=output_dir,
            deployment_profile=deployment_profile,
            regimes=regimes,
            cycles=cycles,
            initial_balance=initial_balance,
            replay_grid_report_path=replay_grid_report_path,
            validation_registry_path=validation_registry_path,
            max_cancel_rate=max_cancel_rate,
            max_reprice_events=max_reprice_events,
        )
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate challenger candidates through long paper validation before any promotion.")
    parser.add_argument(
        "--candidate-registry-path",
        default=str(ROOT_DIR / "backend" / "model_registry" / "challenger_candidates.jsonl"),
        help="Path to challenger candidate registry JSONL",
    )
    parser.add_argument(
        "--validation-registry-path",
        default=str(ROOT_DIR / "backend" / "model_registry" / "challenger_validations.jsonl"),
        help="Path to challenger validation registry JSONL",
    )
    parser.add_argument("--candidate-id", default=None, help="Optional candidate id to validate; defaults to latest challenger")
    parser.add_argument("--latest-n", type=int, default=1, help="Validate the latest N challenger candidates when candidate-id is not provided")
    parser.add_argument("--only-unvalidated", action="store_true", help="Only validate challengers not already present in the validation registry")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "backend" / "reports" / "daily"),
        help="Directory for validation ledger and report artifacts",
    )
    parser.add_argument(
        "--deployment-profile",
        default="conservative",
        choices=["aggressive", "conservative"],
        help="Execution profile used during challenger validation",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["baseline", "trending_breakout", "range_reversion", "choppy_reversal"],
        help="Regime sequence used during validation replay",
    )
    parser.add_argument("--cycles", type=int, default=8, help="Number of replay cycles for validation")
    parser.add_argument("--initial-balance", type=float, default=100000.0, help="Initial balance per validation run")
    parser.add_argument(
        "--replay-grid-report-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "latest_replay_grid_report.json"),
        help="Replay grid report used for per-regime execution parameters",
    )
    parser.add_argument("--max-cancel-rate", type=float, default=0.25, help="Maximum acceptable cancel rate")
    parser.add_argument("--max-reprice-events", type=int, default=0, help="Maximum acceptable total reprice events")
    args = parser.parse_args()

    candidates = load_candidate_registry(args.candidate_registry_path)
    validation_rows = load_validation_registry(args.validation_registry_path) if args.only_unvalidated else []
    selected = select_candidates(
        candidates,
        candidate_id=args.candidate_id,
        latest_n=args.latest_n,
        only_unvalidated=args.only_unvalidated,
        validation_rows=validation_rows,
    )
    if not selected:
        raise SystemExit("No challenger candidate available for validation.")

    rows = asyncio.run(
        validate_candidates_batch(
            candidates=selected,
            output_dir=args.output_dir,
            deployment_profile=args.deployment_profile,
            regimes=args.regimes,
            cycles=args.cycles,
            initial_balance=args.initial_balance,
            replay_grid_report_path=args.replay_grid_report_path,
            validation_registry_path=args.validation_registry_path,
            max_cancel_rate=args.max_cancel_rate,
            max_reprice_events=args.max_reprice_events,
        )
    )
    print(json.dumps(rows, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
