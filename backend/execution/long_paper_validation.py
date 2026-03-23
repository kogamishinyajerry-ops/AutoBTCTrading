import argparse
import asyncio
import json
import os
import pathlib
import sys
import tempfile
from typing import List

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.daily_report_job import generate_daily_report
    from backend.execution.ledger_replay import load_ledger_entries
    from backend.execution.ledger_report import build_report
    from backend.execution.regime_policy import RegimeSwitchController
    from backend.execution.virtual_account import get_candidate_replay_scenario, run_replay_session
except ImportError:
    from execution.daily_report_job import generate_daily_report
    from execution.ledger_replay import load_ledger_entries
    from execution.ledger_report import build_report
    from execution.regime_policy import RegimeSwitchController
    from execution.virtual_account import get_candidate_replay_scenario, run_replay_session


def _default_regime_cycle() -> List[str]:
    return ["baseline", "trending_breakout", "range_reversion", "choppy_reversal"]


def plan_regime_schedule(
    *,
    regimes: List[str],
    cycles: int,
    stabilize_regimes: bool,
    regime_confirm_cycles: int,
    regime_cooldown_sec: float,
    cycle_interval_sec: float,
) -> dict:
    requested = [regimes[index % len(regimes)] for index in range(cycles)]
    if not stabilize_regimes:
        effective = list(requested)
        return {
            "requested": requested,
            "effective": effective,
            "requested_switches": _count_switches(requested),
            "effective_switches": _count_switches(effective),
            "suppressed_switches": 0,
        }

    controller = RegimeSwitchController(
        initial_regime=requested[0] if requested else "baseline",
        cooldown_sec=regime_cooldown_sec,
        confirm_ticks=regime_confirm_cycles,
    )
    effective: List[str] = []
    suppressed_switches = 0
    for index, candidate in enumerate(requested):
        now_ts = float(index) * float(cycle_interval_sec)
        transition = controller.update(candidate, now_ts=now_ts)
        active_regime = transition.active_regime
        effective.append(active_regime)
        if candidate != active_regime:
            suppressed_switches += 1

    return {
        "requested": requested,
        "effective": effective,
        "requested_switches": _count_switches(requested),
        "effective_switches": _count_switches(effective),
        "suppressed_switches": suppressed_switches,
    }


def _count_switches(regimes: List[str]) -> int:
    if not regimes:
        return 0
    switches = 0
    previous = regimes[0]
    for regime in regimes[1:]:
        if regime != previous:
            switches += 1
        previous = regime
    return switches


async def run_long_paper_validation(
    *,
    ledger_path: str,
    output_dir: str | None,
    cycles: int,
    regimes: List[str],
    initial_balance: float,
    deployment_profile: str,
    stabilize_regimes: bool = False,
    regime_confirm_cycles: int = 1,
    regime_cooldown_sec: float = 0.0,
    cycle_interval_sec: float = 60.0,
    replay_grid_report_path: str | None = None,
    candidate: dict | None = None,
) -> dict:
    all_entries = []
    replay_recommendations = _load_replay_recommendations(replay_grid_report_path)
    schedule = plan_regime_schedule(
        regimes=regimes,
        cycles=cycles,
        stabilize_regimes=stabilize_regimes,
        regime_confirm_cycles=regime_confirm_cycles,
        regime_cooldown_sec=regime_cooldown_sec,
        cycle_interval_sec=cycle_interval_sec,
    )
    effective_regimes = schedule["effective"]
    requested_regimes = schedule["requested"]

    for index, regime in enumerate(effective_regimes):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_ledger_path = str(pathlib.Path(temp_dir) / f"{regime}_{index}.jsonl")
            params = _lookup_replay_recommendation(
                replay_recommendations,
                deployment_profile=deployment_profile,
                regime=regime,
            ) or {
                "fill_ratio_per_tick": 0.3,
                "order_timeout_sec": 0.05 if deployment_profile == "conservative" else 0.01,
                "max_reprice_attempts": 1,
            }
            result = await run_replay_session(
                ledger_path=temp_ledger_path,
                output_dir=None,
                initial_balance=initial_balance,
                scenario=get_candidate_replay_scenario(regime, candidate=candidate),
                fill_ratio_per_tick=float(params["fill_ratio_per_tick"]),
                order_timeout_sec=float(params["order_timeout_sec"]),
                max_reprice_attempts=int(params["max_reprice_attempts"]),
            )
            for entry in load_ledger_entries(temp_ledger_path):
                if entry.get("event_type") == "account_bootstrap":
                    continue
                entry["deployment_profile"] = deployment_profile
                entry["execution_regime"] = regime
                payload = entry.get("payload") or {}
                payload["deployment_profile"] = deployment_profile
                payload["execution_regime"] = regime
                payload["execution_context"] = {
                    "deployment_profile": deployment_profile,
                    "execution_regime": regime,
                    "fill_ratio_per_tick": result["replay_parameters"]["fill_ratio_per_tick"],
                    "order_timeout_sec": result["replay_parameters"]["order_timeout_sec"],
                    "max_reprice_attempts": result["replay_parameters"]["max_reprice_attempts"],
                }
                if candidate:
                    payload["candidate_context"] = _build_candidate_context(candidate)
                entry["payload"] = payload
                entry["fill_ratio_per_tick"] = result["replay_parameters"]["fill_ratio_per_tick"]
                entry["order_timeout_sec"] = result["replay_parameters"]["order_timeout_sec"]
                entry["max_reprice_attempts"] = result["replay_parameters"]["max_reprice_attempts"]
                if candidate:
                    entry["candidate_id"] = candidate.get("candidate_id")
                    entry["candidate_strategy_type"] = (candidate.get("parameters") or {}).get(
                        "strategy_type",
                        candidate.get("best_strategy"),
                    )
                all_entries.append(entry)

    ledger_file = pathlib.Path(ledger_path)
    ledger_file.parent.mkdir(parents=True, exist_ok=True)
    ledger_file.write_text("".join(json.dumps(entry) + "\n" for entry in all_entries), encoding="utf-8")

    report = build_report(all_entries)
    result = {
        "ledger_path": str(ledger_file),
        "cycles": cycles,
        "regimes": regimes,
        "deployment_profile": deployment_profile,
        "candidate_context": _build_candidate_context(candidate) if candidate else {},
        "regime_schedule": {
            "requested": requested_regimes,
            "effective": effective_regimes,
            "requested_switches": schedule["requested_switches"],
            "effective_switches": schedule["effective_switches"],
            "suppressed_switches": schedule["suppressed_switches"],
            "stabilize_regimes": stabilize_regimes,
            "regime_confirm_cycles": regime_confirm_cycles,
            "regime_cooldown_sec": regime_cooldown_sec,
            "cycle_interval_sec": cycle_interval_sec,
            "replay_grid_report_path": replay_grid_report_path,
        },
        "report": report,
    }
    if output_dir:
        result["daily_report"] = generate_daily_report(str(ledger_file), output_dir)
    return result


def _build_candidate_context(candidate: dict | None) -> dict:
    if not candidate:
        return {}
    parameters = dict(candidate.get("parameters") or {})
    return {
        "candidate_id": candidate.get("candidate_id"),
        "best_strategy": candidate.get("best_strategy"),
        "strategy_type": parameters.get("strategy_type", candidate.get("best_strategy")),
        "source": candidate.get("source"),
        "parameters": parameters,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a long-duration paper validation by cycling replay regimes.")
    parser.add_argument("--ledger-path", required=True, help="Output ledger path for the long validation run")
    parser.add_argument("--output-dir", default=None, help="Optional directory for daily report artifacts")
    parser.add_argument("--cycles", type=int, default=12, help="Number of replay cycles to run")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=_default_regime_cycle(),
        help="Regime sequence to cycle through during validation",
    )
    parser.add_argument("--initial-balance", type=float, default=100000.0, help="Initial balance per cycle")
    parser.add_argument(
        "--deployment-profile",
        default="conservative",
        choices=["aggressive", "conservative"],
        help="Execution profile to stamp into the validation run",
    )
    parser.add_argument(
        "--stabilize-regimes",
        action="store_true",
        help="Apply cooldown and confirmation gates to the requested regime cycle before replay.",
    )
    parser.add_argument(
        "--regime-confirm-cycles",
        type=int,
        default=1,
        help="How many consecutive cycles a new regime must persist before the validation schedule switches.",
    )
    parser.add_argument(
        "--regime-cooldown-sec",
        type=float,
        default=0.0,
        help="Minimum cooldown between effective regime switches in the validation schedule.",
    )
    parser.add_argument(
        "--cycle-interval-sec",
        type=float,
        default=60.0,
        help="Synthetic elapsed time between replay cycles when evaluating regime cooldown.",
    )
    parser.add_argument(
        "--replay-grid-report-path",
        default=os.path.join(ROOT_DIR, "backend", "reports", "daily", "latest_replay_grid_report.json"),
        help="Replay grid report used to pull per-regime execution parameters for validation.",
    )
    args = parser.parse_args()

    result = asyncio.run(
        run_long_paper_validation(
            ledger_path=args.ledger_path,
            output_dir=args.output_dir,
            cycles=args.cycles,
            regimes=args.regimes,
            initial_balance=args.initial_balance,
            deployment_profile=args.deployment_profile,
            stabilize_regimes=args.stabilize_regimes,
            regime_confirm_cycles=args.regime_confirm_cycles,
            regime_cooldown_sec=args.regime_cooldown_sec,
            cycle_interval_sec=args.cycle_interval_sec,
            replay_grid_report_path=args.replay_grid_report_path,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _load_replay_recommendations(replay_grid_report_path: str | None) -> dict:
    if not replay_grid_report_path or not os.path.exists(replay_grid_report_path):
        return {}
    try:
        with open(replay_grid_report_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _lookup_replay_recommendation(
    payload: dict,
    *,
    deployment_profile: str,
    regime: str,
) -> dict | None:
    recommendations = payload.get("recommendations") or {}
    for item in recommendations.get(deployment_profile, []):
        if item.get("regime") == regime:
            return item.get("recommended_parameters") or {}
    return None


if __name__ == "__main__":
    raise SystemExit(main())
