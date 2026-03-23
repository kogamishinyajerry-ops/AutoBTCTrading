import json
import pathlib
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.challenger_validation import (
        build_candidate_validation_plan,
        evaluate_validation_result,
        select_candidates,
    )
except ImportError:
    from execution.challenger_validation import (
        build_candidate_validation_plan,
        evaluate_validation_result,
        select_candidates,
    )


def main() -> int:
    plan = build_candidate_validation_plan(
        {
            "best_strategy": "vwap_reversion",
            "parameters": {"strategy_type": "vwap_reversion", "vwap_threshold": 0.003},
        },
        base_cycles=8,
        fallback_regimes=["baseline", "trending_breakout"],
    )
    assert plan["cycles"] == 12
    assert plan["preferred_regimes"] == ["baseline", "range_reversion"]

    result = evaluate_validation_result(
        {
            "report": {
                "summary": {
                    "final_equity": 99999.0,
                    "cancel_rate": 0.0,
                    "reprice_events": 0,
                    "final_net_amount": 0.0,
                },
                "profile_regime_breakdown": {
                    "conservative|baseline": {
                        "fill_rate": 0.5,
                        "cancel_rate": 0.0,
                        "reprice_events": 0,
                        "max_reprice_count": 0,
                        "final_equity": 100001.0,
                    },
                    "conservative|range_reversion": {
                        "fill_rate": 0.6,
                        "cancel_rate": 0.0,
                        "reprice_events": 0,
                        "max_reprice_count": 0,
                        "final_equity": 100002.0,
                    },
                },
            }
        },
        deployment_profile="conservative",
        initial_balance=100000.0,
        max_cancel_rate=0.25,
        max_reprice_events=0,
        strategy_backtest={"total_return_pct": 1.0, "sharpe_ratio": 1.2},
        validation_plan=plan,
    )
    assert result["global_status"] == "failed"
    assert result["family_fit_status"] == "passed"
    assert result["family_summary"]["best_preferred_regime"] == "range_reversion"

    rows = select_candidates(
        [
            {"candidate_id": "a", "status": "challenger"},
            {"candidate_id": "b", "status": "challenger"},
            {"candidate_id": "c", "status": "promoted"},
        ],
        latest_n=5,
        only_unvalidated=True,
        validation_rows=[{"candidate_id": "a"}],
    )
    assert [row["candidate_id"] for row in rows] == ["b"]

    print(json.dumps({"status": "ok", "global_status": result["global_status"], "family_fit_status": result["family_fit_status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
