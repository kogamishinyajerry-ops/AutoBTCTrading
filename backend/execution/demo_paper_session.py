import argparse
import asyncio
import json
import pathlib
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.virtual_account import run_replay_session
except ImportError:
    from execution.virtual_account import run_replay_session


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a replay-driven paper-trading session against a virtual account ledger.")
    parser.add_argument(
        "--ledger-path",
        default=str(ROOT_DIR / "backend" / "execution_ledger.jsonl"),
        help="Path to execution_ledger.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "backend" / "reports" / "daily"),
        help="Directory for generated daily reports",
    )
    parser.add_argument(
        "--initial-balance",
        type=float,
        default=100000.0,
        help="Initial virtual account balance in USDT",
    )
    parser.add_argument(
        "--fill-ratio-per-tick",
        type=float,
        default=0.3,
        help="Fraction of top-of-book liquidity filled on each replay tick",
    )
    parser.add_argument(
        "--order-timeout-sec",
        type=float,
        default=0.01,
        help="Timeout threshold before replay forces reprice or cancel logic",
    )
    parser.add_argument(
        "--max-reprice-attempts",
        type=int,
        default=1,
        help="Maximum timeout-driven reprices before replay forces a cancel",
    )
    args = parser.parse_args()

    result = asyncio.run(
        run_replay_session(
            ledger_path=args.ledger_path,
            output_dir=args.output_dir,
            initial_balance=args.initial_balance,
            fill_ratio_per_tick=args.fill_ratio_per_tick,
            order_timeout_sec=args.order_timeout_sec,
            max_reprice_attempts=args.max_reprice_attempts,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
