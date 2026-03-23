import argparse
import json
import pathlib
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from backend.execution.virtual_account import reset_virtual_account_ledger
except ImportError:
    from execution.virtual_account import reset_virtual_account_ledger


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset the paper-trading ledger with a virtual account balance.")
    parser.add_argument(
        "--ledger-path",
        default=str(ROOT_DIR / "backend" / "execution_ledger.jsonl"),
        help="Path to execution_ledger.jsonl",
    )
    parser.add_argument(
        "--initial-balance",
        type=float,
        default=100000.0,
        help="Initial virtual account balance in USDT",
    )
    args = parser.parse_args()

    entry = reset_virtual_account_ledger(
        args.ledger_path,
        initial_balance=args.initial_balance,
    )
    print(json.dumps(entry, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
