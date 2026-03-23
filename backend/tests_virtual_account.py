import asyncio

try:
    from backend.execution.virtual_account import reset_virtual_account_ledger, run_demo_session
except ImportError:
    from execution.virtual_account import reset_virtual_account_ledger, run_demo_session


def test_reset_virtual_account_ledger_seeds_bootstrap_entry(tmp_path):
    ledger_path = tmp_path / "execution_ledger.jsonl"

    entry = reset_virtual_account_ledger(str(ledger_path), initial_balance=25000.0, timestamp=1704067200.0)

    lines = ledger_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert entry["event_type"] == "account_bootstrap"
    assert entry["position"]["equity"] == 25000.0
    assert entry["position"]["cash_balance"] == 25000.0


def test_run_demo_session_generates_non_zero_report(tmp_path):
    ledger_path = tmp_path / "execution_ledger.jsonl"
    output_dir = tmp_path / "reports"

    result = asyncio.run(
        run_demo_session(
            ledger_path=str(ledger_path),
            output_dir=str(output_dir),
            initial_balance=100000.0,
        )
    )

    summary = result["report"]["summary"]
    assert summary["events"] >= 6
    assert summary["accepted_orders"] >= 3
    assert summary["fill_events"] >= 2
    assert summary["canceled_orders"] >= 1
    assert summary["final_equity"] > 100000.0
    assert (output_dir / "latest_execution_report.json").exists()
