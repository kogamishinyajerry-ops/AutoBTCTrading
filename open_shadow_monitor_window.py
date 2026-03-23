import json
import os
import pathlib
import subprocess
import sys


ROOT_DIR = pathlib.Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
REPORT_DIR = BACKEND_DIR / "reports" / "daily"


def _run_step(args: list[str]) -> None:
    subprocess.run(args, cwd=str(ROOT_DIR), check=True)


def main() -> int:
    python_exe = sys.executable
    health_json = REPORT_DIR / "latest_shadow_champion_cluster_health.json"
    readiness_json = REPORT_DIR / "latest_shadow_champion_readiness_report.json"
    readiness_md = REPORT_DIR / "latest_shadow_champion_readiness_report.md"
    monitor_html = REPORT_DIR / "latest_shadow_monitor_window.html"

    _run_step(
        [
            python_exe,
            str(BACKEND_DIR / "execution" / "shadow_champion_cluster_health.py"),
            "--output-path",
            str(health_json),
        ]
    )
    _run_step(
        [
            python_exe,
            str(BACKEND_DIR / "execution" / "champion_readiness_report.py"),
            "--health-path",
            str(health_json),
            "--ledger-path",
            str(REPORT_DIR / "shadow_execution_ledger.jsonl"),
            "--output-json",
            str(readiness_json),
            "--output-md",
            str(readiness_md),
            "--registry-path",
            str(BACKEND_DIR / "model_registry" / "shadow_champion_readiness_registry.jsonl"),
        ]
    )
    _run_step(
        [
            python_exe,
            str(BACKEND_DIR / "execution" / "shadow_ops_dashboard.py"),
            "--output-dir",
            str(REPORT_DIR),
        ]
    )
    _run_step(
        [
            python_exe,
            str(BACKEND_DIR / "execution" / "shadow_monitor_deck.py"),
            "--output-path",
            str(monitor_html),
        ]
    )

    os.startfile(str(monitor_html))
    print(
        json.dumps(
            {
                "status": "ok",
                "opened": str(monitor_html),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
