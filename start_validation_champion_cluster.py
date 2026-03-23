import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import argparse


ROOT_DIR = pathlib.Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
LOG_DIR = BACKEND_DIR / "logs"
REPORT_DIR = BACKEND_DIR / "reports" / "daily"
PID_FILE = BACKEND_DIR / "run" / "validation_champion_cluster_pids.json"
SERVICE_NAMES = ["service_ingestion.py", "service_storage.py", "service_executor.py", "service_brain.py"]


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def require_redis() -> None:
    if not is_port_in_use(6379):
        raise SystemExit("Redis is not available on 127.0.0.1:6379")


def build_env() -> dict:
    env = os.environ.copy()
    env["REDIS_URL"] = "redis://localhost:6379/0"
    env["EXECUTION_MODE"] = "paper"
    env["LIVE_TRADING_ENABLED"] = "false"
    env["MIN_ORDER_NOTIONAL_USD"] = "10"
    env["MIN_ORDER_AMOUNT_BTC"] = "0.0001"
    env["DEPLOYMENT_PROFILE"] = "conservative"
    env["EXECUTION_REGIME"] = "baseline"
    env["REPLAY_GRID_REPORT_PATH"] = str(REPORT_DIR / "latest_replay_grid_report.json")
    env["CHAMPION_DEPLOYMENT_MODE"] = "validation_only"
    env["CHAMPION_USE_PREFERRED_REGIME"] = "true"
    env["CHAMPION_BASELINE_PROBE_WARMUP_SEC"] = "30"
    env["CHAMPION_BASELINE_PROBE_DURATION_SEC"] = "60"
    env["CHAMPION_CANDIDATE_PATH"] = str(BACKEND_DIR / "model_registry" / "current_champion_candidate.json")
    env["EXECUTION_LEDGER_PATH"] = str(REPORT_DIR / "validation_only_execution_ledger.jsonl")
    env["RUNTIME_ALERT_LOG_PATH"] = str(REPORT_DIR / "validation_only_runtime_alerts.jsonl")
    return env


def _is_running(pid: int) -> bool:
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    return f'"{pid}"' in result.stdout


def list_cluster_processes() -> list[dict]:
    if not PID_FILE.exists():
        return []
    try:
        payload = json.loads(PID_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    records = []
    for item in payload.get("services", []):
        pid = int(item.get("pid", 0))
        script = item.get("script")
        if pid > 0 and script in SERVICE_NAMES and _is_running(pid):
            records.append({"pid": pid, "script": script})
    return records


def ensure_clean_start(force_restart: bool) -> None:
    existing = list_cluster_processes()
    if not existing:
        return
    if not force_restart:
        rendered = ", ".join(f"{item['script']}:{item['pid']}" for item in existing)
        raise SystemExit(
            "Validation champion cluster already has running service processes: "
            f"{rendered}. Run stop_validation_champion_cluster.py first or pass --force-restart."
        )
    subprocess.run(
        [sys.executable, str(ROOT_DIR / "stop_validation_champion_cluster.py")],
        cwd=str(ROOT_DIR),
        check=True,
    )
    time.sleep(1)


def start_service(script_name: str, env: dict) -> dict:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stdout_path = LOG_DIR / f"{pathlib.Path(script_name).stem}.stdout.log"
    stderr_path = LOG_DIR / f"{pathlib.Path(script_name).stem}.stderr.log"
    stdout_handle = open(stdout_path, "w", encoding="utf-8")
    stderr_handle = open(stderr_path, "w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(BACKEND_DIR / script_name)],
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=stdout_handle,
        stderr=stderr_handle,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    stdout_handle.close()
    stderr_handle.close()
    return {
        "script": script_name,
        "pid": process.pid,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the validation-only champion cluster.")
    parser.add_argument(
        "--force-restart",
        action="store_true",
        help="Stop any existing validation cluster service processes before starting a fresh one.",
    )
    args = parser.parse_args()

    require_redis()
    ensure_clean_start(force_restart=args.force_restart)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (BACKEND_DIR / "run").mkdir(parents=True, exist_ok=True)

    services = [
        "service_ingestion.py",
        "service_storage.py",
        "service_executor.py",
        "service_brain.py",
    ]
    env = build_env()
    records = []
    for script_name in services:
        records.append(start_service(script_name, env))
        time.sleep(1)

    payload = {
        "started_at": time.time(),
        "mode": "validation_only_champion_cluster",
        "services": records,
        "env_summary": {
            "REDIS_URL": env["REDIS_URL"],
            "EXECUTION_MODE": env["EXECUTION_MODE"],
            "LIVE_TRADING_ENABLED": env["LIVE_TRADING_ENABLED"],
            "CHAMPION_DEPLOYMENT_MODE": env["CHAMPION_DEPLOYMENT_MODE"],
            "CHAMPION_USE_PREFERRED_REGIME": env["CHAMPION_USE_PREFERRED_REGIME"],
            "CHAMPION_CANDIDATE_PATH": env["CHAMPION_CANDIDATE_PATH"],
            "EXECUTION_LEDGER_PATH": env["EXECUTION_LEDGER_PATH"],
        },
    }
    PID_FILE.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
