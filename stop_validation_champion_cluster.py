import json
import pathlib
import subprocess
import time
import argparse


ROOT_DIR = pathlib.Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
SERVICE_NAMES = {
    "service_ingestion.py",
    "service_storage.py",
    "service_executor.py",
    "service_brain.py",
}


def _read_pid_file(pid_file: pathlib.Path) -> dict:
    if not pid_file.exists():
        return {}
    try:
        return json.loads(pid_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _is_running(pid: int) -> bool:
    command = [
        "tasklist",
        "/FI",
        f"PID eq {pid}",
        "/FO",
        "CSV",
        "/NH",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=10)
    return f'"{pid}"' in result.stdout


def _terminate_pid(pid: int) -> str:
    if not _is_running(pid):
        return "not_running"
    result = subprocess.run(
        ["taskkill", "/PID", str(pid), "/T"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if result.returncode != 0 and "not found" in result.stdout.lower():
        return "not_running"
    deadline = time.time() + 8
    while time.time() < deadline:
        if not _is_running(pid):
            return "terminated"
        time.sleep(0.25)
    subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    time.sleep(0.5)
    return "killed"


def _list_cluster_processes() -> list[dict]:
    command = [
        "powershell",
        "-Command",
        (
            "Get-CimInstance Win32_Process | "
            "Where-Object { $_.Name -eq 'python.exe' -and "
            "($_.CommandLine -like '*service_ingestion.py*' -or "
            "$_.CommandLine -like '*service_storage.py*' -or "
            "$_.CommandLine -like '*service_executor.py*' -or "
            "$_.CommandLine -like '*service_brain.py*') } | "
            "Select-Object ProcessId,CommandLine | ConvertTo-Json -Depth 3"
        ),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=15)
    except Exception:
        return []
    if result.returncode != 0 or not result.stdout.strip():
        return []
    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    records = []
    for item in parsed:
        command_line = item.get("CommandLine") or ""
        script_name = pathlib.Path(command_line.split()[-1]).name if command_line else ""
        if script_name in SERVICE_NAMES:
            records.append(
                {
                    "pid": int(item["ProcessId"]),
                    "script": script_name,
                    "command_line": command_line,
                }
            )
    return records


def _remove_pid_file(pid_file: pathlib.Path) -> None:
    if pid_file.exists():
        pid_file.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description="Stop a champion cluster by pid file and known service process scan.")
    parser.add_argument(
        "--pid-file-path",
        default=str(BACKEND_DIR / "run" / "validation_champion_cluster_pids.json"),
        help="PID file to use as the primary stop source.",
    )
    args = parser.parse_args()
    pid_file = pathlib.Path(args.pid_file_path)

    payload = _read_pid_file(pid_file)
    pid_records = payload.get("services", [])
    stop_results = []
    seen = set()

    for record in pid_records:
        pid = int(record.get("pid", 0))
        if pid <= 0 or pid in seen:
            continue
        seen.add(pid)
        stop_results.append(
            {
                "pid": pid,
                "script": record.get("script"),
                "source": "pid_file",
                "result": _terminate_pid(pid),
            }
        )

    stray_records = []
    for record in _list_cluster_processes():
        pid = record["pid"]
        if pid in seen:
            continue
        seen.add(pid)
        result = _terminate_pid(pid)
        stray_records.append({**record, "source": "process_scan", "result": result})

    _remove_pid_file(pid_file)

    response = {
        "status": "ok",
        "pid_file_found": bool(payload),
        "pid_file_path": str(pid_file),
        "stopped_from_pid_file": stop_results,
        "stopped_stray_processes": stray_records,
        "pid_file_removed": not pid_file.exists(),
    }
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
