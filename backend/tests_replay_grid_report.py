import json
import subprocess
import sys


def test_replay_grid_report_cli_writes_json_and_markdown(tmp_path):
    output_dir = tmp_path / "reports"

    result = subprocess.run(
        [
            sys.executable,
            "D:\\ydj\\AutoBTCTrading\\backend\\execution\\replay_grid_report.py",
            "--output-dir",
            str(output_dir),
            "--regimes",
            "baseline",
            "trending_breakout",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads(result.stdout)
    latest_json = json.loads((output_dir / "latest_replay_grid_report.json").read_text(encoding="utf-8"))
    latest_md = (output_dir / "latest_replay_grid_report.md").read_text(encoding="utf-8")

    assert payload["rows"] == 14
    assert latest_json["regimes"] == ["baseline", "trending_breakout"]
    assert len(latest_json["rows"]) == 14
    assert set(latest_json["recommendations"].keys()) == {"aggressive", "conservative"}
    assert len(latest_json["recommendations"]["aggressive"]) == 2
    assert len(latest_json["recommendations"]["conservative"]) == 2
    assert "## Regime Recommendations" in latest_md
    assert "### Aggressive" in latest_md
    assert "### Conservative" in latest_md
    assert "| Regime | Fill Ratio | Timeout Sec | Reprices Max | Return USD | Fill Rate | Cancel Rate | Reprice Events |" in latest_md
