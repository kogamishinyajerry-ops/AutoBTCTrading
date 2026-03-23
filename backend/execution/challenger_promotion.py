import argparse
import json
import pathlib
import sys
from datetime import datetime, timezone
from typing import Dict, List

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))


def load_jsonl(path: str) -> List[Dict[str, object]]:
    file_path = pathlib.Path(path)
    if not file_path.exists():
        return []
    rows: List[Dict[str, object]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def select_candidate(rows: List[Dict[str, object]], candidate_id: str) -> Dict[str, object] | None:
    for row in rows:
        if row.get("candidate_id") == candidate_id:
            return row
    return None


def select_latest_validation(rows: List[Dict[str, object]], candidate_id: str) -> Dict[str, object] | None:
    matched = [row for row in rows if row.get("candidate_id") == candidate_id]
    if not matched:
        return None
    return matched[-1]


def build_promotion_record(
    *,
    candidate: Dict[str, object],
    validation_row: Dict[str, object],
    readiness_snapshot: Dict[str, object] | None,
    promotion_stage: str,
    deployment_profile: str,
) -> Dict[str, object]:
    validation = validation_row.get("validation") or {}
    return {
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "candidate_id": candidate.get("candidate_id"),
        "promotion_stage": promotion_stage,
        "deployment_profile": deployment_profile,
        "candidate_context": {
            "best_strategy": candidate.get("best_strategy"),
            "source": candidate.get("source"),
            "parameters": dict(candidate.get("parameters") or {}),
        },
        "validation_snapshot": {
            "status": validation.get("status"),
            "global_status": validation.get("global_status", validation.get("status")),
            "family_fit_status": validation.get("family_fit_status", validation.get("status")),
            "summary": dict(validation.get("summary") or {}),
            "family_summary": dict(validation.get("family_summary") or {}),
            "validation_plan": dict(validation.get("validation_plan") or validation_row.get("validation_plan") or {}),
        },
        "readiness_snapshot": dict(readiness_snapshot or {}),
    }


def append_jsonl(path: str, row: Dict[str, object]) -> None:
    file_path = pathlib.Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def write_json(path: str, payload: Dict[str, object]) -> None:
    file_path = pathlib.Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def promote_candidate(
    *,
    candidate_id: str,
    candidate_registry_path: str,
    validation_registry_path: str,
    promotion_registry_path: str,
    champion_path: str,
    readiness_path: str = "",
    promotion_stage: str,
    deployment_profile: str,
    require_passed: bool = True,
) -> Dict[str, object]:
    candidate_rows = load_jsonl(candidate_registry_path)
    validation_rows = load_jsonl(validation_registry_path)
    candidate = select_candidate(candidate_rows, candidate_id)
    if not candidate:
        raise ValueError(f"Candidate not found: {candidate_id}")
    validation_row = select_latest_validation(validation_rows, candidate_id)
    if not validation_row:
        raise ValueError(f"Validation not found for candidate: {candidate_id}")

    validation = validation_row.get("validation") or {}
    global_status = validation.get("global_status", validation.get("status"))
    if require_passed and global_status != "passed":
        raise ValueError(f"Candidate {candidate_id} is not promotion-ready: global_status={global_status}")
    readiness_snapshot = {}
    if readiness_path:
        readiness_file = pathlib.Path(readiness_path)
        if readiness_file.exists():
            readiness_snapshot = json.loads(readiness_file.read_text(encoding="utf-8"))

    record = build_promotion_record(
        candidate=candidate,
        validation_row=validation_row,
        readiness_snapshot=readiness_snapshot,
        promotion_stage=promotion_stage,
        deployment_profile=deployment_profile,
    )
    append_jsonl(promotion_registry_path, record)
    write_json(champion_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Record a validated challenger as the current champion candidate.")
    parser.add_argument("--candidate-id", required=True, help="Candidate id to promote")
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
    parser.add_argument(
        "--promotion-registry-path",
        default=str(ROOT_DIR / "backend" / "model_registry" / "promotion_registry.jsonl"),
        help="Path to append promotion decisions",
    )
    parser.add_argument(
        "--champion-path",
        default=str(ROOT_DIR / "backend" / "model_registry" / "current_champion_candidate.json"),
        help="Path to the current champion challenger snapshot",
    )
    parser.add_argument(
        "--readiness-path",
        default=str(ROOT_DIR / "backend" / "reports" / "daily" / "latest_champion_readiness_report.json"),
        help="Optional readiness report to embed into the promotion record.",
    )
    parser.add_argument(
        "--promotion-stage",
        default="champion_challenger",
        help="Promotion stage label to persist",
    )
    parser.add_argument(
        "--deployment-profile",
        default="conservative",
        choices=["aggressive", "conservative"],
        help="Deployment profile associated with the promotion decision",
    )
    parser.add_argument(
        "--allow-unpassed",
        action="store_true",
        help="Allow promotion record even when the latest validation has not passed.",
    )
    args = parser.parse_args()

    record = promote_candidate(
        candidate_id=args.candidate_id,
        candidate_registry_path=args.candidate_registry_path,
        validation_registry_path=args.validation_registry_path,
        promotion_registry_path=args.promotion_registry_path,
        champion_path=args.champion_path,
        readiness_path=args.readiness_path,
        promotion_stage=args.promotion_stage,
        deployment_profile=args.deployment_profile,
        require_passed=not args.allow_unpassed,
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
