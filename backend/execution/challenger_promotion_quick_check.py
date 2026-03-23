import json
import pathlib
import tempfile

from challenger_promotion import promote_candidate


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main() -> int:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = pathlib.Path(temp_dir)
        candidate_path = root / "challenger_candidates.jsonl"
        validation_path = root / "challenger_validations.jsonl"
        promotion_path = root / "promotion_registry.jsonl"
        champion_path = root / "current_champion_candidate.json"

        _write_jsonl(
            candidate_path,
            [
                {
                    "candidate_id": "challenger-vwap",
                    "best_strategy": "vwap_reversion",
                    "source": "service_evolution:vwap_reversion",
                    "parameters": {"strategy_type": "vwap_reversion", "vwap_threshold": 0.003},
                }
            ],
        )
        _write_jsonl(
            validation_path,
            [
                {
                    "candidate_id": "challenger-vwap",
                    "validation": {
                        "status": "passed",
                        "global_status": "passed",
                        "family_fit_status": "passed",
                        "summary": {"final_equity": 100001.0},
                        "family_summary": {"best_preferred_regime": "range_reversion"},
                        "validation_plan": {"preferred_regimes": ["baseline", "range_reversion"]},
                    },
                }
            ],
        )

        record = promote_candidate(
            candidate_id="challenger-vwap",
            candidate_registry_path=str(candidate_path),
            validation_registry_path=str(validation_path),
            promotion_registry_path=str(promotion_path),
            champion_path=str(champion_path),
            promotion_stage="champion_challenger",
            deployment_profile="conservative",
        )

        assert record["candidate_id"] == "challenger-vwap"
        assert record["validation_snapshot"]["global_status"] == "passed"
        assert champion_path.exists()
        print(json.dumps({"status": "ok", "candidate_id": record["candidate_id"]}))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
