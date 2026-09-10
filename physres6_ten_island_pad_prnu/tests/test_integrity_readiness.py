import json
from pathlib import Path

import pytest

from integrity import sha256_file, write_once_json
from design import GENERATOR_VERSION, generate_fold_maps, generate_schedule
from readiness import _verify_schedule, audit_freeze_record


ROOT = Path(__file__).resolve().parents[1]


def test_template_fails_closed():
    result = audit_freeze_record(ROOT / "freeze_record.template.json")
    assert result["ready_for_E"] is False
    assert result["audit_scope"] == "PRECHECK_ONLY__NOT_CAPTURE_AUTHORIZATION"
    assert result["safe_action"].startswith("DO_NOT_CAPTURE_STUDY_MEDIA")
    assert result["external_authorization_required"] is True
    assert result["signature_cryptographically_authenticated"] is False
    assert result["blocker_count"] >= 20


def test_write_once_refuses_replacement(tmp_path):
    target = tmp_path / "receipt.json"
    first_hash = write_once_json(target, {"a": 1})
    assert first_hash == sha256_file(target)
    with pytest.raises(FileExistsError):
        write_once_json(target, {"a": 2})
    assert json.loads(target.read_text()) == {"a": 1}


def test_invalid_freeze_json_fails_closed_without_exception(tmp_path):
    candidate = tmp_path / "invalid.json"
    candidate.write_text("not json", encoding="utf-8")
    result = audit_freeze_record(candidate)
    assert result["ready_for_E"] is False
    assert result["local_artifact_precheck_passed"] is False
    assert any("unreadable/invalid" in item for item in result["blockers"])


def test_truthy_but_nonexistent_artifacts_cannot_pass(tmp_path):
    template = json.loads((ROOT / "freeze_record.template.json").read_text())
    template["status"] = "FROZEN_BEFORE_E"
    template["freeze_utc"] = "2026-08-21T00:00:00Z"
    template["registrant"] = "fixture"
    template["signature"] = "not-a-real-signature"

    def fill(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, dict):
                    fill(item)
                elif item is None:
                    if key.endswith("_path") or key in {"path", "artifact_path"}:
                        value[key] = str(tmp_path / f"missing-{key}")
                    elif key.endswith("sha256") or key == "sha256":
                        value[key] = "0" * 64
                    elif key in {"takes_per_cell"}:
                        value[key] = 1
                    elif key in {"planning_delta_auc"}:
                        value[key] = 0.05
                    elif key.endswith("seed"):
                        value[key] = 1
                    else:
                        value[key] = "fixture"
                elif item is False:
                    value[key] = True
        return value

    fill(template)
    candidate = tmp_path / "fabricated.json"
    candidate.write_text(json.dumps(template))
    result = audit_freeze_record(candidate)
    assert result["ready_for_E"] is False
    # The immutable parent protocol is the sole real artifact retained from the
    # template; every fabricated path remains unverified.
    assert result["verified_artifact_count"] == 1
    assert any("does not exist" in blocker for blocker in result["blockers"])
    assert any("PRECHECK_ONLY" in blocker for blocker in result["blockers"])


def _write_frozen_design(tmp_path):
    rows = generate_schedule(20260821, 1)
    for row in rows:
        row["design_status"] = "FROZEN_BEFORE_E"
    schedule_path = tmp_path / "schedule.jsonl"
    schedule_path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    )
    folds_path = tmp_path / "folds.json"
    folds_path.write_text(json.dumps(generate_fold_maps()))
    record = {
        "power": {"takes_per_cell": 1},
        "design": {
            "randomization_seed": 20260821,
            "randomization_generator_version": GENERATOR_VERSION,
        },
    }
    return rows, schedule_path, folds_path, record


def test_schedule_semantic_audit_accepts_only_exact_frozen_design(tmp_path):
    rows, schedule_path, folds_path, record = _write_frozen_design(tmp_path)
    blockers = []
    _verify_schedule(schedule_path, folds_path, record, blockers)
    assert blockers == []

    rows[0]["scheduled_cell_id"] = "garbage-0"
    schedule_path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    )
    blockers = []
    _verify_schedule(schedule_path, folds_path, record, blockers)
    assert any("deterministic regeneration" in blocker or "semantic audit" in blocker for blocker in blockers)


def test_schedule_semantic_audit_rejects_tampered_fold_map(tmp_path):
    _, schedule_path, folds_path, record = _write_frozen_design(tmp_path)
    folds = json.loads(folds_path.read_text())
    folds["outer_folds"][0]["test_islands"] = ["I01", "I03"]
    folds_path.write_text(json.dumps(folds))
    blockers = []
    _verify_schedule(schedule_path, folds_path, record, blockers)
    assert any("fold map content differs" in blocker for blocker in blockers)
