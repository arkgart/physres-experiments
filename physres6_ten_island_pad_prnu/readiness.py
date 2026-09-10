#!/usr/bin/env python3
"""Fail-closed local precheck of a candidate pre-enrollment freeze record."""

from __future__ import annotations

import argparse
import copy
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from design import (
    DESIGN_STATUS,
    GENERATOR_VERSION,
    generate_fold_maps,
    generate_schedule,
    validate_design,
)
from integrity import sha256_file
from inventory import audit_inventory


ROOT = Path(__file__).resolve().parent
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXTERNAL_AUTHORIZATION_BLOCKER = (
    "external institutional/registrant authentication of the signature and "
    "artifact meaning is required; this local hash audit is PRECHECK_ONLY"
)


def _missing(value: Any) -> bool:
    return value is None or value is False or value == "" or value == [] or value == {}


def _get(record: dict[str, Any], dotted: str) -> Any:
    value: Any = record
    for component in dotted.split("."):
        if not isinstance(value, dict) or component not in value:
            return None
        value = value[component]
    return value


def _verify_path_hash(
    record: dict[str, Any],
    *,
    label: str,
    path_key: str,
    hash_key: str,
    blockers: list[str],
) -> Path | None:
    path_value = _get(record, path_key)
    expected = _get(record, hash_key)
    if _missing(path_value):
        blockers.append(f"missing {path_key}")
        return None
    if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
        blockers.append(f"missing/invalid {hash_key}")
        return None
    path = Path(str(path_value))
    if not path.is_absolute():
        blockers.append(f"{label} path must be absolute: {path}")
        return None
    if not path.is_file():
        blockers.append(f"{label} file does not exist: {path}")
        return None
    try:
        observed = sha256_file(path)
    except OSError as error:
        blockers.append(f"{label} cannot be read: {error}")
        return None
    if observed != expected:
        blockers.append(f"{label} SHA-256 mismatch")
        return None
    return path


def _verify_schedule(
    path: Path | None,
    fold_path: Path | None,
    record: dict[str, Any],
    blockers: list[str],
) -> None:
    if path is None:
        return
    takes = _get(record, "power.takes_per_cell")
    if isinstance(takes, bool) or takes not in (1, 2):
        blockers.append("power.takes_per_cell must be exactly 1 or 2")
        return
    expected_rows = 2400 if takes == 1 else 4800
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        if any(not line.strip() for line in lines):
            blockers.append("schedule JSONL contains a blank record")
        rows = [json.loads(line) for line in lines if line.strip()]
    except Exception as error:
        blockers.append(f"schedule is not valid JSONL: {error}")
        return
    if any(not isinstance(row, dict) for row in rows):
        blockers.append("every schedule JSONL record must be an object")
        return
    if len(rows) != expected_rows:
        blockers.append(f"schedule has {len(rows)} rows, expected {expected_rows}")
    identifiers = [str(row.get("scheduled_cell_id") or "") for row in rows]
    if not all(identifiers) or len(set(identifiers)) != len(identifiers):
        blockers.append("schedule scheduled_cell_id values are missing or duplicated")
    if any(row.get("design_status") != "FROZEN_BEFORE_E" for row in rows):
        blockers.append("schedule rows are not all marked FROZEN_BEFORE_E")
    seed = _get(record, "design.randomization_seed")
    if any(row.get("randomization_seed") != seed for row in rows):
        blockers.append("schedule seed disagrees with freeze record")
    take_values = {row.get("take_number") for row in rows}
    if take_values != set(range(1, int(takes) + 1)):
        blockers.append("schedule take levels disagree with freeze record")
    if _get(record, "design.randomization_generator_version") != GENERATOR_VERSION:
        blockers.append(f"design generator must be {GENERATOR_VERSION}")

    fold_maps: dict[str, Any] | None = None
    if fold_path is not None:
        try:
            parsed = json.loads(fold_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise TypeError("top level is not an object")
            fold_maps = parsed
        except Exception as error:
            blockers.append(f"fold map is not valid JSON: {error}")
    if fold_maps is not None and fold_maps != generate_fold_maps():
        blockers.append("fold map content differs from the fixed five-outer/four-inner map")

    # The signed schedule stores FROZEN_BEFORE_E while the deterministic
    # generator deliberately emits a draft marker. Normalize only that marker,
    # then require byte-for-byte JSON-value equivalence to regenerated rows and
    # run the full factorial/balance validator.
    normalized = copy.deepcopy(rows)
    for row in normalized:
        row["design_status"] = DESIGN_STATUS
    try:
        expected = generate_schedule(int(seed), int(takes))
        if normalized != expected:
            blockers.append("schedule content differs from deterministic regeneration")
        validate_design(normalized, fold_maps, takes_per_cell=int(takes))
    except Exception as error:
        blockers.append(f"full schedule/fold semantic audit failed: {error}")


def _verify_power_report(
    path: Path | None, record: dict[str, Any], blockers: list[str]
) -> None:
    if path is None:
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        blockers.append(f"power report is not valid JSON: {error}")
        return
    def numeric(name: str, default: float) -> float:
        try:
            return float(report.get(name, default))
        except (TypeError, ValueError):
            return default

    checks = {
        "status must be FREEZE_ELIGIBLE_POWER_REPORT": report.get("status") == "FREEZE_ELIGIBLE_POWER_REPORT",
        "must contain at least 10,000 studies": numeric("studies", 0) >= 10_000,
        "must use 20,000 bootstrap draws": numeric("bootstrap_replicates", 0) == 20_000,
        "all-gate power must be at least 0.80": numeric("all_gate_power", -1) >= 0.80,
        "Monte Carlo half-width must be at most 0.01": numeric("monte_carlo_95_half_width", 1) <= 0.01,
        "planning delta must match freeze record": report.get("planning_delta_auc") == _get(record, "power.planning_delta_auc"),
        "take decision must match freeze record": report.get("takes_per_cell") == _get(record, "power.takes_per_cell"),
    }
    blockers.extend(f"power report {message}" for message, passed in checks.items() if not passed)


def _validate_freeze_timestamp(value: Any, blockers: list[str]) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        blockers.append("freeze_utc is not a valid ISO-8601 timestamp")
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        blockers.append("freeze_utc must include an explicit UTC offset")
        return None
    if parsed > datetime.now(timezone.utc) + timedelta(minutes=5):
        blockers.append("freeze_utc is implausibly in the future")
    return parsed


def _verify_amendment_status(path: Path | None, blockers: list[str]) -> None:
    if path is None:
        return
    try:
        status_lines = [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip().lower().startswith("status:")
        ]
    except (OSError, UnicodeError) as error:
        blockers.append(f"execution amendment status cannot be read: {error}")
        return
    if (
        len(status_lines) != 1
        or "FROZEN_BEFORE_E" not in status_lines[0]
        or "DRAFT" in status_lines[0]
    ):
        blockers.append(
            "execution amendment must have one non-draft Status line containing FROZEN_BEFORE_E"
        )


def audit_freeze_record(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise TypeError("top level must be a JSON object")
    except Exception as error:
        digest = sha256_file(path) if path.is_file() else None
        blockers = [f"freeze record is unreadable/invalid: {error}", EXTERNAL_AUTHORIZATION_BLOCKER]
        return {
            "record_path": str(path.resolve()),
            "record_sha256": digest,
            "audit_scope": "PRECHECK_ONLY__NOT_CAPTURE_AUTHORIZATION",
            "local_artifact_precheck_passed": False,
            "ready_for_E": False,
            "signature_cryptographically_authenticated": False,
            "external_authorization_required": True,
            "blocker_count": len(blockers),
            "blockers": blockers,
            "verified_artifact_count": 0,
            "safe_action": "DO_NOT_CAPTURE_STUDY_MEDIA__EXTERNAL_AUTHORIZATION_REQUIRED",
        }
    blockers: list[str] = []
    if record.get("status") != "FROZEN_BEFORE_E":
        blockers.append("status is not FROZEN_BEFORE_E")
    for key in ("freeze_utc", "registrant", "signature"):
        if _missing(record.get(key)):
            blockers.append(f"missing top-level {key}")
    _validate_freeze_timestamp(record.get("freeze_utc"), blockers)

    required_true_keys = (
        "execution_amendment.approved",
        "ethics_and_consent.approved",
        "inventory.verified_20_capture_units",
        "inventory.verified_20_displays",
        "inventory.verified_10_source_units",
        "inventory.verified_50_subject_ids",
        "inventory.verified_20_exclusive_operators",
        "inventory.verified_10_isolated_sites",
        "inventory.verified_meters_and_calibration",
        "power.exact_pipeline_and_20000_bootstrap",
        "power.estimated_all_gate_power_at_least_0_80",
        "power.monte_carlo_half_width_at_most_0_01",
        "qc.rehearsal_passed",
        "security_and_operations.encrypted_storage_capacity_verified",
        "acknowledgments.no_outcome_media_before_freeze",
        "acknowledgments.replacement_rule",
        "acknowledgments.retake_rule",
        "acknowledgments.missingness_rule",
        "acknowledgments.island_firewall",
    )
    blockers.extend(f"{key} is not true" for key in required_true_keys if _get(record, key) is not True)

    required_values = (
        "ethics_and_consent.authority",
        "ethics_and_consent.determination_id",
        "power.planning_delta_auc",
        "power.takes_per_cell",
        "design.randomization_generator_version",
        "design.randomization_seed",
        "prnu.environment_digest",
        "pad.architecture_and_source",
        "pad.source_commit",
        "pad.license",
        "pad.environment_digest",
        "fusion_and_metrics.solver_and_version",
        "fusion_and_metrics.tolerance",
        "fusion_and_metrics.bootstrap_seed",
        "fusion_and_metrics.imputation_failure_ceiling",
    )
    blockers.extend(f"missing {key}" for key in required_values if _missing(_get(record, key)))
    planning_delta = _get(record, "power.planning_delta_auc")
    if (
        not isinstance(planning_delta, (int, float))
        or isinstance(planning_delta, bool)
        or not planning_delta > 0.03
    ):
        blockers.append("power.planning_delta_auc must be strictly greater than 0.03")
    takes = _get(record, "power.takes_per_cell")
    if isinstance(takes, bool) or takes not in (1, 2):
        blockers.append("power.takes_per_cell must be exactly 1 or 2")
    if _get(record, "fusion_and_metrics.outer_apcer_noninferiority_gate") is None:
        blockers.append("missing fusion_and_metrics.outer_apcer_noninferiority_gate decision")

    fixed_values = {
        "fusion_and_metrics.bootstrap_replicates": 20_000,
        "fusion_and_metrics.percentile_method": "linear",
        "fusion_and_metrics.condition_family": "10_marginal_slices",
        "fusion_and_metrics.rng": "numpy.random.Generator(PCG64)",
        "prnu.border_pixels": 64,
        "prnu.frame_seconds": [2, 3, 4, 5, 6, 7, 8, 9, 10],
        "prnu.fisher_clip_epsilon": 1e-7,
        "prnu.fixed_displacement_dy_dx": [17, 23],
    }
    for key, expected in fixed_values.items():
        if _get(record, key) != expected:
            blockers.append(f"{key} must equal frozen value {expected!r}")

    ceiling = _get(record, "fusion_and_metrics.imputation_failure_ceiling")
    if (
        not isinstance(ceiling, (int, float))
        or isinstance(ceiling, bool)
        or not 0 <= float(ceiling) <= 1
    ):
        blockers.append("fusion_and_metrics.imputation_failure_ceiling must be in [0, 1]")
    tolerance = _get(record, "fusion_and_metrics.tolerance")
    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or float(tolerance) <= 0
    ):
        blockers.append("fusion_and_metrics.tolerance must be a positive number")

    pairs = (
        ("parent protocol", "parent_protocol.path", "parent_protocol.sha256"),
        ("execution amendment", "execution_amendment.path", "execution_amendment.sha256"),
        ("consent form", "ethics_and_consent.consent_form_path", "ethics_and_consent.consent_form_sha256"),
        ("retention policy", "ethics_and_consent.biometric_retention_policy_path", "ethics_and_consent.biometric_retention_policy_sha256"),
        ("withdrawal process", "ethics_and_consent.withdrawal_process_path", "ethics_and_consent.withdrawal_process_sha256"),
        ("inventory", "inventory.artifact_path", "inventory.sha256"),
        ("power report", "power.power_report_path", "power.power_report_sha256"),
        ("power simulation code", "power.simulation_code_path", "power.simulation_code_sha256"),
        ("schedule", "design.schedule_path", "design.schedule_sha256"),
        ("fold map", "design.fold_map_path", "design.fold_map_sha256"),
        ("manifest schema", "design.manifest_schema_path", "design.manifest_schema_sha256"),
        ("QC spec", "qc.spec_path", "qc.spec_sha256"),
        ("QC code", "qc.code_path", "qc.code_sha256"),
        ("phantom rehearsal", "qc.phantom_rehearsal_record_path", "qc.phantom_rehearsal_record_sha256"),
        ("phantom exclusion manifest", "qc.phantom_exclusion_manifest_path", "qc.phantom_exclusion_manifest_sha256"),
        ("PRNU extractor", "prnu.extractor_path", "prnu.extractor_sha256"),
        ("PRNU dependency lock", "prnu.dependency_lock_path", "prnu.dependency_lock_sha256"),
        ("PAD source", "pad.source_path", "pad.source_sha256"),
        ("PAD checkpoint", "pad.pretrained_checkpoint_path", "pad.pretrained_checkpoint_sha256"),
        ("face detector checkpoint", "pad.face_detector_checkpoint_path", "pad.face_detector_checkpoint_sha256"),
        ("PAD input pipeline", "pad.input_pipeline_path", "pad.input_pipeline_sha256"),
        ("PAD training recipe", "pad.training_recipe_path", "pad.training_recipe_sha256"),
        ("PAD code", "pad.code_path", "pad.code_sha256"),
        ("fusion code", "fusion_and_metrics.code_path", "fusion_and_metrics.code_sha256"),
        ("backup plan", "security_and_operations.backup_plan_path", "security_and_operations.backup_plan_sha256"),
        ("time sync spec", "security_and_operations.time_sync_spec_path", "security_and_operations.time_sync_spec_sha256"),
        ("access control spec", "security_and_operations.access_control_spec_path", "security_and_operations.access_control_spec_sha256"),
        ("retention/destruction spec", "security_and_operations.retention_destruction_path", "security_and_operations.retention_destruction_sha256"),
        ("release policy", "security_and_operations.release_policy_path", "security_and_operations.release_policy_sha256"),
    )
    verified: dict[str, Path | None] = {}
    for label, path_key, hash_key in pairs:
        verified[label] = _verify_path_hash(
            record,
            label=label,
            path_key=path_key,
            hash_key=hash_key,
            blockers=blockers,
        )

    inventory_path = verified["inventory"]
    if inventory_path:
        try:
            inventory_audit = audit_inventory(json.loads(inventory_path.read_text(encoding="utf-8")))
            if not inventory_audit["ready"]:
                blockers.append(f"inventory audit failed with {inventory_audit['blocker_count']} blockers")
        except Exception as error:
            blockers.append(f"inventory audit error: {error}")
    _verify_amendment_status(verified["execution amendment"], blockers)
    _verify_schedule(verified["schedule"], verified["fold map"], record, blockers)
    _verify_power_report(verified["power report"], record, blockers)

    # Hash/existence/content checks cannot authenticate the signer, the ethics
    # authority, or the semantic truth of arbitrary policy files. Never let this
    # local utility become a capture authorization oracle.
    local_precheck_passed = not blockers
    blockers.append(EXTERNAL_AUTHORIZATION_BLOCKER)

    return {
        "record_path": str(path.resolve()),
        "record_sha256": sha256_file(path),
        "audit_scope": "PRECHECK_ONLY__NOT_CAPTURE_AUTHORIZATION",
        "local_artifact_precheck_passed": local_precheck_passed,
        "ready_for_E": False,
        "signature_cryptographically_authenticated": False,
        "external_authorization_required": True,
        "blocker_count": len(blockers),
        "blockers": blockers,
        "verified_artifact_count": sum(value is not None for value in verified.values()),
        "safe_action": "DO_NOT_CAPTURE_STUDY_MEDIA__EXTERNAL_AUTHORIZATION_REQUIRED",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("record", nargs="?", type=Path, default=ROOT / "freeze_record.template.json")
    args = parser.parse_args()
    print(json.dumps(audit_freeze_record(args.record), indent=2))


if __name__ == "__main__":
    main()
