#!/usr/bin/env python3
"""Audit PHYSRES8 schemas, independence, capture completeness, and freeze state.

The unfilled templates intentionally return
``SOFTWARE_READY_AWAITING_PHYSICAL_CAPTURE`` rather than an experimental PASS.
Use ``--require-physical-ready`` immediately before scoring real captures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from generate_package import (
    CAPTURE_FIELDS,
    DEVICE_FIELDS,
    OPERATOR_FIELDS,
    PLAN_FIELDS,
    REGISTRATION_FIELDS,
    SCORE_FIELDS,
    SESSION_FIELDS,
    SUBJECT_FIELDS,
    TRIAL_FIELDS,
    TRIAL_KEY_FIELDS,
)


ROOT = Path(__file__).resolve().parent
HEX64 = re.compile(r"^[0-9a-f]{64}$")
PROHIBITED_CAPTURE_COLUMNS = {
    "label", "ground_truth", "score", "ncc", "pce", "pad_score", "prediction",
    "class", "is_genuine", "is_attack",
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def pass_(self, name: str, details: Any = None) -> None:
        self.checks.append({"name": name, "status": "PASS", "details": details})

    def pending(self, name: str, details: Any) -> None:
        self.checks.append({"name": name, "status": "PENDING", "details": details})

    def fail(self, name: str, details: Any) -> None:
        self.checks.append({"name": name, "status": "FAIL", "details": details})

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [check for check in self.checks if check["status"] == "FAIL"]

    @property
    def pending_items(self) -> list[dict[str, Any]]:
        return [check for check in self.checks if check["status"] == "PENDING"]


def require_schema(audit: Audit, path: Path, expected: list[str]) -> list[dict[str, str]]:
    if not path.exists():
        audit.fail(f"schema:{path.name}", "file missing")
        return []
    fields, rows = read_csv(path)
    if fields == expected:
        audit.pass_(f"schema:{path.name}", {"rows": len(rows), "columns": len(fields)})
    else:
        audit.fail(
            f"schema:{path.name}",
            {"missing": sorted(set(expected) - set(fields)), "extra": sorted(set(fields) - set(expected)),
             "ordered_columns_match": False},
        )
    return rows


def duplicate_values(rows: list[dict[str, str]], key: str) -> list[str]:
    counts = Counter(row.get(key, "") for row in rows)
    return sorted(value for value, count in counts.items() if value and count > 1)


def audit_static_templates(root: Path, config: dict[str, Any], audit: Audit) -> dict[str, Any]:
    templates = root / "templates"
    devices = require_schema(audit, templates / "devices.csv", DEVICE_FIELDS)
    operators = require_schema(audit, templates / "operators.csv", OPERATOR_FIELDS)
    subjects = require_schema(audit, templates / "subjects.csv", SUBJECT_FIELDS)
    sessions = require_schema(audit, templates / "sessions.csv", SESSION_FIELDS)
    plan = require_schema(audit, templates / "capture_plan.csv", PLAN_FIELDS)
    captures = require_schema(audit, templates / "captures.csv", CAPTURE_FIELDS)
    registrations = require_schema(audit, templates / "registrations.csv", REGISTRATION_FIELDS)
    trials = require_schema(audit, templates / "trials.csv", TRIAL_FIELDS)
    trial_key = require_schema(audit, templates / "trial_key.private.csv", TRIAL_KEY_FIELDS)
    scores = require_schema(audit, templates / "scores.csv", SCORE_FIELDS)

    for rows, key, label in (
        (devices, "device_id", "device IDs"), (operators, "operator_id", "operator IDs"),
        (subjects, "subject_id", "subject IDs"), (sessions, "session_id", "session IDs"),
        (plan, "plan_id", "capture-plan IDs"), (trials, "trial_id", "trial IDs"),
        (trial_key, "trial_id", "trial-key IDs"),
    ):
        duplicates = duplicate_values(rows, key)
        if duplicates:
            audit.fail(f"unique:{label}", duplicates[:20])
        else:
            audit.pass_(f"unique:{label}", len(rows))

    device_map = {row["device_id"]: row for row in devices}
    target_rows = [row for row in devices if row["role"] == "target_camera"]
    display_rows = [row for row in devices if row["role"] == "display"]
    actual_targets = Counter(row["split"] for row in target_rows)
    expected_targets = {
        "dev": int(config["cohorts"]["development"]["target_cameras"]),
        "sealed_test": int(config["cohorts"]["sealed_test"]["target_cameras"]),
    }
    if actual_targets == Counter(expected_targets):
        audit.pass_("design:target_camera_counts", dict(actual_targets))
    else:
        audit.fail("design:target_camera_counts", {"expected": expected_targets, "actual": dict(actual_targets)})

    pair_targets: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in target_rows:
        pair_targets[row["pair_id"]].append(row)
    bad_pairs = {
        pair_id: [(row["device_id"], row["model"], row["split"]) for row in rows]
        for pair_id, rows in pair_targets.items()
        if len(rows) != 2 or len({row["model"] for row in rows}) != 1 or len({row["split"] for row in rows}) != 1
    }
    expected_pairs = {"dev": 5, "sealed_test": 10}
    actual_pairs = Counter(rows[0]["split"] for rows in pair_targets.values() if rows)
    if not bad_pairs and actual_pairs == Counter(expected_pairs):
        audit.pass_("design:same_model_physical_pairs", dict(actual_pairs))
    else:
        audit.fail("design:same_model_physical_pairs", {"bad_pairs": bad_pairs, "counts": dict(actual_pairs)})

    pair_displays: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in display_rows:
        pair_displays[row["pair_id"]].append(row)
    display_bad = {
        pair_id: [row["device_id"] for row in pair_displays.get(pair_id, [])]
        for pair_id in pair_targets if len(pair_displays.get(pair_id, [])) != 2
    }
    if display_bad:
        audit.fail("independence:two_pair_exclusive_displays", display_bad)
    else:
        audit.pass_("independence:two_pair_exclusive_displays", {"pairs": len(pair_targets), "displays": len(display_rows)})

    for rows, kind, expected_per_pair in ((operators, "operators", 2), (subjects, "subjects", 3)):
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            grouped[row["pair_id"]].append(row)
        bad = {pair: len(grouped.get(pair, [])) for pair in pair_targets if len(grouped.get(pair, [])) != expected_per_pair}
        cross = [row for row in rows if row["pair_id"] not in pair_targets or row["split"] != pair_targets[row["pair_id"]][0]["split"]]
        if bad or cross:
            audit.fail(f"independence:pair_exclusive_{kind}", {"bad_counts": bad, "cross_rows": cross[:10]})
        else:
            audit.pass_(f"independence:pair_exclusive_{kind}", {"pairs": len(grouped), "rows": len(rows)})

    session_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in sessions:
        session_groups[row["target_device_id"]].append(row)
    session_bad: dict[str, Any] = {}
    for target in target_rows:
        rows = session_groups.get(target["device_id"], [])
        labels = {row["session_label"] for row in rows}
        if len(rows) != 2 or labels != {"A", "B"}:
            session_bad[target["device_id"]] = labels
            continue
        if any(row["pair_id"] != target["pair_id"] or row["split"] != target["split"] for row in rows):
            session_bad[target["device_id"]] = "pair/split mismatch"
        if len({row["operator_id"] for row in rows}) != 2 or len({row["location_id"] for row in rows}) != 2 or len({row["baseline_lighting_profile_id"] for row in rows}) != 2:
            session_bad[target["device_id"]] = "A/B isolation fields are not distinct"
    if session_bad:
        audit.fail("sessions:two_session_structure", session_bad)
    else:
        audit.pass_("sessions:two_session_structure", {"targets": len(target_rows)})

    plan_map = {row["plan_id"]: row for row in plan}
    role_counts = Counter((row["split"], row["media_role"]) for row in plan)
    expected_plan_totals = {"dev": 1300, "sealed_test": 2600}
    actual_plan_totals = Counter(row["split"] for row in plan)
    if actual_plan_totals == Counter(expected_plan_totals):
        audit.pass_("capture_plan:physical_file_counts", dict(actual_plan_totals))
    else:
        audit.fail("capture_plan:physical_file_counts", {"expected": expected_plan_totals, "actual": dict(actual_plan_totals)})
    expected_probe = {"dev": 360, "sealed_test": 720}
    actual_probe = Counter(
        row["split"] for row in plan if row["media_role"] in {"live_probe_video", "replay_probe_video"}
    )
    if actual_probe == Counter(expected_probe):
        audit.pass_("capture_plan:probe_clip_counts", dict(actual_probe))
    else:
        audit.fail("capture_plan:probe_clip_counts", {"expected": expected_probe, "actual": dict(actual_probe)})

    per_target_bad: dict[str, Any] = {}
    for target in target_rows:
        device_id = target["device_id"]
        counts = Counter(
            row["media_role"] for row in plan
            if row["claimed_target_device_id"] == device_id
        )
        expected = {
            "enrollment_still": 50, "enrollment_natural_still": 20,
            "calibration_still": 6, "calibration_video": 6,
            "drift_calibration_still": 6, "drift_calibration_video": 6,
            "live_probe_video": 12, "replay_probe_video": 24,
        }
        if any(counts[key] != value for key, value in expected.items()):
            per_target_bad[device_id] = {"expected": expected, "actual": dict(counts)}
    if per_target_bad:
        audit.fail("capture_plan:per_target_matrix", per_target_bad)
    else:
        audit.pass_("capture_plan:per_target_matrix", {"targets": len(target_rows)})

    replay_errors: list[str] = []
    for row in plan:
        if row["media_role"] != "replay_probe_video":
            continue
        source = plan_map.get(row["source_plan_id"])
        claimed = device_map.get(row["claimed_target_device_id"])
        recorder = device_map.get(row["actual_capture_device_id"])
        display = device_map.get(row["display_device_id"])
        if source is None or source["media_role"] != "live_probe_video":
            replay_errors.append(f"{row['plan_id']}: invalid live source")
        elif source["claimed_target_device_id"] != row["claimed_target_device_id"]:
            replay_errors.append(f"{row['plan_id']}: claimed/source mismatch")
        if claimed is None or recorder is None or recorder["role"] != "target_camera":
            replay_errors.append(f"{row['plan_id']}: invalid target/recorder")
        elif claimed["device_id"] == recorder["device_id"] or claimed["pair_id"] != recorder["pair_id"]:
            replay_errors.append(f"{row['plan_id']}: recorder is not same-model mate")
        if display is None or display["role"] != "display" or display["pair_id"] != row["pair_id"]:
            replay_errors.append(f"{row['plan_id']}: display not pair-exclusive")
    if replay_errors:
        audit.fail("capture_plan:replay_lineage_and_mate_recorder", replay_errors[:50])
    else:
        audit.pass_("capture_plan:replay_lineage_and_mate_recorder", role_counts.get(("sealed_test", "replay_probe_video"), 0))

    trial_ids = {row["trial_id"] for row in trials}
    key_ids = {row["trial_id"] for row in trial_key}
    probe_plan_ids = {row["plan_id"] for row in plan if row["media_role"] in {"live_probe_video", "replay_probe_video"}}
    trial_probe_ids = {row["probe_plan_id"] for row in trials}
    expected_primary = {"dev": 90, "sealed_test": 180}
    actual_primary = Counter(row["split"] for row in trials if row["is_primary"].lower() == "true")
    if trial_ids == key_ids and trial_probe_ids == probe_plan_ids and actual_primary == Counter(expected_primary):
        audit.pass_("trials:complete_prefrozen_plan", {"trials": len(trials), "primary": dict(actual_primary)})
    else:
        audit.fail("trials:complete_prefrozen_plan", {
            "trial_key_symmetric_difference": len(trial_ids ^ key_ids),
            "probe_symmetric_difference": len(trial_probe_ids ^ probe_plan_ids),
            "primary": dict(actual_primary),
        })

    # Pair-exclusive assets guarantee connected components equal the physical pairs.
    asset_pairs: dict[str, set[str]] = defaultdict(set)
    for row in devices:
        asset_pairs[row["device_id"]].add(row["pair_id"])
    for row in operators:
        asset_pairs[row["operator_id"]].add(row["pair_id"])
    for row in subjects:
        asset_pairs[row["subject_id"]].add(row["pair_id"])
    cross_assets = {asset: sorted(pairs_) for asset, pairs_ in asset_pairs.items() if len(pairs_) > 1}
    if cross_assets:
        audit.fail("independence:no_asset_crosses_pair", cross_assets)
    else:
        audit.pass_("independence:analysis_components", {"dev": 5, "sealed_test": 10, "unit": "same_model_physical_pair"})

    if captures:
        audit_physical_data(root, config, audit, devices, operators, subjects, sessions, plan, captures, registrations)
    else:
        audit.pending("physical:capture_manifest", "captures.csv contains no physical files")
        audit.pending("physical:serial_hmac_inventory", "populate HMAC-SHA256 identifiers without storing raw serials/key")
        audit.pending("physical:session_timestamps", "record two sessions 7–14 days apart")
        audit.pending("physical:file_hashes_and_ffprobe", "capture native files, hash bytes, and probe media metadata")
        audit.pending("physical:registration_records", "estimate Session-A transforms without PRNU or labels")
        audit.pending("freeze:development_then_sealed", "finish 10-device development phase and sign freeze before sealed capture")

    return {
        "devices": devices, "operators": operators, "subjects": subjects,
        "sessions": sessions, "plan": plan, "captures": captures,
        "registrations": registrations, "trials": trials, "trial_key": trial_key,
        "scores": scores,
    }


def audit_physical_data(
    root: Path, config: dict[str, Any], audit: Audit,
    devices: list[dict[str, str]], operators: list[dict[str, str]], subjects: list[dict[str, str]],
    sessions: list[dict[str, str]], plan: list[dict[str, str]], captures: list[dict[str, str]],
    registrations: list[dict[str, str]],
) -> None:
    plan_map = {row["plan_id"]: row for row in plan}
    device_map = {row["device_id"]: row for row in devices}
    capture_plan_ids = {row["plan_id"] for row in captures}
    expected_plan_ids = set(plan_map)
    if capture_plan_ids == expected_plan_ids and len(captures) == len(plan):
        audit.pass_("physical:all_planned_files_present", len(captures))
    else:
        audit.fail("physical:all_planned_files_present", {
            "missing": len(expected_plan_ids - capture_plan_ids), "unexpected": len(capture_plan_ids - expected_plan_ids),
            "capture_rows": len(captures), "plan_rows": len(plan),
        })

    hmac_errors = [row["device_id"] for row in devices if not HEX64.fullmatch(row["serial_hmac_sha256"])]
    hmac_duplicates = duplicate_values(devices, "serial_hmac_sha256")
    if hmac_errors or hmac_duplicates:
        audit.fail("physical:serial_hmac_inventory", {"invalid": hmac_errors, "duplicates": hmac_duplicates})
    else:
        audit.pass_("physical:serial_hmac_inventory", len(devices))

    consent_errors = [row["operator_id"] for row in operators if not row["consent_record_id"]]
    consent_errors += [row["subject_id"] for row in subjects if not row["consent_record_id"] or row["adult_confirmed"].lower() != "true"]
    if consent_errors:
        audit.fail("physical:consent_records", consent_errors)
    else:
        audit.pass_("physical:consent_records", len(operators) + len(subjects))

    session_errors: list[str] = []
    by_target: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in sessions:
        by_target[row["target_device_id"]][row["session_label"]] = row
    for target, rows in by_target.items():
        try:
            a = parse_utc(rows["A"]["capture_start_utc"])
            b = parse_utc(rows["B"]["capture_start_utc"])
            hours = (b - a).total_seconds() / 3600
            if not config["session_rules"]["minimum_separation_hours"] <= hours <= config["session_rules"]["maximum_separation_hours"]:
                session_errors.append(f"{target}: separation {hours:.1f} h")
            for label in ("A", "B"):
                row = rows[label]
                if row["restart_completed"].lower() != "true" or parse_utc(row["restart_utc"]) >= parse_utc(row["capture_start_utc"]):
                    session_errors.append(f"{target}-{label}: invalid restart")
        except (KeyError, ValueError) as exc:
            session_errors.append(f"{target}: {exc}")
    if session_errors:
        audit.fail("physical:session_timing_and_restart", session_errors)
    else:
        audit.pass_("physical:session_timing_and_restart", len(by_target))

    capture_errors: list[str] = []
    seen_hashes: set[str] = set()
    capture_map = {row["capture_id"]: row for row in captures}
    for row in captures:
        planned = plan_map.get(row["plan_id"])
        if planned is None:
            capture_errors.append(f"{row['capture_id']}: unplanned plan_id")
            continue
        immutable = [
            "split", "pair_id", "session_id", "claimed_target_device_id", "actual_capture_device_id",
            "media_role", "media_type", "content_instance_id", "content_template_id", "condition_id",
            "operator_id", "subject_id", "location_id", "display_device_id", "camera_facing", "lens_id",
            "stabilization_mode", "lighting_class",
        ]
        changed = [field for field in immutable if row[field] != planned[field]]
        if changed:
            capture_errors.append(f"{row['capture_id']}: plan fields changed {changed}")
        if row["is_native"].lower() != "true" or row["derivative_of_capture_id"]:
            capture_errors.append(f"{row['capture_id']}: original must be native and parentless")
        file_hash = row["file_sha256"]
        if not HEX64.fullmatch(file_hash) or file_hash in seen_hashes:
            capture_errors.append(f"{row['capture_id']}: invalid/duplicate SHA-256")
        seen_hashes.add(file_hash)
        media_path = root / row["relative_path"]
        if not media_path.is_file():
            capture_errors.append(f"{row['capture_id']}: file missing {row['relative_path']}")
        elif sha256_file(media_path) != file_hash:
            capture_errors.append(f"{row['capture_id']}: byte hash mismatch")
        if row["media_type"] == "video" and any(not row[field] for field in ("container", "codec", "width_px", "height_px", "fps_num", "fps_den", "frame_count", "duration_ms", "metadata_probe_version")):
            capture_errors.append(f"{row['capture_id']}: incomplete probed video metadata")
        if row["media_role"] == "replay_probe_video":
            if not row["source_capture_id"] or row["source_capture_id"] not in capture_map:
                capture_errors.append(f"{row['capture_id']}: replay source capture unresolved")
            if row["actual_capture_device_id"] == row["claimed_target_device_id"]:
                capture_errors.append(f"{row['capture_id']}: replay recorder equals claimed target")
            if device_map[row["actual_capture_device_id"]]["pair_id"] != row["pair_id"]:
                capture_errors.append(f"{row['capture_id']}: replay recorder crosses pair")
    if capture_errors:
        audit.fail("physical:capture_integrity", capture_errors[:200])
    else:
        audit.pass_("physical:capture_integrity", len(captures))

    required_registration = len([row for row in devices if row["role"] == "target_camera"]) * 2
    registration_errors = []
    for row in registrations:
        if row["estimated_without_prnu"].lower() != "true" or row["estimated_without_labels"].lower() != "true":
            registration_errors.append(f"{row['registration_id']}: leakage declarations are not true")
        if row["session_id"].endswith("-SB"):
            registration_errors.append(f"{row['registration_id']}: Session-B transform cannot update primary")
        if row["transform_type"] != "orientation_preserving_similarity":
            registration_errors.append(f"{row['registration_id']}: wrong transform")
        if row["status"] not in {"PASS", "REGISTRATION_GATE_FAILED"}:
            registration_errors.append(f"{row['registration_id']}: unknown status")
    if len(registrations) != required_registration or registration_errors:
        audit.fail("physical:session_a_registration_records", {"expected": required_registration, "actual": len(registrations), "errors": registration_errors})
    else:
        audit.pass_("physical:session_a_registration_records", len(registrations))

    freeze_path = root / "freeze_record.json"
    if not freeze_path.exists():
        audit.fail("freeze:signed_record", "freeze_record.json missing")
    else:
        freeze = json.loads(freeze_path.read_text())
        required = [
            "freeze_utc", "development_manifest_sha256", "registration_code_sha256",
            "registration_config_sha256", "analysis_code_sha256", "operator_signature",
        ]
        missing = [key for key in required if not freeze.get(key)]
        if missing:
            audit.fail("freeze:signed_record", {"missing": missing})
        else:
            audit.pass_("freeze:signed_record", freeze["freeze_utc"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--require-physical-ready", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    config = yaml.safe_load((root / "study_config.yaml").read_text())
    audit = Audit()
    data = audit_static_templates(root, config, audit)
    schema_valid = not audit.failures
    physical_ready = schema_valid and bool(data["captures"]) and not audit.pending_items
    if audit.failures:
        status = "FAIL"
    elif physical_ready:
        status = "PHYSICAL_DATA_READY_FOR_FROZEN_SCORING"
    else:
        status = "SOFTWARE_READY_AWAITING_PHYSICAL_CAPTURE"
    result = {
        "status": status,
        "protocol_version": config["protocol_version"],
        "schema_valid": schema_valid,
        "physical_ready": physical_ready,
        "counts": {
            "checks_passed": sum(check["status"] == "PASS" for check in audit.checks),
            "checks_pending": len(audit.pending_items),
            "checks_failed": len(audit.failures),
        },
        "checks": audit.checks,
    }
    encoded = json.dumps(result, indent=2, sort_keys=True)
    print(encoded)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n")
    if audit.failures or (args.require_physical_ready and not physical_ready):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
