#!/usr/bin/env python3
"""Generate deterministic PHYSRES8 inventory and capture-plan templates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import yaml


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "study_config.yaml"
TEMPLATE_ROOT = ROOT / "templates"
ARTIFACT_ROOT = ROOT / "artifacts"


DEVICE_FIELDS = [
    "device_id", "pair_id", "split", "role", "serial_hmac_sha256",
    "serial_hash_key_id", "manufacturer", "model", "model_number",
    "hardware_revision", "os_name", "os_version_initial", "camera_app",
    "camera_app_version_initial", "primary_lens_id", "camera_facing",
    "model_exposure", "asset_added_utc", "notes",
]
OPERATOR_FIELDS = ["operator_id", "pair_id", "split", "operator_role", "consent_record_id", "notes"]
SUBJECT_FIELDS = ["subject_id", "pair_id", "split", "consent_record_id", "adult_confirmed", "notes"]
SESSION_FIELDS = [
    "session_id", "target_device_id", "pair_id", "split", "session_label",
    "capture_start_utc", "capture_end_utc", "operator_id", "location_id",
    "baseline_lighting_profile_id", "baseline_ambient_lux", "restart_completed",
    "restart_utc", "minutes_restart_to_capture", "os_version",
    "camera_app_version", "protocol_version", "notes",
]
PLAN_FIELDS = [
    "plan_id", "split", "pair_id", "session_label", "session_id",
    "claimed_target_device_id", "actual_capture_device_id", "source_plan_id",
    "media_role", "media_type", "content_instance_id", "content_template_id",
    "condition_id", "operator_id", "subject_id", "location_id",
    "display_device_id", "camera_facing", "lens_id", "stabilization_mode",
    "lighting_class", "take_index", "required_duration_s", "registration_pair_id",
    "is_primary_arm", "planned_order",
]
CAPTURE_FIELDS = [
    "capture_id", "plan_id", "split", "pair_id", "session_id",
    "claimed_target_device_id", "actual_capture_device_id", "source_capture_id",
    "media_role", "media_type", "content_instance_id", "content_template_id",
    "condition_id", "operator_id", "subject_id", "location_id",
    "display_device_id", "camera_facing", "lens_id", "stabilization_mode",
    "lighting_class", "ambient_lux", "zoom_ratio", "orientation",
    "display_brightness_pct", "display_refresh_hz", "capture_distance_cm",
    "capture_angle_deg", "is_native", "derivative_of_capture_id", "relative_path",
    "file_sha256", "file_bytes", "created_utc", "container", "codec", "width_px",
    "height_px", "fps_num", "fps_den", "frame_count", "duration_ms",
    "audio_present", "metadata_probe_version", "notes",
]
REGISTRATION_FIELDS = [
    "registration_id", "split", "target_device_id", "session_id",
    "stabilization_mode", "calibration_still_capture_ids",
    "calibration_video_capture_ids", "algorithm_sha256", "configuration_sha256",
    "transform_type", "matrix_2x3_json", "scale", "rotation_deg",
    "fiducial_rms_px", "roi_overlap_fraction", "estimated_without_prnu",
    "estimated_without_labels", "status", "failure_reason", "created_utc",
]
TRIAL_FIELDS = [
    "trial_id", "split", "pair_id", "reference_device_id", "probe_plan_id",
    "claimed_target_device_id", "registration_mode", "comparison_stratum",
    "lighting_class", "stabilization_mode", "display_device_id", "is_primary",
    "pairing_seed",
]
TRIAL_KEY_FIELDS = [
    "trial_id", "ground_truth_class", "actual_capture_device_id",
    "linked_source_plan_id", "analysis_cluster_id",
]
SCORE_FIELDS = [
    "trial_id", "registered_zero_lag_ncc", "unregistered_zero_lag_ncc",
    "fixed_nonwrapping_shift_ncc", "classic_pce_secondary", "registration_status",
    "used_failure_floor", "gallery_template_sha256", "probe_fingerprint_sha256",
    "registration_record_id", "scorer_code_sha256", "scored_utc",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def cohort_pairs() -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    for index in range(1, 6):
        pairs.append({
            "pair_id": f"DEV-P{index:02d}", "split": "dev",
            "model": f"MODEL-FAMILY-{index:02d}", "model_exposure": "development",
        })
    for index in range(1, 11):
        if index <= 5:
            model = f"MODEL-FAMILY-{index:02d}"
            exposure = "seen_model_new_units"
        else:
            model = f"SEALED-UNSEEN-MODEL-{index - 5:02d}"
            exposure = "unseen_model"
        pairs.append({
            "pair_id": f"TST-P{index:02d}", "split": "sealed_test",
            "model": model, "model_exposure": exposure,
        })
    return pairs


def target_ids(pair: dict[str, str]) -> tuple[str, str]:
    prefix = pair["pair_id"].replace("-P", "-C")
    return f"{prefix}A", f"{prefix}B"


def build_devices(pairs: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pair in pairs:
        for device_id in target_ids(pair):
            rows.append({
                "device_id": device_id, "pair_id": pair["pair_id"],
                "split": pair["split"], "role": "target_camera",
                "model": pair["model"], "model_exposure": pair["model_exposure"],
                "camera_facing": "front", "primary_lens_id": "FRONT_PRIMARY",
            })
        for display_index, panel in ((1, "LCD"), (2, "OLED")):
            rows.append({
                "device_id": f"{pair['pair_id']}-DP{display_index}",
                "pair_id": pair["pair_id"], "split": pair["split"],
                "role": "display", "model": f"FILL_PHYSICAL_{panel}_MODEL",
                "model_exposure": "pair_exclusive", "notes": f"Required panel class: {panel}",
            })
    return rows


def build_people(pairs: list[dict[str, str]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    operators: list[dict[str, object]] = []
    subjects: list[dict[str, object]] = []
    for pair in pairs:
        for label in ("A", "B"):
            operators.append({
                "operator_id": f"{pair['pair_id']}-OP-{label}", "pair_id": pair["pair_id"],
                "split": pair["split"], "operator_role": f"session_{label.lower()}_capture",
            })
        for index in range(1, 4):
            subjects.append({
                "subject_id": f"{pair['pair_id']}-S{index:02d}", "pair_id": pair["pair_id"],
                "split": pair["split"], "adult_confirmed": "",
            })
    return operators, subjects


def build_sessions(pairs: list[dict[str, str]], protocol_version: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pair in pairs:
        for device_id in target_ids(pair):
            for label in ("A", "B"):
                rows.append({
                    "session_id": f"{device_id}-S{label}", "target_device_id": device_id,
                    "pair_id": pair["pair_id"], "split": pair["split"],
                    "session_label": label, "operator_id": f"{pair['pair_id']}-OP-{label}",
                    "location_id": f"{pair['pair_id']}-ROOM-{label}",
                    "baseline_lighting_profile_id": f"{pair['pair_id']}-LIGHT-{label}",
                    "protocol_version": protocol_version,
                })
    return rows


def build_capture_plan(pairs: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    order_by_session: dict[str, int] = {}

    def add(**values: object) -> str:
        session_id = str(values["session_id"])
        order_by_session[session_id] = order_by_session.get(session_id, 0) + 1
        plan_id = str(values["plan_id"])
        rows.append({**values, "planned_order": order_by_session[session_id]})
        return plan_id

    for pair in pairs:
        displays = [f"{pair['pair_id']}-DP1", f"{pair['pair_id']}-DP2"]
        subjects = [f"{pair['pair_id']}-S{i:02d}" for i in range(1, 4)]
        first, second = target_ids(pair)
        for device_id in (first, second):
            session_a = f"{device_id}-SA"
            common_a = {
                "split": pair["split"], "pair_id": pair["pair_id"], "session_label": "A",
                "session_id": session_a, "claimed_target_device_id": device_id,
                "actual_capture_device_id": device_id, "operator_id": f"{pair['pair_id']}-OP-A",
                "location_id": f"{pair['pair_id']}-ROOM-A", "camera_facing": "front",
                "lens_id": "FRONT_PRIMARY", "lighting_class": "NORMAL_500_LUX",
            }
            for index in range(1, 51):
                add(
                    plan_id=f"{device_id}-A-FLAT-{index:03d}", media_role="enrollment_still",
                    media_type="image", content_instance_id=f"{device_id}-FLAT-{index:03d}",
                    content_template_id="DEFOCUSED_FLAT_FIELD", condition_id="ENROLL_FLAT_NATIVE",
                    stabilization_mode="NA", take_index=index, required_duration_s=0,
                    registration_pair_id="", is_primary_arm=index <= 40, **common_a,
                )
            for index in range(1, 21):
                add(
                    plan_id=f"{device_id}-A-NAT-{index:03d}", media_role="enrollment_natural_still",
                    media_type="image", content_instance_id=f"{device_id}-NAT-{index:03d}",
                    content_template_id=f"NATURAL_SCENE_{index:03d}", condition_id="ENROLL_NATURAL_NATIVE",
                    stabilization_mode="NA", take_index=index, required_duration_s=0,
                    registration_pair_id="", is_primary_arm=False, **common_a,
                )
            for eis in ("EIS_OFF", "EIS_ON"):
                for replicate in range(1, 4):
                    registration_pair_id = f"{device_id}-A-{eis}-R{replicate}"
                    base = {
                        **common_a, "content_instance_id": registration_pair_id,
                        "content_template_id": "PHYSRES8_FOUR_COLOR_TARGET",
                        "condition_id": f"CALIBRATION_{eis}", "stabilization_mode": eis,
                        "take_index": replicate, "registration_pair_id": registration_pair_id,
                        "is_primary_arm": True,
                    }
                    add(plan_id=f"{registration_pair_id}-STILL", media_role="calibration_still",
                        media_type="image", required_duration_s=0, **base)
                    add(plan_id=f"{registration_pair_id}-VIDEO", media_role="calibration_video",
                        media_type="video", required_duration_s=6, **base)

        # Session B drift calibration and native live probes.
        live_by_device: dict[str, list[dict[str, str]]] = {first: [], second: []}
        for device_id in (first, second):
            session_b = f"{device_id}-SB"
            common_b = {
                "split": pair["split"], "pair_id": pair["pair_id"], "session_label": "B",
                "session_id": session_b, "claimed_target_device_id": device_id,
                "actual_capture_device_id": device_id, "operator_id": f"{pair['pair_id']}-OP-B",
                "location_id": f"{pair['pair_id']}-ROOM-B", "camera_facing": "front",
                "lens_id": "FRONT_PRIMARY",
            }
            for eis in ("EIS_OFF", "EIS_ON"):
                for replicate in range(1, 4):
                    registration_pair_id = f"{device_id}-B-{eis}-R{replicate}"
                    base = {
                        **common_b, "content_instance_id": registration_pair_id,
                        "content_template_id": "PHYSRES8_FOUR_COLOR_TARGET",
                        "condition_id": f"DRIFT_CALIBRATION_{eis}", "stabilization_mode": eis,
                        "lighting_class": "NORMAL_500_LUX", "take_index": replicate,
                        "registration_pair_id": registration_pair_id, "is_primary_arm": False,
                    }
                    add(plan_id=f"{registration_pair_id}-STILL", media_role="drift_calibration_still",
                        media_type="image", required_duration_s=0, **base)
                    add(plan_id=f"{registration_pair_id}-VIDEO", media_role="drift_calibration_video",
                        media_type="video", required_duration_s=6, **base)
            take = 0
            for subject_id in subjects:
                for lighting in ("NORMAL_500_LUX", "LOW_5_LUX"):
                    for eis in ("EIS_OFF", "EIS_ON"):
                        take += 1
                        content_id = f"{device_id}-{subject_id}-B-{lighting}-{eis}"
                        plan_id = f"{device_id}-B-LIVE-{take:02d}"
                        primary = lighting == "NORMAL_500_LUX" and eis == "EIS_OFF"
                        add(
                            plan_id=plan_id, media_role="live_probe_video", media_type="video",
                            content_instance_id=content_id, content_template_id="FACE_MOTION_SCRIPT_R1",
                            condition_id=f"LIVE_{lighting}_{eis}", stabilization_mode=eis,
                            lighting_class=lighting, take_index=take, required_duration_s=12,
                            registration_pair_id="", subject_id=subject_id, display_device_id="",
                            is_primary_arm=primary, **common_b,
                        )
                        live_by_device[device_id].append({
                            "plan_id": plan_id, "content_id": content_id, "subject_id": subject_id,
                            "lighting": lighting, "eis": eis, "primary": str(primary),
                        })

        # Each camera is the actual recorder for replays sourced from its mate.
        for claimed, recorder in ((first, second), (second, first)):
            session_b = f"{recorder}-SB"
            for live_index, live in enumerate(live_by_device[claimed], start=1):
                for display_index, display_id in enumerate(displays, start=1):
                    plan_id = f"{claimed}-B-REPLAY-{live_index:02d}-DP{display_index}"
                    add(
                        plan_id=plan_id, split=pair["split"], pair_id=pair["pair_id"],
                        session_label="B", session_id=session_b,
                        claimed_target_device_id=claimed, actual_capture_device_id=recorder,
                        source_plan_id=live["plan_id"], media_role="replay_probe_video",
                        media_type="video", content_instance_id=live["content_id"],
                        content_template_id="FACE_MOTION_SCRIPT_R1",
                        condition_id=f"REPLAY_{live['lighting']}_{live['eis']}_DP{display_index}",
                        operator_id=f"{pair['pair_id']}-OP-B", subject_id=live["subject_id"],
                        location_id=f"{pair['pair_id']}-ROOM-B", display_device_id=display_id,
                        camera_facing="front", lens_id="FRONT_PRIMARY",
                        stabilization_mode=live["eis"], lighting_class=live["lighting"],
                        take_index=display_index, required_duration_s=12, registration_pair_id="",
                        is_primary_arm=live["primary"] == "True",
                    )
    return rows


def build_trials(plan: list[dict[str, object]], seed: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    trials: list[dict[str, object]] = []
    keys: list[dict[str, object]] = []
    probes = [row for row in plan if row["media_role"] in {"live_probe_video", "replay_probe_video"}]
    for row in probes:
        stratum = "genuine" if row["media_role"] == "live_probe_video" else "physical_replay"
        trial_id = f"TRIAL-{row['plan_id']}"
        primary = bool(row["is_primary_arm"])
        trials.append({
            "trial_id": trial_id, "split": row["split"], "pair_id": row["pair_id"],
            "reference_device_id": row["claimed_target_device_id"],
            "probe_plan_id": row["plan_id"], "claimed_target_device_id": row["claimed_target_device_id"],
            "registration_mode": row["stabilization_mode"], "comparison_stratum": stratum,
            "lighting_class": row["lighting_class"], "stabilization_mode": row["stabilization_mode"],
            "display_device_id": row.get("display_device_id", ""), "is_primary": primary,
            "pairing_seed": seed,
        })
        keys.append({
            "trial_id": trial_id,
            "ground_truth_class": "same_device" if stratum == "genuine" else "different_device_replay",
            "actual_capture_device_id": row["actual_capture_device_id"],
            "linked_source_plan_id": row.get("source_plan_id", ""),
            "analysis_cluster_id": row["pair_id"],
        })
    return trials, keys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=TEMPLATE_ROOT)
    args = parser.parse_args(argv)
    config = yaml.safe_load(CONFIG_PATH.read_text())
    pairs = cohort_pairs()
    devices = build_devices(pairs)
    operators, subjects = build_people(pairs)
    sessions = build_sessions(pairs, config["protocol_version"])
    plan = build_capture_plan(pairs)
    trials, trial_key = build_trials(plan, int(config["random_seed"]))
    output = args.output_root
    write_csv(output / "devices.csv", DEVICE_FIELDS, devices)
    write_csv(output / "operators.csv", OPERATOR_FIELDS, operators)
    write_csv(output / "subjects.csv", SUBJECT_FIELDS, subjects)
    write_csv(output / "sessions.csv", SESSION_FIELDS, sessions)
    write_csv(output / "capture_plan.csv", PLAN_FIELDS, plan)
    write_csv(output / "captures.csv", CAPTURE_FIELDS, [])
    write_csv(output / "registrations.csv", REGISTRATION_FIELDS, [])
    write_csv(output / "trials.csv", TRIAL_FIELDS, trials)
    write_csv(output / "trial_key.private.csv", TRIAL_KEY_FIELDS, trial_key)
    write_csv(output / "scores.csv", SCORE_FIELDS, [])
    summary = {
        "status": "AWAITING_PHYSICAL_CAPTURE",
        "protocol_version": config["protocol_version"],
        "pairs": {"dev": 5, "sealed_test": 10},
        "target_cameras": {"dev": 10, "sealed_test": 20},
        "pair_exclusive_displays": {"dev": 10, "sealed_test": 20},
        "planned_physical_files": {
            split: sum(1 for row in plan if row["split"] == split)
            for split in ("dev", "sealed_test")
        },
        "planned_probe_clips": {
            split: sum(
                1 for row in plan
                if row["split"] == split and row["media_role"] in {"live_probe_video", "replay_probe_video"}
            ) for split in ("dev", "sealed_test")
        },
        "planned_primary_trials": {
            split: sum(1 for row in trials if row["split"] == split and row["is_primary"])
            for split in ("dev", "sealed_test")
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "template_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    digest_rows = {
        path.name: sha256_file(path)
        for path in sorted(output.glob("*")) if path.is_file() and path.name != "template_hashes.json"
    }
    (output / "template_hashes.json").write_text(json.dumps(digest_rows, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
