#!/usr/bin/env python3
"""Manifest-driven PHYSRES8 gallery preparation and frozen physical scoring.

The command refuses to score an empty template.  With populated physical
manifests it prepares one Session-A gallery per target/EIS mode, then scores
every declared trial without probe-specific registration or spatial search.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from generate_package import REGISTRATION_FIELDS, SCORE_FIELDS
from prnu_extractor import (
    DECODE_CROP_SIZE,
    decode_video_frame_rgb,
    extract_fixed_video_residuals,
    read_still_rgb,
    select_and_extract_enrollment,
    sha256_array,
    source_crop_for_target_roi,
    synthetic_self_test as extractor_self_test,
)
from registration import (
    ROI_SIZE,
    RegistrationDiagnostics,
    central_roi_slices,
    estimate_rgb_registration_replicates,
    make_synthetic_target,
    score_registered_frame_sequence,
    score_unregistered_frame_sequence,
    synthetic_self_test as registration_self_test,
    warp_source_to_target,
)


ROOT = Path(__file__).resolve().parent
PROTOCOL_VERSION = "PHYSRES8-SCORER-R1"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def combined_code_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for name in ("registration.py", "prnu_extractor.py", "physical_scorer.py", "study_config.yaml"):
        digest.update(name.encode())
        digest.update(bytes.fromhex(sha256_file(root / name)))
    return digest.hexdigest()


def physical_path(root: Path, capture: dict[str, str]) -> Path:
    path = root / capture["relative_path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    if capture["file_sha256"] and sha256_file(path) != capture["file_sha256"]:
        raise RuntimeError(f"Byte hash mismatch for {capture['capture_id']}")
    return path


def join_plan_captures(root: Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    plan = {row["plan_id"]: row for row in read_rows(root / "templates" / "capture_plan.csv")}
    captures = read_rows(root / "templates" / "captures.csv")
    if not captures:
        raise RuntimeError("No physical captures: populate templates/captures.csv first")
    by_plan: dict[str, dict[str, str]] = {}
    for capture in captures:
        plan_id = capture["plan_id"]
        if plan_id not in plan:
            raise RuntimeError(f"Unplanned capture {capture['capture_id']}: {plan_id}")
        if plan_id in by_plan:
            raise RuntimeError(f"Duplicate capture for plan {plan_id}")
        by_plan[plan_id] = capture
    missing = set(plan) - set(by_plan)
    if missing:
        raise RuntimeError(f"Physical manifest is incomplete: {len(missing)} planned files missing")
    return plan, by_plan


def diagnostics_from_json(payload: str) -> RegistrationDiagnostics:
    return RegistrationDiagnostics(**json.loads(payload))


def prepare_galleries(root: Path, split: str, artifact_root: Path) -> tuple[list[dict[str, object]], dict[tuple[str, str], Path]]:
    plan, captures = join_plan_captures(root)
    devices = [
        row for row in read_rows(root / "templates" / "devices.csv")
        if row["role"] == "target_camera" and row["split"] == split
    ]
    registration_rows: list[dict[str, object]] = []
    gallery_paths: dict[tuple[str, str], Path] = {}
    algorithm_hash = sha256_file(root / "registration.py")
    configuration_hash = sha256_file(root / "study_config.yaml")
    gallery_root = artifact_root / "galleries"
    gallery_root.mkdir(parents=True, exist_ok=True)

    for device in devices:
        device_id = device["device_id"]
        enrollment_plan = sorted(
            [row for row in plan.values() if row["claimed_target_device_id"] == device_id and row["media_role"] == "enrollment_still"],
            key=lambda row: int(row["take_index"]),
        )
        enrollment_paths = [physical_path(root, captures[row["plan_id"]]) for row in enrollment_plan]
        for eis in ("EIS_OFF", "EIS_ON"):
            still_plan = sorted(
                [row for row in plan.values() if row["claimed_target_device_id"] == device_id and row["media_role"] == "calibration_still" and row["stabilization_mode"] == eis],
                key=lambda row: int(row["take_index"]),
            )
            video_plan = sorted(
                [row for row in plan.values() if row["claimed_target_device_id"] == device_id and row["media_role"] == "calibration_video" and row["stabilization_mode"] == eis],
                key=lambda row: int(row["take_index"]),
            )
            if len(still_plan) != 3 or len(video_plan) != 3:
                raise RuntimeError(f"{device_id}/{eis}: expected three calibration pairs")
            still_images = [
                read_still_rgb(physical_path(root, captures[row["plan_id"]]))
                for row in still_plan
            ]
            video_frames = [
                decode_video_frame_rgb(physical_path(root, captures[row["plan_id"]]), 3.0)
                for row in video_plan
            ]
            if len({image.shape for image in still_images}) != 1 or len({frame.shape for frame in video_frames}) != 1:
                raise RuntimeError(f"{device_id}/{eis}: calibration dimensions vary")
            matrix, diagnostics, evidence = estimate_rgb_registration_replicates(still_images, video_frames)
            source_shape = still_images[0].shape[:2]
            video_shape = video_frames[0].shape[:2]
            center_size = DECODE_CROP_SIZE
            sy, sx = central_roi_slices(source_shape, center_size)
            center_box = (int(sx.start), int(sy.start), int(sx.stop), int(sy.stop))
            unregistered_fingerprint, unregistered_qc = select_and_extract_enrollment(
                enrollment_paths, crop_box_xyxy=center_box, required=40
            )
            if diagnostics.passed_geometry_gate:
                crop_box, local_matrix = source_crop_for_target_roi(matrix, source_shape, video_shape)
                registered_fingerprint, registered_qc = select_and_extract_enrollment(
                    enrollment_paths, crop_box_xyxy=crop_box, required=40
                )
            else:
                crop_box = center_box
                local_matrix = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                registered_fingerprint = np.zeros_like(unregistered_fingerprint)
                registered_qc = {
                    "selected_count": 0, "selected_paths": [], "qc": [],
                    "crop_box_xyxy": list(crop_box),
                    "fingerprint_sha256": sha256_array(registered_fingerprint),
                    "failure_placeholder": True,
                }
            gallery_path = gallery_root / f"{device_id}_{eis}.npz"
            diagnostics_json = json.dumps(asdict(diagnostics), sort_keys=True)
            evidence_json = json.dumps(evidence, sort_keys=True)
            qc_json = json.dumps(
                {"registered": registered_qc, "unregistered": unregistered_qc}, sort_keys=True
            )
            np.savez_compressed(
                gallery_path,
                registered_fingerprint=registered_fingerprint,
                unregistered_fingerprint=unregistered_fingerprint,
                matrix_local_source_to_native_video=local_matrix,
                video_native_shape=np.asarray(video_shape, dtype=np.int64),
                diagnostics_json=np.asarray(diagnostics_json),
                evidence_json=np.asarray(evidence_json),
                qc_json=np.asarray(qc_json),
                registered_fingerprint_sha256=np.asarray(sha256_array(registered_fingerprint)),
                unregistered_fingerprint_sha256=np.asarray(sha256_array(unregistered_fingerprint)),
            )
            gallery_paths[(device_id, eis)] = gallery_path
            registration_rows.append({
                "registration_id": f"REG-{device_id}-{eis}", "split": split,
                "target_device_id": device_id, "session_id": f"{device_id}-SA",
                "stabilization_mode": eis,
                "calibration_still_capture_ids": ";".join(captures[row["plan_id"]]["capture_id"] for row in still_plan),
                "calibration_video_capture_ids": ";".join(captures[row["plan_id"]]["capture_id"] for row in video_plan),
                "algorithm_sha256": algorithm_hash, "configuration_sha256": configuration_hash,
                "transform_type": "orientation_preserving_similarity",
                "matrix_2x3_json": json.dumps(local_matrix.tolist(), separators=(",", ":")),
                "scale": diagnostics.scale, "rotation_deg": diagnostics.rotation_deg,
                "fiducial_rms_px": diagnostics.fiducial_rms_px,
                "roi_overlap_fraction": "", "estimated_without_prnu": True,
                "estimated_without_labels": True,
                "status": "PASS" if diagnostics.passed_geometry_gate else "REGISTRATION_GATE_FAILED",
                "failure_reason": "" if diagnostics.passed_geometry_gate else "FROZEN_GEOMETRY_OR_STABILITY_GATE",
                "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            })
    write_rows(artifact_root / f"registrations_{split}.csv", REGISTRATION_FIELDS, registration_rows)
    return registration_rows, gallery_paths


def score_split(
    root: Path,
    split: str,
    artifact_root: Path,
    *,
    failure_floor: float | None,
) -> Path:
    plan, captures = join_plan_captures(root)
    registration_rows, gallery_paths = prepare_galleries(root, split, artifact_root)
    registration_map = {
        (str(row["target_device_id"]), str(row["stabilization_mode"])): row
        for row in registration_rows
    }
    trials = [row for row in read_rows(root / "templates" / "trials.csv") if row["split"] == split]
    scorer_hash = combined_code_hash(root)
    score_rows: list[dict[str, object]] = []
    cache_root = artifact_root / "probe_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    for index, trial in enumerate(trials, start=1):
        device_id = trial["reference_device_id"]
        eis = trial["stabilization_mode"]
        registration_row = registration_map[(device_id, eis)]
        gallery_path = gallery_paths[(device_id, eis)]
        probe_capture = captures[trial["probe_plan_id"]]
        probe_path = physical_path(root, probe_capture)
        cache_path = cache_root / f"{probe_capture['capture_id']}.npz"
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=False)
            residuals = cached["residuals"]
            residual_hash = str(cached["residual_sequence_sha256"])
        else:
            residuals, residual_meta = extract_fixed_video_residuals(probe_path)
            residual_hash = str(residual_meta["residual_sequence_sha256"])
            np.savez_compressed(
                cache_path, residuals=residuals,
                residual_sequence_sha256=np.asarray(residual_hash),
                metadata_json=np.asarray(json.dumps(residual_meta, sort_keys=True)),
            )
        gallery = np.load(gallery_path, allow_pickle=False)
        diagnostics = diagnostics_from_json(str(gallery["diagnostics_json"]))
        if registration_row["status"] == "PASS":
            registered = score_registered_frame_sequence(
                gallery["registered_fingerprint"], residuals,
                gallery["matrix_local_source_to_native_video"], diagnostics,
                video_native_shape=tuple(int(value) for value in gallery["video_native_shape"]),
            )
        else:
            registered = {
                "score_status": "REGISTRATION_GATE_FAILED",
                "registered_zero_lag_ncc": float("nan"),
                "fixed_nonwrapping_shift_ncc": float("nan"),
            }
        unregistered = score_unregistered_frame_sequence(gallery["unregistered_fingerprint"], residuals)
        passed = registered["score_status"] == "PASS" and unregistered["score_status"] == "PASS"
        if passed:
            registered_value = float(registered["registered_zero_lag_ncc"])
            shift_value = float(registered["fixed_nonwrapping_shift_ncc"])
            unregistered_value = float(unregistered["unregistered_zero_lag_ncc"])
            used_floor = False
        elif failure_floor is not None:
            registered_value = shift_value = unregistered_value = float(failure_floor)
            used_floor = True
        else:
            raise RuntimeError(
                f"{trial['trial_id']} failed ({registered['score_status']}); supply the development-frozen failure floor"
            )
        score_rows.append({
            "trial_id": trial["trial_id"],
            "registered_zero_lag_ncc": registered_value,
            "unregistered_zero_lag_ncc": unregistered_value,
            "fixed_nonwrapping_shift_ncc": shift_value,
            "classic_pce_secondary": "",
            "registration_status": registration_row["status"] if passed else registered["score_status"],
            "used_failure_floor": used_floor,
            "gallery_template_sha256": str(gallery["registered_fingerprint_sha256"]),
            "probe_fingerprint_sha256": residual_hash,
            "registration_record_id": registration_row["registration_id"],
            "scorer_code_sha256": scorer_hash,
            "scored_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        })
        if index % 10 == 0 or index == len(trials):
            print(f"scored {index}/{len(trials)} {split}", flush=True)
    output = artifact_root / f"scores_{split}.csv"
    write_rows(output, SCORE_FIELDS, score_rows)
    return output


def synthetic_self_test(seed: int = 20260825) -> dict[str, Any]:
    extractor = extractor_self_test(seed)
    registration = registration_self_test(seed)
    rng = np.random.default_rng(seed + 1)
    source = rng.normal(0, 1, (720, 960))
    angle = math.radians(1.0)
    scale = 0.72
    matrix = np.asarray([
        [scale * math.cos(angle), -scale * math.sin(angle), -20.0],
        [scale * math.sin(angle), scale * math.cos(angle), -7.0],
    ])
    crop_box, local_matrix = source_crop_for_target_roi(matrix, source.shape, (500, 640))
    x0, y0, x1, y1 = crop_box
    local_source = source[y0:y1, x0:x1]
    full_probe = warp_source_to_target(source, matrix, (500, 640))
    ys, xs = central_roi_slices(full_probe.shape, ROI_SIZE)
    cropped_probe = np.nan_to_num(full_probe[ys, xs])
    residuals = np.stack([cropped_probe + rng.normal(0, 0.45, cropped_probe.shape) for _ in range(16)])
    diagnostics = RegistrationDiagnostics(
        protocol_version="PHYSRES8-REGISTRATION-R1", source_width=960, source_height=720,
        target_width=640, target_height=500, scale=scale, rotation_deg=1.0,
        fiducial_rms_px=0.0, determinant=scale**2, roi_overlap_fraction=None,
        passed_geometry_gate=True, passed_overlap_gate=None,
    )
    scored = score_registered_frame_sequence(
        local_source, residuals, local_matrix, diagnostics, video_native_shape=(500, 640)
    )
    if scored["score_status"] != "PASS" or scored["registered_zero_lag_ncc"] < 0.50:
        raise AssertionError("Cropped-gallery/native-coordinate scorer self-test failed")
    return {
        "status": "PASS", "protocol_version": PROTOCOL_VERSION,
        "extractor_status": extractor["status"], "registration_status": registration["status"],
        "cropped_gallery_shape": list(local_source.shape), "crop_box_xyxy": list(crop_box),
        "registered_16_frame_ncc": scored["registered_zero_lag_ncc"],
        "shift_16_frame_ncc": scored["fixed_nonwrapping_shift_ncc"],
        "data_origin": "SYNTHETIC_SOFTWARE_TEST_ONLY",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=("dev", "sealed_test"), default="dev")
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "artifacts" / "physical_scoring")
    parser.add_argument("--failure-floor", type=float)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    if args.self_test:
        result = synthetic_self_test()
        encoded = json.dumps(result, indent=2, sort_keys=True)
        print(encoded)
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(encoded + "\n")
        return 0
    output = score_split(
        args.root.resolve(), args.split, args.artifact_root.resolve(), failure_floor=args.failure_floor
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
