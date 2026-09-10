#!/usr/bin/env python3
"""Outcome-blind numeric QC and fixed-frame aggregation utilities.

These routines inspect acquisition facts only.  They never receive a PAD score,
an NCC score, a class-dependent quality threshold, or a model prediction.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image


TARGET_SECONDS = tuple(range(2, 11))
FISHER_EPSILON = 1e-7


def aggregate_pad_logits(values: Sequence[float], minimum_finite: int = 7) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size < minimum_finite:
        return math.nan
    return float(np.mean(finite))


def aggregate_ncc_fisher(values: Sequence[float], minimum_finite: int = 7) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size < minimum_finite:
        return math.nan
    clipped = np.clip(finite, -1.0 + FISHER_EPSILON, 1.0 - FISHER_EPSILON)
    return float(np.mean(np.arctanh(clipped)))


def centered_ncc(a: np.ndarray, b: np.ndarray, border: int = 64) -> float:
    """Globally centered spatial NCC on a fixed, nonwrapping common support."""

    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("NCC inputs must be same-shaped two-dimensional arrays")
    if border < 0 or 2 * border >= min(left.shape):
        raise ValueError("invalid common-support border")
    if border:
        left = left[border:-border, border:-border]
        right = right[border:-border, border:-border]
    finite = np.isfinite(left) & np.isfinite(right)
    if not finite.all():
        return math.nan
    left = left - float(np.mean(left))
    right = right - float(np.mean(right))
    denominator = float(np.sqrt(np.sum(left * left) * np.sum(right * right)))
    if denominator <= 0.0 or not math.isfinite(denominator):
        return math.nan
    return float(np.sum(left * right) / denominator)


def shifted_common_support(
    reference: np.ndarray, *, dy: int = 17, dx: int = 23, border: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Return reference and fixed-shift views on identical nonwrapping support."""

    array = np.asarray(reference)
    if array.ndim != 2 or dy <= 0 or dx <= 0:
        raise ValueError("reference must be 2-D and shifts must be positive")
    y0 = border
    y1 = array.shape[0] - border - dy
    x0 = border
    x1 = array.shape[1] - border - dx
    if y1 <= y0 or x1 <= x0:
        raise ValueError("array is too small for border and displacement")
    return array[y0:y1, x0:x1], array[y0 + dy : y1 + dy, x0 + dx : x1 + dx]


def _grayscale(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[..., 0].astype(np.float64)
        + 0.7152 * rgb[..., 1].astype(np.float64)
        + 0.0722 * rgb[..., 2].astype(np.float64)
    )


def enrollment_still_qc(path: str | Path) -> dict[str, Any]:
    """Apply the preregistered flat-field still thresholds to one original."""

    path = Path(path)
    failures: list[str] = []
    try:
        with Image.open(path) as opened:
            mode = opened.mode
            size = opened.size
            rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    except Exception as error:  # decoder errors are acquisition facts
        return {"passed": False, "failures": [f"DECODE_ERROR:{type(error).__name__}"]}
    if mode != "RGB":
        failures.append("NOT_NATIVE_RGB")
    if size != (1920, 1080):
        failures.append("NOT_1920x1080")
    gray = _grayscale(rgb)
    mean_luminance = float(np.mean(gray))
    extreme_fraction = float(np.mean((gray <= 2.0) | (gray >= 253.0)))
    blocks = [
        tile
        for vertical in np.array_split(gray, 16, axis=0)
        for tile in np.array_split(vertical, 16, axis=1)
    ]
    block_means = np.asarray([np.mean(tile) for tile in blocks], dtype=np.float64)
    block_cv = (
        float(np.std(block_means, ddof=0) / np.mean(block_means))
        if float(np.mean(block_means)) > 0.0
        else math.inf
    )
    interior = gray[1:-1, 1:-1]
    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * interior
    )
    laplacian_variance = float(np.var(laplacian, ddof=0))
    if not 64.0 <= mean_luminance <= 217.0:
        failures.append("MEAN_LUMINANCE_OUT_OF_RANGE")
    if extreme_fraction > 0.001:
        failures.append("EXTREME_PIXEL_FRACTION_ABOVE_0_001")
    if block_cv > 0.10:
        failures.append("BLOCK_MEAN_CV_ABOVE_0_10")
    if laplacian_variance > 20.0:
        failures.append("LAPLACIAN_VARIANCE_ABOVE_20")
    return {
        "passed": not failures,
        "failures": failures,
        "mode": mode,
        "width": int(size[0]),
        "height": int(size[1]),
        "mean_luminance": mean_luminance,
        "extreme_fraction": extreme_fraction,
        "block_mean_cv_16x16_grid": block_cv,
        "laplacian_variance": laplacian_variance,
    }


def evaluate_probe_qc(row: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate one T0/T1 attempt from manifest and detector facts."""

    failures: list[str] = list(validate_attempt_lineage(row))

    def number(name: str) -> float:
        try:
            value = float(row[name])
        except (KeyError, TypeError, ValueError):
            return math.nan
        return value

    def between(name: str, low: float, high: float) -> bool:
        value = number(name)
        return math.isfinite(value) and low <= value <= high

    if number("width") != 1920.0 or number("height") != 1080.0:
        failures.append("RESOLUTION")
    if not between("duration_seconds", 11.75, 12.25):
        failures.append("DURATION")
    if not between("measured_fps", 29.5, 30.5):
        failures.append("FPS")
    if not between("decoded_frames", 350.0, math.inf):
        failures.append("DECODED_FRAMES")
    offsets = np.asarray(row.get("target_frame_offsets_ms", []), dtype=float)
    if offsets.size != 9 or not np.isfinite(offsets).all() or np.any(np.abs(offsets) > 50.0):
        failures.append("TARGET_TIMESTAMPS")
    scheduled_light = row.get("scheduled_light")
    lux_low, lux_high = (450.0, 550.0) if scheduled_light == "NORMAL" else (4.0, 6.0)
    if scheduled_light not in {"NORMAL", "LOW"}:
        failures.append("LIGHT_LABEL")
    elif not (between("lux_pre", lux_low, lux_high) and between("lux_post", lux_low, lux_high)):
        failures.append("LUX")
    if not between("spatial_uniformity_max_deviation", 0.0, 0.15):
        failures.append("LIGHT_UNIFORMITY")
    scheduled_class = row.get("scheduled_class")
    if scheduled_class in {"REPLAY_DP01", "REPLAY_DP02"}:
        if not between("display_luminance_cdm2", 135.0, 165.0):
            failures.append("DISPLAY_LUMINANCE")
    if row.get("observed_class") != scheduled_class:
        failures.append("CLASS_LINEAGE")
    if row.get("observed_light") != scheduled_light:
        failures.append("LIGHT_LINEAGE")
    if row.get("observed_eis") != row.get("scheduled_eis"):
        failures.append("EIS_LINEAGE")
    if not row.get("eis_evidence"):
        failures.append("EIS_EVIDENCE")
    if row.get("source_session_match") is not True:
        failures.append("SOURCE_SESSION")
    if row.get("prompt_match") is not True:
        failures.append("PROMPT")
    if number("rotation_degrees") != 0.0:
        failures.append("ROTATION")
    face_count = int(number("face_detected_target_frames")) if math.isfinite(number("face_detected_target_frames")) else -1
    if face_count < 7:
        failures.append("FACE_COUNT")
    if not between("median_face_width_fraction", 0.25, 0.55):
        failures.append("FACE_WIDTH")
    center_x = number("median_face_center_x_offset_fraction")
    if not math.isfinite(center_x) or abs(center_x) > 0.15:
        failures.append("FACE_CENTER_X")
    center_y = number("median_face_center_y_offset_fraction")
    if not math.isfinite(center_y) or abs(center_y) > 0.15:
        failures.append("FACE_CENTER_Y")
    return {"passed": not failures, "failures": failures}


def _scheduled_cell_from_attempt(row: Mapping[str, Any]) -> str | None:
    explicit = row.get("scheduled_cell_id")
    if explicit:
        return str(explicit)
    attempt = str(row.get("attempt_id") or row.get("clip_id") or "")
    if attempt.endswith("-T0") or attempt.endswith("-T1"):
        return attempt[:-3]
    return None


def validate_attempt_lineage(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Cross-check immutable IDs and bona-fide/replay source relationships."""

    failures: list[str] = []
    island = str(row.get("island_id") or "")
    subject = str(row.get("subject_id") or "")
    capture = str(row.get("capture_unit_id") or "")
    session = str(row.get("session_id") or "")
    light = str(row.get("scheduled_light") or "")
    eis = str(row.get("scheduled_eis") or "")
    scheduled_class = str(row.get("scheduled_class") or "")
    take = str(row.get("scheduled_take_id") or "")
    technical = str(row.get("technical_take_id") or "")
    class_component = {
        "BONA_FIDE": "BONA_FIDE",
        "REPLAY_DP01": "DP01",
        "REPLAY_DP02": "DP02",
    }.get(scheduled_class)
    if (
        island
        and subject.startswith(island + "-")
        and capture.startswith(island + "-")
        and class_component
        and session in {"P1", "P2"}
        and light in {"NORMAL", "LOW"}
        and eis in {"EIS_OFF", "EIS_ON"}
        and take in {"R1", "R2"}
    ):
        expected_cell = (
            f"{island}-{subject.split('-')[-1]}-{capture.split('-')[-1]}-"
            f"{session}-{light}-{eis}-{class_component}-{take}"
        )
        observed_cell = _scheduled_cell_from_attempt(row)
        if observed_cell != expected_cell:
            failures.append("SCHEDULED_CELL_ID")
        expected_attempt = f"{expected_cell}-{technical}"
        if technical not in {"T0", "T1"} or str(row.get("attempt_id") or row.get("clip_id") or "") != expected_attempt:
            failures.append("ATTEMPT_ID")
        if row.get("clip_id") is not None and row.get("attempt_id") is not None and row.get("clip_id") != row.get("attempt_id"):
            failures.append("CLIP_ATTEMPT_ALIAS")
        expected_source = f"{island}-SRC-{subject.split('-')[-1]}-{session}-{light}-{eis}"
        if row.get("source_id") is not None and row.get("source_id") != expected_source:
            failures.append("SOURCE_ID")
        if row.get("source_unit_id") is not None and row.get("source_unit_id") != f"{island}-SRC01":
            failures.append("SOURCE_UNIT_ID")
    else:
        failures.append("PROTOCOL_ID_COMPONENTS")

    parent = row.get("parent_source_sha256")
    matched = row.get("matched_source_sha256")
    if scheduled_class == "BONA_FIDE":
        if row.get("display_id") not in (None, ""):
            failures.append("BONA_FIDE_DISPLAY")
        if parent not in (None, ""):
            failures.append("BONA_FIDE_PARENT_SOURCE")
        if not matched:
            failures.append("MATCHED_SOURCE_HASH")
    elif scheduled_class in {"REPLAY_DP01", "REPLAY_DP02"}:
        expected_display = f"{island}-DP{scheduled_class[-2:]}"
        if row.get("display_id") != expected_display:
            failures.append("REPLAY_DISPLAY")
        if not parent or not matched or parent != matched:
            failures.append("REPLAY_SOURCE_HASH_RELATION")
    return tuple(dict.fromkeys(failures))


def unique_original_hashes(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    hashes = [str(row.get("original_sha256") or "") for row in attempts]
    counts = Counter(value for value in hashes if value)
    duplicates = sorted(value for value, count in counts.items() if count > 1)
    missing = sum(not value for value in hashes)
    return {
        "passed": not duplicates and missing == 0,
        "duplicate_hashes": duplicates,
        "missing_hash_count": missing,
    }


def select_first_passing_attempt(
    attempts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Select T0, then T1, without consulting outcome scores."""

    ordered = sorted(attempts, key=lambda row: {"T0": 0, "T1": 1}.get(str(row.get("technical_take_id")), 99))
    if not ordered or len(ordered) > 2 or any(row.get("technical_take_id") not in {"T0", "T1"} for row in ordered):
        raise ValueError("attempts must contain T0 and at most one T1")
    if len({row.get("technical_take_id") for row in ordered}) != len(ordered):
        raise ValueError("duplicate technical take")
    if ordered[0].get("technical_take_id") != "T0":
        raise ValueError("T1 cannot exist without its scheduled T0")
    cells = {_scheduled_cell_from_attempt(row) for row in ordered}
    if None in cells or len(cells) != 1:
        raise ValueError("T0/T1 attempts must belong to one scheduled cell")
    t0_qc = evaluate_probe_qc(ordered[0])
    if len(ordered) == 2:
        if t0_qc["passed"]:
            raise ValueError("T1 is not permitted when T0 passes acquisition QC")
        if not ordered[1].get("retake_reason"):
            raise ValueError("T1 requires a lineage-preserved retake reason")
    for row in ordered:
        result = evaluate_probe_qc(row)
        if result["passed"]:
            return {
                "selected_attempt_id": row.get("attempt_id", row.get("clip_id")),
                "selected_technical_take_id": row.get("technical_take_id"),
                "missing": False,
                "qc": result,
            }
    return {
        "selected_attempt_id": None,
        "selected_technical_take_id": None,
        "missing": True,
        "qc": {"passed": False, "failures": sorted({failure for row in ordered for failure in evaluate_probe_qc(row)["failures"]})},
    }
