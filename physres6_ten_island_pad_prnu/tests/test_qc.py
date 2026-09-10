import math

import numpy as np
from PIL import Image

from qc import (
    aggregate_ncc_fisher,
    aggregate_pad_logits,
    centered_ncc,
    enrollment_still_qc,
    evaluate_probe_qc,
    select_first_passing_attempt,
    shifted_common_support,
    validate_attempt_lineage,
)


def _passing_probe():
    source_hash = "a" * 64
    return {
        "scheduled_cell_id": "I01-P01-C01-P1-NORMAL-EIS_OFF-BONA_FIDE-R1",
        "attempt_id": "I01-P01-C01-P1-NORMAL-EIS_OFF-BONA_FIDE-R1-T0",
        "clip_id": "I01-P01-C01-P1-NORMAL-EIS_OFF-BONA_FIDE-R1-T0",
        "technical_take_id": "T0",
        "scheduled_take_id": "R1",
        "island_id": "I01",
        "subject_id": "I01-P01",
        "capture_unit_id": "I01-C01",
        "source_unit_id": "I01-SRC01",
        "source_id": "I01-SRC-P01-P1-NORMAL-EIS_OFF",
        "session_id": "P1",
        "width": 1920,
        "height": 1080,
        "duration_seconds": 12.0,
        "measured_fps": 30.0,
        "decoded_frames": 360,
        "target_frame_offsets_ms": [0.0] * 9,
        "scheduled_light": "NORMAL",
        "observed_light": "NORMAL",
        "lux_pre": 500.0,
        "lux_post": 500.0,
        "spatial_uniformity_max_deviation": 0.10,
        "scheduled_class": "BONA_FIDE",
        "observed_class": "BONA_FIDE",
        "display_luminance_cdm2": None,
        "display_id": None,
        "parent_source_sha256": None,
        "matched_source_sha256": source_hash,
        "scheduled_eis": "EIS_OFF",
        "observed_eis": "EIS_OFF",
        "eis_evidence": "api-log-sha256",
        "source_session_match": True,
        "prompt_match": True,
        "rotation_degrees": 0,
        "face_detected_target_frames": 9,
        "median_face_width_fraction": 0.40,
        "median_face_center_x_offset_fraction": 0.0,
        "median_face_center_y_offset_fraction": 0.0,
    }


def test_fixed_aggregates_require_seven_and_use_mean_fisher_z():
    assert math.isnan(aggregate_pad_logits([1.0] * 6 + [math.nan] * 3))
    assert aggregate_pad_logits([1.0] * 7 + [math.nan] * 2) == 1.0
    assert math.isnan(aggregate_ncc_fisher([0.1] * 6 + [math.nan] * 3))
    values = [-1.0, 1.0, 0.1, 0.2, 0.3, 0.4, 0.5, math.nan, math.nan]
    observed = aggregate_ncc_fisher(values)
    expected = np.mean(np.arctanh(np.clip(values[:7], -1 + 1e-7, 1 - 1e-7)))
    assert np.isfinite(observed)
    assert observed == expected
    assert observed != np.arctanh(np.mean(np.clip(values[:7], -1 + 1e-7, 1 - 1e-7)))


def test_centered_ncc_and_fixed_shift_support():
    rng = np.random.default_rng(7)
    array = rng.normal(size=(256, 320))
    assert np.isclose(centered_ncc(array, array, 64), 1.0)
    original, shifted = shifted_common_support(array)
    assert original.shape == shifted.shape
    assert original.shape == (111, 169)


def test_flat_still_qc_passes_uniform_rgb(tmp_path):
    path = tmp_path / "flat.png"
    Image.fromarray(np.full((1080, 1920, 3), 128, dtype=np.uint8)).save(path)
    result = enrollment_still_qc(path)
    assert result["passed"] is True
    assert result["block_mean_cv_16x16_grid"] == 0.0
    assert result["laplacian_variance"] == 0.0


def test_probe_qc_and_deterministic_retake_selection():
    t0 = _passing_probe()
    t0["duration_seconds"] = 13.0
    t1 = _passing_probe()
    t1["technical_take_id"] = "T1"
    t1["attempt_id"] = t1["attempt_id"][:-2] + "T1"
    t1["clip_id"] = t1["attempt_id"]
    t1["retake_reason"] = "T0_DURATION"
    assert evaluate_probe_qc(t0)["passed"] is False
    assert evaluate_probe_qc(t1)["passed"] is True
    selected = select_first_passing_attempt([t1, t0])
    assert selected["selected_technical_take_id"] == "T1"
    assert selected["missing"] is False


def test_replay_requires_display_luminance():
    row = _passing_probe()
    row["scheduled_class"] = "REPLAY_DP01"
    row["observed_class"] = "REPLAY_DP01"
    row["scheduled_cell_id"] = row["scheduled_cell_id"].replace("BONA_FIDE", "DP01")
    row["attempt_id"] = row["scheduled_cell_id"] + "-T0"
    row["clip_id"] = row["attempt_id"]
    row["display_id"] = "I01-DP01"
    row["parent_source_sha256"] = row["matched_source_sha256"]
    assert "DISPLAY_LUMINANCE" in evaluate_probe_qc(row)["failures"]
    row["display_luminance_cdm2"] = 150.0
    assert evaluate_probe_qc(row)["passed"] is True


def test_lone_or_cross_cell_t1_is_rejected():
    t1 = _passing_probe()
    t1["technical_take_id"] = "T1"
    t1["attempt_id"] = t1["attempt_id"][:-2] + "T1"
    t1["clip_id"] = t1["attempt_id"]
    t1["retake_reason"] = "TEST"
    import pytest
    with pytest.raises(ValueError, match="without its scheduled T0"):
        select_first_passing_attempt([t1])

    t0 = _passing_probe()
    t0["duration_seconds"] = 13.0
    t1["scheduled_cell_id"] = t1["scheduled_cell_id"].replace("P01", "P02", 1)
    with pytest.raises(ValueError, match="one scheduled cell"):
        select_first_passing_attempt([t0, t1])


def test_replay_parent_and_matched_source_hash_must_be_equal():
    row = _passing_probe()
    row["scheduled_class"] = "REPLAY_DP01"
    row["observed_class"] = "REPLAY_DP01"
    row["scheduled_cell_id"] = row["scheduled_cell_id"].replace("BONA_FIDE", "DP01")
    row["attempt_id"] = row["scheduled_cell_id"] + "-T0"
    row["clip_id"] = row["attempt_id"]
    row["display_id"] = "I01-DP01"
    row["parent_source_sha256"] = "b" * 64
    assert "REPLAY_SOURCE_HASH_RELATION" in validate_attempt_lineage(row)
