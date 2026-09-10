#!/usr/bin/env python3
"""Frozen PHYSRES8 PRNU extraction and fixed-time native-video decoding.

This module vendors no outcomes and performs no alignment.  It uses the same
db4 wavelet/intensity/saturation/Wiener implementation as the earlier PHYSRES
cache experiments, but exposes streaming still enrollment and 16 fixed video
residuals for the prospective scorer.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps


PROTOCOL_VERSION = "PHYSRES8-EXTRACTOR-R1"
WAVELET_LEVELS = 4
WAVELET_SIGMA = 5.0
FRAME_TIMES_SECONDS = tuple(2.0 + 0.5 * index for index in range(16))
DECODE_CROP_SIZE = 352
FINAL_RESIDUAL_SIZE = 320

DEFAULT_PRNU_VENDOR = Path("/Users/rick/Downloads/physres1_pilot/vendor/prnu-python")
DEFAULT_PYTHON_VENDOR = Path("/Users/rick/Downloads/physres1_pilot/vendor/python")
DEFAULT_MEDIA_VENDOR = Path("/Users/rick/Downloads/physres2_real_pad/vendor")


def _prepend(path: Path) -> None:
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)


for vendor_path in (DEFAULT_PYTHON_VENDOR, DEFAULT_PRNU_VENDOR, DEFAULT_MEDIA_VENDOR):
    _prepend(vendor_path)

try:
    import imageio_ffmpeg
    import prnu
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "Missing frozen PHYSRES PRNU/media vendors below physres1_pilot or physres2_real_pad"
    ) from exc


def sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def read_still_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        corrected = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(corrected, dtype=np.uint8).copy()


def acquisition_integrity_qc(image: np.ndarray) -> tuple[bool, dict[str, float]]:
    """Broad, label-independent flat-field integrity checks; never uses PRNU."""

    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        return False, {"shape_valid": 0.0}
    normalized = rgb.astype(np.float32) / 255.0
    luma = 0.29893602 * normalized[..., 0] + 0.58704307 * normalized[..., 1] + 0.11402090 * normalized[..., 2]
    clipped = np.any((rgb <= 1) | (rgb >= 254), axis=2)
    metrics = {
        "shape_valid": 1.0,
        "mean_luma": float(luma.mean()),
        "luma_std": float(luma.std()),
        "clipped_fraction": float(clipped.mean()),
    }
    passed = bool(
        0.16 <= metrics["mean_luma"] <= 0.94
        and 0.001 <= metrics["luma_std"] <= 0.25
        and metrics["clipped_fraction"] <= 0.25
    )
    return passed, metrics


def _postprocess_residual(raw_residual: np.ndarray) -> np.ndarray:
    gray = prnu.rgb2gray(raw_residual)
    gray = prnu.zero_mean_total(gray.copy())
    sigma = float(gray.std(ddof=1))
    if sigma <= np.finfo(np.float32).eps:
        return np.zeros_like(gray, dtype=np.float32)
    return prnu.wiener_dft(gray, sigma).astype(np.float32)


def extract_fingerprint_from_rgb_frames(frames: Iterable[np.ndarray]) -> tuple[np.ndarray, int]:
    numerator: np.ndarray | None = None
    denominator: np.ndarray | None = None
    expected_shape: tuple[int, int, int] | None = None
    count = 0
    for frame in frames:
        rgb = np.asarray(frame)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Enrollment frames must be uint8 RGB")
        if expected_shape is None:
            expected_shape = rgb.shape
            numerator = np.zeros(rgb.shape, dtype=np.float32)
            denominator = np.zeros(rgb.shape, dtype=np.float32)
        if rgb.shape != expected_shape:
            raise ValueError(f"Enrollment shape changed from {expected_shape} to {rgb.shape}")
        raw = prnu.noise_extract(rgb, levels=WAVELET_LEVELS, sigma=WAVELET_SIGMA)
        assert numerator is not None and denominator is not None
        numerator += raw * rgb.astype(np.float32) / 255.0
        denominator += (prnu.inten_scale(rgb) * prnu.saturation(rgb)) ** 2
        count += 1
    if count == 0 or numerator is None or denominator is None:
        raise ValueError("No enrollment frames")
    fingerprint = numerator / (denominator + 1.0)
    fingerprint = prnu.rgb2gray(fingerprint)
    fingerprint = prnu.zero_mean_total(fingerprint.copy())
    sigma = float(fingerprint.std(ddof=1))
    if sigma > np.finfo(np.float32).eps:
        fingerprint = prnu.wiener_dft(fingerprint, sigma)
    else:
        fingerprint = np.zeros_like(fingerprint)
    result = fingerprint.astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite enrollment fingerprint")
    return result, count


def select_and_extract_enrollment(
    image_paths: list[Path],
    *,
    crop_box_xyxy: tuple[int, int, int, int],
    required: int = 40,
) -> tuple[np.ndarray, dict[str, object]]:
    selected: list[np.ndarray] = []
    qc_rows: list[dict[str, object]] = []
    expected_full_shape: tuple[int, int, int] | None = None
    x0, y0, x1, y1 = crop_box_xyxy
    for path in image_paths:
        image = read_still_rgb(path)
        if expected_full_shape is None:
            expected_full_shape = image.shape
        shape_match = image.shape == expected_full_shape
        passed, metrics = acquisition_integrity_qc(image)
        passed = bool(passed and shape_match and 0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0])
        qc_rows.append({"path": str(path), "passed": passed, "shape": list(image.shape), **metrics})
        if passed and len(selected) < required:
            selected.append(image[y0:y1, x0:x1].copy())
    if len(selected) < required:
        raise RuntimeError(f"Only {len(selected)} of {required} required enrollment stills passed frozen QC")
    fingerprint, count = extract_fingerprint_from_rgb_frames(selected)
    return fingerprint, {
        "selected_count": count,
        "selected_paths": [row["path"] for row in qc_rows if row["passed"]][:required],
        "qc": qc_rows,
        "crop_box_xyxy": list(crop_box_xyxy),
        "fingerprint_sha256": sha256_array(fingerprint),
    }


def ffmpeg_executable() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_video_frame_rgb(
    path: Path,
    time_seconds: float,
    *,
    center_crop_size: int | None = None,
) -> np.ndarray:
    filters: list[str] = []
    if center_crop_size is not None:
        filters = ["-vf", f"crop={center_crop_size}:{center_crop_size}:(iw-{center_crop_size})/2:(ih-{center_crop_size})/2"]
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-ss", f"{time_seconds:.6f}", "-frames:v", "1", "-an", *filters,
        "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ]
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if completed.returncode != 0 or not completed.stdout:
        raise RuntimeError(f"ffmpeg frame decode failed for {path}: {completed.stderr.decode(errors='replace')[:800]}")
    with Image.open(io.BytesIO(completed.stdout)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    if center_crop_size is not None and rgb.shape[:2] != (center_crop_size, center_crop_size):
        raise RuntimeError(f"Expected {center_crop_size}px crop from {path}, got {rgb.shape}")
    return rgb


def extract_fixed_video_residuals(path: Path) -> tuple[np.ndarray, dict[str, object]]:
    residuals: list[np.ndarray] = []
    frame_hashes: list[str] = []
    trim = (DECODE_CROP_SIZE - FINAL_RESIDUAL_SIZE) // 2
    for time_seconds in FRAME_TIMES_SECONDS:
        frame = decode_video_frame_rgb(path, time_seconds, center_crop_size=DECODE_CROP_SIZE)
        raw = prnu.noise_extract(frame, levels=WAVELET_LEVELS, sigma=WAVELET_SIGMA)
        residual = _postprocess_residual(raw)
        residual = residual[trim:-trim, trim:-trim]
        if residual.shape != (FINAL_RESIDUAL_SIZE, FINAL_RESIDUAL_SIZE):
            raise RuntimeError(f"Unexpected residual shape {residual.shape}")
        residuals.append(residual)
        frame_hashes.append(sha256_array(frame))
    array = np.stack(residuals).astype(np.float32)
    if not np.all(np.isfinite(array)):
        raise RuntimeError("Non-finite fixed video residuals")
    return array, {
        "protocol_version": PROTOCOL_VERSION,
        "frame_times_seconds": list(FRAME_TIMES_SECONDS),
        "decoded_frame_sha256": frame_hashes,
        "residual_sequence_sha256": sha256_array(array),
    }


def source_crop_for_target_roi(
    matrix_source_to_target: np.ndarray,
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
    *,
    target_roi_size: int = FINAL_RESIDUAL_SIZE,
    target_padding: int = 32,
    source_padding: int = 16,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Return efficient source bbox and a bbox-local source→target transform."""

    source_height, source_width = map(int, source_shape)
    target_height, target_width = map(int, target_shape)
    y0 = (target_height - target_roi_size) // 2 - target_padding
    x0 = (target_width - target_roi_size) // 2 - target_padding
    y1 = y0 + target_roi_size + 2 * target_padding
    x1 = x0 + target_roi_size + 2 * target_padding
    target_corners = np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    matrix = np.asarray(matrix_source_to_target, dtype=np.float64)
    inverse = np.linalg.inv(matrix[:, :2])
    source_corners = (inverse @ (target_corners.T - matrix[:, 2:3])).T
    crop_x0 = int(math.floor(source_corners[:, 0].min())) - source_padding
    crop_y0 = int(math.floor(source_corners[:, 1].min())) - source_padding
    crop_x1 = int(math.ceil(source_corners[:, 0].max())) + source_padding
    crop_y1 = int(math.ceil(source_corners[:, 1].max())) + source_padding
    if not (0 <= crop_x0 < crop_x1 <= source_width and 0 <= crop_y0 < crop_y1 <= source_height):
        raise ValueError("Inverse-mapped fixed ROI plus safety margin leaves the still grid")
    origin = np.asarray([crop_x0, crop_y0], dtype=np.float64)
    local_matrix = matrix.copy()
    local_matrix[:, 2] = matrix[:, :2] @ origin + matrix[:, 2]
    return (crop_x0, crop_y0, crop_x1, crop_y1), local_matrix


def synthetic_self_test(seed: int = 20260825) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    fixed = rng.normal(0, 1.2, (DECODE_CROP_SIZE, DECODE_CROP_SIZE, 1))
    frames = []
    for _ in range(4):
        scene = rng.uniform(80, 200, (DECODE_CROP_SIZE, DECODE_CROP_SIZE, 3))
        frame = np.uint8(np.clip(scene + fixed + rng.normal(0, 1.0, scene.shape), 0, 255))
        frames.append(frame)
    fingerprint, count = extract_fingerprint_from_rgb_frames(frames)
    residual = _postprocess_residual(
        prnu.noise_extract(frames[0], levels=WAVELET_LEVELS, sigma=WAVELET_SIGMA)
    )
    if fingerprint.shape != (DECODE_CROP_SIZE, DECODE_CROP_SIZE) or residual.shape != fingerprint.shape:
        raise AssertionError("Extractor output shape self-test failed")
    if not np.all(np.isfinite(fingerprint)) or not np.all(np.isfinite(residual)):
        raise AssertionError("Extractor finite-value self-test failed")
    return {
        "status": "PASS",
        "protocol_version": PROTOCOL_VERSION,
        "frames": count,
        "shape": list(fingerprint.shape),
        "fingerprint_std": float(fingerprint.std()),
        "residual_std": float(residual.std()),
        "fingerprint_sha256": sha256_array(fingerprint),
        "ffmpeg": ffmpeg_executable(),
        "data_origin": "SYNTHETIC_SOFTWARE_TEST_ONLY",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    if not args.self_test:
        parser.error("Use --self-test; physical execution is orchestrated by the capture manifest")
    result = synthetic_self_test()
    encoded = json.dumps(result, indent=2, sort_keys=True)
    print(encoded)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
