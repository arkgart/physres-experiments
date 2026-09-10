#!/usr/bin/env python3
"""PHYSRES5 exact-pipeline webcam transfer and shared-registration experiment.

Commands are intentionally phase separated:

* ``extract --split development`` builds only raw, unfitted features.
* ``fit-development`` performs device-held-out development analysis and
  freezes weights/registration choices.
* ``extract --split sealed_test`` is allowed only after that freeze.
* ``score-test`` evaluates the frozen choices once on the fresh cohort.

Classic centered spatial NCC remains the primary attribution score.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import PIL
from PIL import Image, features as pil_features


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "locked_config.json"
AMENDMENT_PATH = ROOT / "pre_payload_amendment.md"
LEGACY_WEIGHTS_PATH = Path("/Users/rick/Downloads/physres4_prnu_replication/frozen_weights.json")
FROZEN_CHOICES_PATH = ROOT / "artifacts" / "frozen_dev_choices.json"
SEALED_OPEN_RECEIPT_PATH = ROOT / "artifacts" / "sealed_test_open_receipt.json"
FFMPEG = Path(
    "/Users/rick/Downloads/physres2_real_pad/vendor/imageio_ffmpeg/binaries/"
    "ffmpeg-macos-aarch64-v7.1"
)
VENDOR = Path("/Users/rick/Downloads/physres1_pilot/vendor/prnu-python")
PYTHON_VENDOR = Path("/Users/rick/Downloads/physres1_pilot/vendor/python")

for value in (VENDOR, PYTHON_VENDOR):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

import pywt  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import prnu  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


CONDITIONS = ("clean", "jpeg70", "jpeg30", "h264_crf23", "h264_crf35", "crop80", "scale50")
STRESS_CONDITIONS = ("jpeg70", "jpeg30", "h264_crf23", "h264_crf35", "crop80", "scale50")
METHODS = (
    "classic_ncc",
    "legacy_chi_empirical_cutoff",
    "legacy_chi_gaussian",
    "uniform_band_sum",
    "webcam_empirical_cutoff",
    "webcam_gaussian",
)
ADAPTIVE_CANDIDATES = ("uniform_band_sum", "webcam_empirical_cutoff", "webcam_gaussian")
SEED = 20260818
BOOTSTRAPS = 20_000
EPS = 1e-20
PRE_SCORE_LOG_PATH = ROOT / "pre_score_implementation_log.md"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_config() -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["protocol_status"] != "LOCKED_BEFORE_DEVELOPMENT_PIXEL_DOWNLOAD_AND_BEFORE_SEALED_TEST_SCORING":
        raise RuntimeError("Protocol is not locked")
    if int(config["seed"]) != SEED or int(config["bootstrap"]["replicates"]) != BOOTSTRAPS:
        raise RuntimeError("Locked seed/bootstrap settings disagree with implementation")
    if tuple(config["conditions"].keys()) != CONDITIONS:
        raise RuntimeError("Locked condition order disagrees with implementation")
    expected_condition_values = {
        "jpeg70": {"quality": 70, "subsampling": 2},
        "jpeg30": {"quality": 30, "subsampling": 2},
        "h264_crf23": {"crf": 23, "preset": "medium", "pix_fmt": "yuv420p", "frames": 2, "gop": 1, "bf": 0},
        "h264_crf35": {"crf": 35, "preset": "medium", "pix_fmt": "yuv420p", "frames": 2, "gop": 1, "bf": 0},
    }
    for condition, fields in expected_condition_values.items():
        for key, expected_value in fields.items():
            if config["conditions"][condition].get(key) != expected_value:
                raise RuntimeError(f"Locked condition field disagrees: {condition}/{key}")
    if config["analysis_canvas"] != {
        "height": 1080,
        "width": 1920,
        "mode": "RGB",
        "rule": "native full frame; fail closed on any other resolution or mode",
    }:
        raise RuntimeError("Locked analysis canvas disagrees with implementation")
    extraction = config["prnu_extraction"]
    expected_extraction = {
        "fingerprint_estimator": "extract_multiple_aligned",
        "reference_images": 5,
        "wavelet": "db4",
        "levels": 4,
        "sigma": 5.0,
        "processes": 1,
        "radial_bands": 20,
        "epsilon": EPS,
    }
    for key, expected_value in expected_extraction.items():
        if extraction.get(key) != expected_value:
            raise RuntimeError(f"Locked extractor field disagrees: {key}")
    if (
        int(config["dataset"]["reference_files_per_device"]) != 5
        or int(config["dataset"]["query_files_per_device"]) != 4
    ):
        raise RuntimeError("Locked reference/query counts disagree with implementation")
    registration = config["shared_registration"]
    if int(registration["common_support_border_pixels"]) != 64:
        raise RuntimeError("Locked support border disagrees with implementation")
    if registration["crop80_candidate_retained_fractions"] != [0.7, 0.75, 0.8, 0.85, 0.9, 1.0]:
        raise RuntimeError("Locked crop candidates disagree with implementation")
    if registration["scale50_candidate_matched_downsample_fractions"] != [0.35, 0.5, 0.65, 0.8, 1.0]:
        raise RuntimeError("Locked scale candidates disagree with implementation")
    bootstrap = config["bootstrap"]
    if (
        int(bootstrap["seed"]) != SEED
        or bootstrap["cluster"] != "physical_device"
        or bootstrap["paired_across_methods"] is not True
        or bootstrap["interval"] != "percentile_95"
    ):
        raise RuntimeError("Locked bootstrap design disagrees with implementation")
    development = list(config["dataset"]["development_devices"])
    sealed = list(config["dataset"]["sealed_test_devices"])
    if len(development) != 20 or len(set(development)) != 20 or len(sealed) != 20 or len(set(sealed)) != 20:
        raise RuntimeError("Each cohort must contain exactly 20 unique devices")
    if set(development) & set(sealed):
        raise RuntimeError("Development and sealed device cohorts overlap")
    folds = [list(value) for value in config["development_outer_folds"].values()]
    flattened = [device for fold in folds for device in fold]
    if len(folds) != 5 or any(len(fold) != 4 for fold in folds) or set(flattened) != set(development):
        raise RuntimeError("Development folds do not partition DEV20 into five groups of four")
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("A development device appears in more than one fold")
    return config


def paths_for_split(split: str) -> tuple[Path, Path, Path]:
    if split not in {"development", "sealed_test"}:
        raise ValueError(split)
    data_root = ROOT / "data" / split
    manifest_path = data_root / "manifest.json"
    artifact_root = ROOT / "artifacts" / split
    return data_root, manifest_path, artifact_root


def verify_manifest_payload(split: str, config: dict[str, Any]) -> tuple[dict[str, Any], Path, Path]:
    data_root, manifest_path, artifact_root = paths_for_split(split)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["protocol_id"] != config["protocol_id"]:
        raise RuntimeError("Manifest protocol mismatch")
    if manifest["dataset_revision"] != config["dataset"]["revision"]:
        raise RuntimeError("Manifest revision mismatch")
    if manifest["locked_config_sha256"] != sha256_file(CONFIG_PATH):
        raise RuntimeError("Locked configuration changed after manifest resolution")
    expected_devices = config["dataset"][
        "development_devices" if split == "development" else "sealed_test_devices"
    ]
    devices = sorted({item["sensor"] for item in manifest["files"]}, key=lambda value: int(value.split("_")[1]))
    if devices != sorted(expected_devices, key=lambda value: int(value.split("_")[1])):
        raise RuntimeError("Manifest device set mismatch")
    if int(manifest["file_count"]) != 180 or len(manifest["files"]) != 180:
        raise RuntimeError("Expected exactly 180 files")
    repository_paths = [item["repo_path"] for item in manifest["files"]]
    payload_hashes = [item["sha256"] for item in manifest["files"]]
    if len(repository_paths) != len(set(repository_paths)) or len(payload_hashes) != len(set(payload_hashes)):
        raise RuntimeError("Manifest paths and payload hashes must be unique")
    other_split = "sealed_test" if split == "development" else "development"
    other_manifest_path = ROOT / "data" / other_split / "manifest.json"
    if other_manifest_path.is_file():
        other = json.loads(other_manifest_path.read_text(encoding="utf-8"))
        other_devices = {item["sensor"] for item in other["files"]}
        other_hashes = {item["sha256"] for item in other["files"]}
        if set(devices) & other_devices or set(payload_hashes) & other_hashes:
            raise RuntimeError("Development and sealed manifests overlap")
    for item in manifest["files"]:
        path = data_root / item["local_path"]
        if not path.is_file():
            raise RuntimeError(f"Missing payload: {path}")
        if path.stat().st_size != int(item["bytes"]) or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"Payload checksum failure: {path}")
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (1920, 1080):
                raise RuntimeError(f"Payload geometry/mode failure: {path}, {image.mode}, {image.size}")
    return manifest, data_root, artifact_root


def read_rgb(path: Path, canvas: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as opened:
        if opened.mode != "RGB" or opened.size != (canvas[1], canvas[0]):
            raise ValueError(f"Unexpected image {path}: {opened.mode}, {opened.size}")
        image = np.asarray(opened, dtype=np.uint8)
    return np.ascontiguousarray(image)


def jpeg_file_roundtrip(image: np.ndarray, quality: int) -> tuple[np.ndarray, str]:
    with tempfile.TemporaryDirectory(prefix="physres5-jpeg-") as directory:
        path = Path(directory) / "query.jpg"
        Image.fromarray(image).save(
            path, format="JPEG", quality=int(quality), subsampling=2, optimize=False, progressive=False
        )
        file_sha256 = sha256_file(path)
        decoded = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return decoded, file_sha256


def h264_file_roundtrip(image: np.ndarray, crf: int) -> tuple[np.ndarray, str]:
    if not FFMPEG.is_file():
        raise FileNotFoundError(FFMPEG)
    height, width = image.shape[:2]
    with tempfile.TemporaryDirectory(prefix="physres5-h264-") as directory:
        video = Path(directory) / "query.mp4"
        output = Path(directory) / "decoded.png"
        encode = [
            str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", "1", "-i", "-", "-frames:v", "2", "-c:v", "libx264",
            "-preset", "medium", "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
            "-g", "1", "-bf", "0", str(video),
        ]
        subprocess.run(
            encode, input=image.tobytes() * 2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        decode = [
            str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video), "-frames:v", "1", str(output),
        ]
        subprocess.run(decode, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        file_sha256 = sha256_file(video)
        decoded = np.asarray(Image.open(output).convert("RGB"), dtype=np.uint8)
    return decoded, file_sha256


def png_file_roundtrip(image: np.ndarray) -> tuple[np.ndarray, str]:
    with tempfile.TemporaryDirectory(prefix="physres5-png-") as directory:
        path = Path(directory) / "query.png"
        Image.fromarray(image).save(path, format="PNG", optimize=False)
        file_sha256 = sha256_file(path)
        decoded = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return decoded, file_sha256


def transform_query(image: np.ndarray, condition: str) -> tuple[np.ndarray, str]:
    if condition == "clean":
        return image.copy(), ""
    if condition == "jpeg70":
        return jpeg_file_roundtrip(image, 70)
    if condition == "jpeg30":
        return jpeg_file_roundtrip(image, 30)
    if condition == "h264_crf23":
        return h264_file_roundtrip(image, 23)
    if condition == "h264_crf35":
        return h264_file_roundtrip(image, 35)
    pil = Image.fromarray(image)
    height, width = image.shape[:2]
    if condition == "crop80":
        crop_h, crop_w = round(height * 0.8), round(width * 0.8)
        y0, x0 = (height - crop_h) // 2, (width - crop_w) // 2
        transformed = np.asarray(
            pil.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize(
                (width, height), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )
        return png_file_roundtrip(transformed)
    if condition == "scale50":
        transformed = np.asarray(
            pil.resize((round(width * 0.5), round(height * 0.5)), Image.Resampling.LANCZOS).resize(
                (width, height), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )
        return png_file_roundtrip(transformed)
    raise ValueError(condition)


def radial_index(shape: tuple[int, int], bands: int) -> tuple[np.ndarray, np.ndarray]:
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(0.5)
    index = np.minimum((radius * bands).astype(np.int16), bands - 1)
    centers = (np.arange(bands, dtype=np.float64) + 0.5) / bands
    return index, centers


def standard_fingerprint(images: list[np.ndarray]) -> np.ndarray:
    return prnu.extract_multiple_aligned(
        images, levels=4, sigma=5.0, processes=1, tqdm_str=None
    ).astype(np.float32)


def expected_pattern(image: np.ndarray, fingerprint: np.ndarray) -> np.ndarray:
    intensity = prnu.rgb2gray(image).astype(np.float32)
    return (intensity * fingerprint).astype(np.float32)


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float64).ravel().copy()
    bv = np.asarray(b, dtype=np.float64).ravel().copy()
    av -= av.mean()
    bv -= bv.mean()
    denominator = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / denominator) if denominator > 0 else 0.0


def band_terms(
    residual_fft: np.ndarray,
    expected_fft: np.ndarray,
    flat_band_index: np.ndarray,
    bands: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cross = residual_fft * np.conj(expected_fft)
    c = np.bincount(flat_band_index, weights=np.real(cross).ravel(), minlength=bands).astype(np.float64)
    o = np.bincount(
        flat_band_index, weights=np.abs(residual_fft).ravel() ** 2, minlength=bands
    ).astype(np.float64)
    p = np.bincount(
        flat_band_index, weights=np.abs(expected_fft).ravel() ** 2, minlength=bands
    ).astype(np.float64)
    return c, o, p


def adaptive_score(cross: np.ndarray, observed: np.ndarray, expected: np.ndarray, weight: np.ndarray) -> float:
    features = cross / np.sqrt(observed * expected + EPS)
    return float(np.dot(features, weight))


def fingerprint_operator(fingerprint: np.ndarray, kind: str, factor: float) -> np.ndarray:
    factor = float(factor)
    if abs(factor - 1.0) <= 1e-15:
        return np.ascontiguousarray(fingerprint, dtype=np.float32)
    height, width = fingerprint.shape
    pil = Image.fromarray(np.asarray(fingerprint, dtype=np.float32), mode="F")
    if kind == "crop80":
        crop_h, crop_w = round(height * factor), round(width * factor)
        y0, x0 = (height - crop_h) // 2, (width - crop_w) // 2
        output = pil.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize(
            (width, height), Image.Resampling.LANCZOS
        )
    elif kind == "scale50":
        output = pil.resize(
            (round(width * factor), round(height * factor)), Image.Resampling.LANCZOS
        ).resize((width, height), Image.Resampling.LANCZOS)
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(np.asarray(output), dtype=np.float32)


def support_mask(shape: tuple[int, int], border: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[border : shape[0] - border, border : shape[1] - border] = True
    return mask


def prepare_masked_fingerprints(
    fingerprints: np.ndarray, mask: np.ndarray, kind: str | None = None, factor: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.empty((len(fingerprints), int(mask.sum())), dtype=np.float64)
    for index, fingerprint in enumerate(fingerprints):
        value = fingerprint if kind is None else fingerprint_operator(fingerprint, kind, factor)
        matrix[index] = np.asarray(value[mask], dtype=np.float64)
    return matrix, np.square(matrix)


def masked_ncc_from_matrices(
    residual: np.ndarray,
    image: np.ndarray,
    mask: np.ndarray,
    fingerprint_matrix: np.ndarray,
    fingerprint_square_matrix: np.ndarray,
) -> np.ndarray:
    r = np.asarray(residual[mask], dtype=np.float64)
    intensity = np.asarray(prnu.rgb2gray(image)[mask], dtype=np.float64)
    n = float(r.size)
    sum_r = float(r.sum())
    sum_r2 = float(np.dot(r, r))
    sum_e = fingerprint_matrix @ intensity
    intensity2 = np.square(intensity)
    sum_e2 = fingerprint_square_matrix @ intensity2
    sum_re = fingerprint_matrix @ (r * intensity)
    numerator = sum_re - (sum_r * sum_e / n)
    r_energy = max(sum_r2 - sum_r * sum_r / n, 0.0)
    e_energy = np.maximum(sum_e2 - np.square(sum_e) / n, 0.0)
    denominator = np.sqrt(r_energy * e_energy)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def cache_signature(split: str, manifest_path: Path) -> dict[str, Any]:
    return {
        "schema": 1,
        "split": split,
        "locked_config_sha256": sha256_file(CONFIG_PATH),
        "manifest_sha256": sha256_file(manifest_path),
        "experiment_script_sha256": sha256_file(Path(__file__)),
        "vendor_prnu_sha256": sha256_file(VENDOR / "prnu" / "functions.py"),
        "ffmpeg_sha256": sha256_file(FFMPEG),
        "conditions": list(CONDITIONS),
    }


def extract_features(split: str, force: bool = False) -> dict[str, np.ndarray]:
    config = load_config()
    if split == "development" and FROZEN_CHOICES_PATH.is_file():
        if force:
            raise RuntimeError("Refusing forced development re-extraction after choices were frozen")
        verify_frozen_choices(config)
    if split == "sealed_test":
        verify_frozen_choices(config)
    manifest, data_root, artifact_root = verify_manifest_payload(split, config)
    artifact_root.mkdir(parents=True, exist_ok=True)
    cache_path = artifact_root / "feature_cache.npz"
    signature = cache_signature(split, data_root / "manifest.json")
    if cache_path.is_file() and not force:
        with np.load(cache_path, allow_pickle=False) as stored:
            if json.loads(str(stored["signature"].item())) == signature:
                print(f"{split} feature cache: verified reuse", flush=True)
                return {key: stored[key].copy() for key in stored.files if key != "signature"}

    canvas = (int(config["analysis_canvas"]["height"]), int(config["analysis_canvas"]["width"]))
    sensor_key = "development_devices" if split == "development" else "sealed_test_devices"
    sensors = list(config["dataset"][sensor_key])
    files = manifest["files"]
    references = {
        sensor: [item for item in files if item["sensor"] == sensor and item["role"] == "reference"]
        for sensor in sensors
    }
    queries = [item for item in files if item["role"] == "query"]
    query_counts = {sensor: sum(item["sensor"] == sensor for item in queries) for sensor in sensors}
    if (
        any(len(references[sensor]) != 5 for sensor in sensors)
        or len(queries) != 80
        or any(count != 4 for count in query_counts.values())
    ):
        raise RuntimeError("Enrollment/query tensor is incomplete")

    fingerprints = np.empty((len(sensors), *canvas), dtype=np.float32)
    for sensor_index, sensor in enumerate(sensors):
        images = [read_rgb(data_root / item["local_path"], canvas) for item in references[sensor]]
        fingerprints[sensor_index] = standard_fingerprint(images)
        print(f"{split} fingerprint {sensor_index + 1:02d}/{len(sensors):02d} {sensor}", flush=True)

    bands = int(config["prnu_extraction"]["radial_bands"])
    band_index, radial_centers = radial_index(canvas, bands)
    flat_band_index = band_index.ravel()
    shape = (len(queries), len(CONDITIONS), len(sensors), bands)
    cross = np.zeros(shape, dtype=np.float64)
    observed = np.zeros(shape, dtype=np.float64)
    expected = np.zeros(shape, dtype=np.float64)
    classic_scores = np.full(shape[:-1], np.nan, dtype=np.float64)
    transform_pixel_sha256 = np.empty((len(queries), len(CONDITIONS)), dtype="<U64")
    derivative_file_sha256 = np.empty((len(queries), len(CONDITIONS)), dtype="<U64")

    border = int(config["shared_registration"]["common_support_border_pixels"])
    mask = support_mask(canvas, border)
    mask_sha256 = sha256_array(np.packbits(mask))
    identity_matrix, identity_square = prepare_masked_fingerprints(fingerprints, mask)
    same_support_scores = np.full((len(queries), 3, len(sensors)), np.nan, dtype=np.float64)
    support_conditions = ("clean", "crop80", "scale50")

    geometry_shape = (2, len(queries), *canvas)
    temp_residual_path = artifact_root / ".geometry_residuals.tmp"
    temp_image_path = artifact_root / ".geometry_images.tmp"
    for path in (temp_residual_path, temp_image_path):
        if path.exists():
            path.unlink()
    geometry_residuals = np.memmap(temp_residual_path, mode="w+", dtype=np.float32, shape=geometry_shape)
    geometry_images = np.memmap(
        temp_image_path, mode="w+", dtype=np.uint8, shape=(*geometry_shape, 3)
    )

    try:
        for query_index, item in enumerate(queries):
            source = read_rgb(data_root / item["local_path"], canvas)
            for condition_index, condition in enumerate(CONDITIONS):
                image, derivative_sha256 = transform_query(source, condition)
                transform_pixel_sha256[query_index, condition_index] = sha256_array(image)
                derivative_file_sha256[query_index, condition_index] = (
                    item["sha256"] if condition == "clean" else derivative_sha256
                )
                residual = prnu.extract_single(image, levels=4, sigma=5.0).astype(np.float32)
                residual_fft = np.fft.fft2(residual)
                for target_index, fingerprint in enumerate(fingerprints):
                    target_expected = expected_pattern(image, fingerprint)
                    expected_fft = np.fft.fft2(target_expected)
                    c, o, p = band_terms(residual_fft, expected_fft, flat_band_index, bands)
                    cross[query_index, condition_index, target_index] = c
                    observed[query_index, condition_index, target_index] = o
                    expected[query_index, condition_index, target_index] = p
                    classic_scores[query_index, condition_index, target_index] = correlation(
                        residual, target_expected
                    )
                if condition in support_conditions:
                    support_index = support_conditions.index(condition)
                    same_support_scores[query_index, support_index] = masked_ncc_from_matrices(
                        residual, image, mask, identity_matrix, identity_square
                    )
                if condition in {"crop80", "scale50"}:
                    geometry_index = 0 if condition == "crop80" else 1
                    geometry_residuals[geometry_index, query_index] = residual
                    geometry_images[geometry_index, query_index] = image
            print(
                f"{split} raw query {query_index + 1:03d}/{len(queries):03d} {item['repo_path']}",
                flush=True,
            )
        geometry_residuals.flush()
        geometry_images.flush()
        del identity_matrix, identity_square

        crop_factors = np.asarray(
            config["shared_registration"]["crop80_candidate_retained_fractions"], dtype=np.float64
        )
        scale_factors = np.asarray(
            config["shared_registration"]["scale50_candidate_matched_downsample_fractions"],
            dtype=np.float64,
        )
        registration_crop_scores = np.full(
            (len(queries), len(crop_factors), len(sensors)), np.nan, dtype=np.float64
        )
        registration_scale_scores = np.full(
            (len(queries), len(scale_factors), len(sensors)), np.nan, dtype=np.float64
        )
        for kind, geometry_index, factors, destination in (
            ("crop80", 0, crop_factors, registration_crop_scores),
            ("scale50", 1, scale_factors, registration_scale_scores),
        ):
            for factor_index, factor in enumerate(factors):
                matrix, square = prepare_masked_fingerprints(fingerprints, mask, kind, float(factor))
                for query_index in range(len(queries)):
                    destination[query_index, factor_index] = masked_ncc_from_matrices(
                        geometry_residuals[geometry_index, query_index],
                        geometry_images[geometry_index, query_index],
                        mask,
                        matrix,
                        square,
                    )
                print(f"{split} registration {kind} factor={factor:g}", flush=True)
                del matrix, square

        crop_identity = int(np.flatnonzero(np.isclose(crop_factors, 1.0, atol=0, rtol=0))[0])
        scale_identity = int(np.flatnonzero(np.isclose(scale_factors, 1.0, atol=0, rtol=0))[0])
        if not np.allclose(
            registration_crop_scores[:, crop_identity], same_support_scores[:, 1], atol=1e-12, rtol=0
        ):
            raise RuntimeError("Crop identity operator does not reproduce same-support raw NCC")
        if not np.allclose(
            registration_scale_scores[:, scale_identity], same_support_scores[:, 2], atol=1e-12, rtol=0
        ):
            raise RuntimeError("Scale identity operator does not reproduce same-support raw NCC")

        payload = {
            "fingerprint_sha256": np.asarray([sha256_array(item) for item in fingerprints]),
            "cross": cross,
            "observed": observed,
            "expected": expected,
            "classic_scores": classic_scores,
            "same_support_scores": same_support_scores,
            "registration_crop_scores": registration_crop_scores,
            "registration_scale_scores": registration_scale_scores,
            "crop_factors": crop_factors,
            "scale_factors": scale_factors,
            "transform_pixel_sha256": transform_pixel_sha256,
            "derivative_file_sha256": derivative_file_sha256,
            "query_paths": np.asarray([item["repo_path"] for item in queries]),
            "query_sensors": np.asarray([item["sensor"] for item in queries]),
            "sensors": np.asarray(sensors),
            "device_models": np.asarray([config["dataset"]["device_model"]] * len(sensors)),
            "radial_centers": radial_centers,
            "support_mask_sha256": np.asarray(mask_sha256),
            "support_n_pixels": np.asarray(int(mask.sum()), dtype=np.int64),
        }
        temporary = cache_path.with_suffix(".tmp.npz")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, signature=np.asarray(json.dumps(signature, sort_keys=True)), **payload)
        os.replace(temporary, cache_path)
    finally:
        del geometry_residuals, geometry_images
        for path in (temp_residual_path, temp_image_path):
            if path.exists():
                path.unlink()
    print(f"{split} feature cache {cache_path}", flush=True)
    return payload


def load_features(split: str) -> dict[str, np.ndarray]:
    _, manifest_path, artifact_root = paths_for_split(split)
    cache_path = artifact_root / "feature_cache.npz"
    expected_signature = cache_signature(split, manifest_path)
    with np.load(cache_path, allow_pickle=False) as stored:
        actual_signature = json.loads(str(stored["signature"].item()))
        if actual_signature != expected_signature:
            raise RuntimeError(f"Stale {split} feature cache")
        return {key: stored[key].copy() for key in stored.files if key != "signature"}


def normalized_band_features(features: dict[str, np.ndarray]) -> np.ndarray:
    output = features["cross"] / np.sqrt(features["observed"] * features["expected"] + EPS)
    if not np.isfinite(output).all():
        raise RuntimeError("Nonfinite radial-band feature")
    return output


def fit_weight_bundle(positive: np.ndarray, negative: np.ndarray, radius: np.ndarray) -> dict[str, Any]:
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    if positive.ndim != 2 or negative.ndim != 2 or positive.shape[1] != negative.shape[1]:
        raise ValueError("Weight-fit arrays have incompatible shapes")
    pooled_var = 0.5 * (positive.var(axis=0) + negative.var(axis=0)) + 1e-8
    effect = (positive.mean(axis=0) - negative.mean(axis=0)) / np.sqrt(pooled_var)
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    best_auc = -np.inf
    best_cutoff = 1
    best_empirical = np.zeros(positive.shape[1], dtype=np.float64)
    for cutoff in range(1, positive.shape[1] + 1):
        weight = np.zeros(positive.shape[1], dtype=np.float64)
        weight[:cutoff] = np.maximum(effect[:cutoff], 0.0) / np.sqrt(pooled_var[:cutoff])
        scores = np.r_[positive @ weight, negative @ weight]
        auc = float(roc_auc_score(labels, scores)) if np.ptp(scores) > 0 else 0.5
        if auc > best_auc + 1e-12:
            best_auc = auc
            best_cutoff = cutoff
            best_empirical = weight

    target = np.clip(effect, 0.0, None)
    target /= target.max() + 1e-12
    best = (float("inf"), 0.01, np.ones_like(radius), 0.0)
    for tau in np.geomspace(0.01, 300.0, 500):
        curve = np.exp(-float(tau) * radius**2)
        curve /= curve.max() + 1e-12
        intercept = float(np.mean(target - curve))
        mse = float(np.mean((target - (curve + intercept)) ** 2))
        if mse < best[0] - 1e-15:
            best = (mse, float(tau), curve, intercept)
    gaussian = np.maximum(effect, 0.0) * best[2]
    return {
        "uniform_band_sum": np.ones(positive.shape[1], dtype=np.float64),
        "webcam_empirical_cutoff": best_empirical,
        "webcam_gaussian": gaussian,
        "effect": effect,
        "pooled_variance": pooled_var,
        "empirical_cutoff_bands": int(best_cutoff),
        "empirical_fit_auc": float(best_auc),
        "gaussian_tau": float(best[1]),
        "gaussian_intercept": float(best[3]),
        "gaussian_fit_mse": float(best[0]),
        "n_positive": int(len(positive)),
        "n_negative": int(len(negative)),
    }


def fit_bundle_for_devices(
    band_features: np.ndarray,
    query_sensors: list[str],
    sensors: list[str],
    condition_index: int,
    allowed_devices: set[str],
    radius: np.ndarray,
) -> dict[str, Any]:
    query_indices = [index for index, sensor in enumerate(query_sensors) if sensor in allowed_devices]
    target_indices = [index for index, sensor in enumerate(sensors) if sensor in allowed_devices]
    values = band_features[query_indices, condition_index][:, target_indices, :]
    labels = np.asarray(
        [[query_sensors[q] == sensors[t] for t in target_indices] for q in query_indices], dtype=bool
    )
    if labels.sum() != len(query_indices):
        raise RuntimeError("Training square does not have exactly one positive per query")
    return fit_weight_bundle(values[labels], values[~labels], radius)


def strict_rank(scores: np.ndarray, true_index: int) -> tuple[int, float, int]:
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite gallery score")
    true_score = float(scores[true_index])
    rank = int(np.sum(scores > true_score) + np.sum(scores == true_score))
    top_tie = int(np.sum(scores == scores.max()) > 1)
    return rank, 1.0 / rank, top_tie


def pair_score_table(
    score_tensor: np.ndarray,
    features: dict[str, np.ndarray],
    methods: Iterable[str] = METHODS,
) -> pd.DataFrame:
    methods = tuple(methods)
    sensors = [str(item) for item in features["sensors"]]
    query_sensors = [str(item) for item in features["query_sensors"]]
    query_paths = [str(item) for item in features["query_paths"]]
    if score_tensor.shape != (len(query_paths), len(CONDITIONS), len(methods), len(sensors)):
        raise ValueError(f"Unexpected score tensor shape {score_tensor.shape}")
    rows: list[dict[str, Any]] = []
    for q, (query, query_sensor) in enumerate(zip(query_paths, query_sensors, strict=True)):
        for c, condition in enumerate(CONDITIONS):
            for m, method in enumerate(methods):
                for t, target in enumerate(sensors):
                    rows.append(
                        {
                            "query": query,
                            "query_order": q,
                            "query_sensor": query_sensor,
                            "condition": condition,
                            "method": method,
                            "target_sensor": target,
                            "is_true": int(query_sensor == target),
                            "score": float(score_tensor[q, c, m, t]),
                        }
                    )
    return pd.DataFrame(rows)


def query_metrics_from_pair_scores(scores: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    rows: list[dict[str, Any]] = []
    top_ties = 0
    keys = ["query", "query_order", "query_sensor", "condition", "method"]
    for values, group in scores.groupby(keys, sort=False):
        true_rows = np.flatnonzero(group.is_true.to_numpy(dtype=int) == 1)
        if len(group) != 20 or len(true_rows) != 1:
            raise RuntimeError("Incomplete pair-score gallery")
        rank, reciprocal_rank, tie = strict_rank(group.score.to_numpy(dtype=float), int(true_rows[0]))
        gallery_scores = group.score.to_numpy(dtype=float)
        true_score = float(gallery_scores[int(true_rows[0])])
        top_ties += tie
        rows.append(
            {
                "query": values[0],
                "query_order": int(values[1]),
                "query_sensor": values[2],
                "condition": values[3],
                "method": values[4],
                "rank": rank,
                "rank1": int(rank == 1),
                "reciprocal_rank": reciprocal_rank,
                "true_score_tie_size": int(np.sum(gallery_scores == true_score)),
                "top_score_tie_size": int(np.sum(gallery_scores == gallery_scores.max())),
            }
        )
    return pd.DataFrame(rows), int(top_ties)


def method_metrics_from_queries(query_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (condition, method), group in query_metrics.groupby(["condition", "method"], sort=False):
        devices = group.groupby("query_sensor").agg(
            rank1=("rank1", "mean"), mrr=("reciprocal_rank", "mean")
        )
        rows.append(
            {
                "condition": condition,
                "method": method,
                "device_macro_rank1": float(devices.rank1.mean()),
                "device_macro_mrr": float(devices.mrr.mean()),
                "n_devices": int(len(devices)),
                "n_queries": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def aggregate_method_metrics(query_metrics: pd.DataFrame) -> pd.DataFrame:
    stress = query_metrics[query_metrics.condition.isin(STRESS_CONDITIONS)].copy()
    stress_device = (
        stress.groupby(["query_sensor", "method", "condition"], as_index=False)
        .agg(rank1=("rank1", "mean"), mrr=("reciprocal_rank", "mean"))
        .groupby(["query_sensor", "method"], as_index=False)
        .agg(stress_rank1=("rank1", "mean"), stress_mrr=("mrr", "mean"))
    )
    clean_device = (
        query_metrics[query_metrics.condition.eq("clean")]
        .groupby(["query_sensor", "method"], as_index=False)
        .agg(clean_rank1=("rank1", "mean"), clean_mrr=("reciprocal_rank", "mean"))
    )
    merged = stress_device.merge(clean_device, on=["query_sensor", "method"], validate="one_to_one")
    return (
        merged.groupby("method", as_index=False)
        .agg(
            device_macro_stress_rank1=("stress_rank1", "mean"),
            device_macro_clean_rank1=("clean_rank1", "mean"),
            device_macro_stress_mrr=("stress_mrr", "mean"),
            device_macro_clean_mrr=("clean_mrr", "mean"),
            n_devices=("query_sensor", "nunique"),
        )
    )


def legacy_weight(legacy: dict[str, Any], condition: str, method: str) -> np.ndarray:
    source_method = {
        "legacy_chi_empirical_cutoff": "empirical_cutoff",
        "legacy_chi_gaussian": "gaussian_weighting",
    }[method]
    return np.asarray(legacy["weights"][condition][source_method], dtype=np.float64)


def validate_legacy_weights(legacy: dict[str, Any], radial_centers: np.ndarray) -> None:
    if legacy.get("status") != "FROZEN_BEFORE_PHYSRES4_QUERY_SCORING":
        raise RuntimeError("Legacy weights are not the frozen PHYSRES4 artifact")
    if set(legacy.get("weights", {})) != set(CONDITIONS):
        raise RuntimeError("Legacy condition set disagrees with this protocol")
    legacy_centers = np.asarray(legacy.get("radial_centers", []), dtype=np.float64)
    if legacy_centers.shape != radial_centers.shape or not np.allclose(
        legacy_centers, radial_centers, atol=1e-15, rtol=0
    ):
        raise RuntimeError("Legacy and current radial bands are not aligned")
    for condition in CONDITIONS:
        for method in ("legacy_chi_empirical_cutoff", "legacy_chi_gaussian"):
            weight = legacy_weight(legacy, condition, method)
            if weight.shape != radial_centers.shape or not np.isfinite(weight).all():
                raise RuntimeError(f"Invalid legacy weight: {condition}/{method}")


def score_development_oof(
    features: dict[str, np.ndarray], config: dict[str, Any], legacy: dict[str, Any]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    band_features = normalized_band_features(features)
    sensors = [str(item) for item in features["sensors"]]
    query_sensors = [str(item) for item in features["query_sensors"]]
    radius = np.asarray(features["radial_centers"], dtype=np.float64)
    scores = np.full((len(query_sensors), len(CONDITIONS), len(METHODS), len(sensors)), np.nan)
    fit_rows: list[dict[str, Any]] = []
    for fold_name, held_devices_raw in config["development_outer_folds"].items():
        held_devices = set(held_devices_raw)
        train_devices = set(sensors) - held_devices
        held_queries = [index for index, sensor in enumerate(query_sensors) if sensor in held_devices]
        if len(held_queries) != 16 or len(train_devices) != 16:
            raise RuntimeError(f"Unexpected fold geometry for {fold_name}")
        for c, condition in enumerate(CONDITIONS):
            bundle = fit_bundle_for_devices(
                band_features, query_sensors, sensors, c, train_devices, radius
            )
            weights = {
                "legacy_chi_empirical_cutoff": legacy_weight(
                    legacy, condition, "legacy_chi_empirical_cutoff"
                ),
                "legacy_chi_gaussian": legacy_weight(legacy, condition, "legacy_chi_gaussian"),
                "uniform_band_sum": bundle["uniform_band_sum"],
                "webcam_empirical_cutoff": bundle["webcam_empirical_cutoff"],
                "webcam_gaussian": bundle["webcam_gaussian"],
            }
            for q in held_queries:
                scores[q, c, METHODS.index("classic_ncc")] = features["classic_scores"][q, c]
                for method, weight in weights.items():
                    scores[q, c, METHODS.index(method)] = band_features[q, c] @ weight
            fit_rows.append(
                {
                    "fold": fold_name,
                    "condition": condition,
                    "train_devices": len(train_devices),
                    "held_devices": len(held_devices),
                    "n_positive": bundle["n_positive"],
                    "n_negative": bundle["n_negative"],
                    "empirical_cutoff_bands": bundle["empirical_cutoff_bands"],
                    "empirical_fit_auc": bundle["empirical_fit_auc"],
                    "gaussian_tau": bundle["gaussian_tau"],
                    "gaussian_fit_mse": bundle["gaussian_fit_mse"],
                }
            )
    if not np.isfinite(scores).all():
        raise RuntimeError("OOF score tensor contains unfilled/nonfinite values")
    return scores, fit_rows


def select_adaptive_candidate(aggregate: pd.DataFrame, config: dict[str, Any]) -> str:
    candidates = aggregate[aggregate.method.isin(ADAPTIVE_CANDIDATES)].set_index("method")
    tie_order = list(config["weight_transfer"]["candidate_selection"]["fixed_tie_order"])
    if set(candidates.index) != set(ADAPTIVE_CANDIDATES):
        raise RuntimeError("Development candidate metric missing")
    keys: dict[str, tuple[float, float, float, int]] = {}
    for method, row in candidates.iterrows():
        keys[method] = (
            float(row.device_macro_stress_rank1),
            float(row.device_macro_clean_rank1),
            float(row.device_macro_stress_mrr),
            -tie_order.index(method),
        )
    return max(keys, key=keys.get)


def registration_tables(features: dict[str, np.ndarray], kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    sensors = [str(item) for item in features["sensors"]]
    query_sensors = [str(item) for item in features["query_sensors"]]
    query_paths = [str(item) for item in features["query_paths"]]
    if kind == "crop80":
        values = features["registration_crop_scores"]
        factors = features["crop_factors"]
    elif kind == "scale50":
        values = features["registration_scale_scores"]
        factors = features["scale_factors"]
    else:
        raise ValueError(kind)
    pair_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    for q, (query, query_sensor) in enumerate(zip(query_paths, query_sensors, strict=True)):
        true_index = sensors.index(query_sensor)
        for f, factor in enumerate(factors):
            rank, reciprocal_rank, top_tie = strict_rank(values[q, f], true_index)
            true_score = float(values[q, f, true_index])
            query_rows.append(
                {
                    "kind": kind,
                    "query": query,
                    "query_order": q,
                    "query_sensor": query_sensor,
                    "factor": float(factor),
                    "rank": rank,
                    "rank1": int(rank == 1),
                    "reciprocal_rank": reciprocal_rank,
                    "top_tie": top_tie,
                    "true_score_tie_size": int(np.sum(values[q, f] == true_score)),
                    "top_score_tie_size": int(np.sum(values[q, f] == values[q, f].max())),
                }
            )
            for t, target in enumerate(sensors):
                pair_rows.append(
                    {
                        "kind": kind,
                        "query": query,
                        "query_order": q,
                        "query_sensor": query_sensor,
                        "factor": float(factor),
                        "target_sensor": target,
                        "is_true": int(target == query_sensor),
                        "score": float(values[q, f, t]),
                    }
                )
    return pd.DataFrame(pair_rows), pd.DataFrame(query_rows)


def registration_factor_metrics(query_rows: pd.DataFrame) -> pd.DataFrame:
    by_device = (
        query_rows.groupby(["kind", "factor", "query_sensor"], as_index=False)
        .agg(rank1=("rank1", "mean"), mrr=("reciprocal_rank", "mean"))
    )
    return (
        by_device.groupby(["kind", "factor"], as_index=False)
        .agg(
            device_macro_rank1=("rank1", "mean"),
            device_macro_mrr=("mrr", "mean"),
            n_devices=("query_sensor", "nunique"),
        )
    )


def select_registration_factor(metrics: pd.DataFrame, kind: str) -> float:
    subset = metrics[metrics.kind.eq(kind)]
    if subset.empty:
        raise RuntimeError(f"No registration metrics for {kind}")
    rows = list(subset.itertuples(index=False))
    winner = max(
        rows,
        key=lambda row: (
            float(row.device_macro_rank1),
            float(row.device_macro_mrr),
            -abs(float(row.factor) - 1.0),
            -float(row.factor),
        ),
    )
    return float(winner.factor)


def jsonable_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in bundle.items():
        if isinstance(value, np.ndarray):
            output[key] = value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            output[key] = value.item()
        else:
            output[key] = value
    return output


def fit_development() -> dict[str, Any]:
    start = time.time()
    config = load_config()
    if FROZEN_CHOICES_PATH.exists():
        raise RuntimeError("Refusing to overwrite an existing development freeze")
    sealed_manifest = json.loads((ROOT / "data" / "sealed_test" / "manifest.json").read_text())
    sealed_root = ROOT / "data" / "sealed_test"
    present_sealed_payloads = [
        item["local_path"] for item in sealed_manifest["files"] if (sealed_root / item["local_path"]).exists()
    ]
    if present_sealed_payloads:
        raise RuntimeError(
            f"Refusing development selection after sealed pixels exist ({len(present_sealed_payloads)} files)"
        )
    if (ROOT / "artifacts" / "sealed_test" / "feature_cache.npz").exists():
        raise RuntimeError("Refusing development selection after a sealed-test feature cache exists")
    features = load_features("development")
    legacy = json.loads(LEGACY_WEIGHTS_PATH.read_text(encoding="utf-8"))
    validate_legacy_weights(legacy, np.asarray(features["radial_centers"], dtype=np.float64))
    if [str(item) for item in features["sensors"]] != config["dataset"]["development_devices"]:
        raise RuntimeError("Development feature/device order mismatch")
    scores_tensor, fold_fit_rows = score_development_oof(features, config, legacy)
    pair_scores = pair_score_table(scores_tensor, features)
    query_metrics, top_ties = query_metrics_from_pair_scores(pair_scores)
    method_metrics = method_metrics_from_queries(query_metrics)
    aggregate = aggregate_method_metrics(query_metrics)
    selected_candidate = select_adaptive_candidate(aggregate, config)

    crop_pairs, crop_queries = registration_tables(features, "crop80")
    scale_pairs, scale_queries = registration_tables(features, "scale50")
    registration_pairs = pd.concat([crop_pairs, scale_pairs], ignore_index=True)
    registration_queries = pd.concat([crop_queries, scale_queries], ignore_index=True)
    registration_metrics = registration_factor_metrics(registration_queries)
    selected_crop = select_registration_factor(registration_metrics, "crop80")
    selected_scale = select_registration_factor(registration_metrics, "scale50")

    band_features = normalized_band_features(features)
    sensors = [str(item) for item in features["sensors"]]
    query_sensors = [str(item) for item in features["query_sensors"]]
    radius = np.asarray(features["radial_centers"], dtype=np.float64)
    full_bundles: dict[str, Any] = {}
    for c, condition in enumerate(CONDITIONS):
        bundle = fit_bundle_for_devices(
            band_features, query_sensors, sensors, c, set(sensors), radius
        )
        full_bundles[condition] = jsonable_bundle(bundle)

    _, development_manifest_path, artifact_root = paths_for_split("development")
    artifact_root.mkdir(parents=True, exist_ok=True)
    pair_scores.to_csv(artifact_root / "oof_pair_scores.csv", index=False)
    query_metrics.to_csv(artifact_root / "oof_query_metrics.csv", index=False)
    method_metrics.to_csv(artifact_root / "oof_method_metrics.csv", index=False)
    aggregate.to_csv(artifact_root / "oof_aggregate_metrics.csv", index=False)
    pd.DataFrame(fold_fit_rows).to_csv(artifact_root / "fold_weight_fits.csv", index=False)
    registration_pairs.to_csv(artifact_root / "registration_pair_scores.csv", index=False)
    registration_queries.to_csv(artifact_root / "registration_query_metrics.csv", index=False)
    registration_metrics.to_csv(artifact_root / "registration_factor_metrics.csv", index=False)

    result_artifacts = [
        "oof_pair_scores.csv",
        "oof_query_metrics.csv",
        "oof_method_metrics.csv",
        "oof_aggregate_metrics.csv",
        "fold_weight_fits.csv",
        "registration_pair_scores.csv",
        "registration_query_metrics.csv",
        "registration_factor_metrics.csv",
    ]
    frozen = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "status": "FROZEN_BEFORE_SEALED_TEST_PIXEL_DOWNLOAD",
        "study_status": config["study_status"],
        "selected_adaptive_candidate": selected_candidate,
        "selected_registration": {"crop80": selected_crop, "scale50": selected_scale},
        "candidate_tie_rule": config["weight_transfer"]["candidate_selection"],
        "registration_tie_rule": config["shared_registration"]["development_selection"],
        "weights": full_bundles,
        "development_oof_aggregate": aggregate.to_dict(orient="records"),
        "development_registration_metrics": registration_metrics.to_dict(orient="records"),
        "development_top_ties": int(top_ties),
        "claim_boundary": config["dataset"]["claim_boundary"],
        "hashes": {
            "locked_config_sha256": sha256_file(CONFIG_PATH),
            "protocol_sha256": sha256_file(ROOT / "protocol.md"),
            "pre_payload_amendment_sha256": sha256_file(AMENDMENT_PATH),
            "pre_score_implementation_log_sha256": sha256_file(PRE_SCORE_LOG_PATH),
            "development_manifest_sha256": sha256_file(development_manifest_path),
            "sealed_test_manifest_sha256": sha256_file(
                ROOT / "data" / "sealed_test" / "manifest.json"
            ),
            "development_feature_cache_sha256": sha256_file(artifact_root / "feature_cache.npz"),
            "experiment_script_sha256": sha256_file(Path(__file__)),
            "legacy_weights_sha256": sha256_file(LEGACY_WEIGHTS_PATH),
            "vendor_prnu_sha256": sha256_file(VENDOR / "prnu" / "functions.py"),
            "ffmpeg_sha256": sha256_file(FFMPEG),
            "development_result_artifacts": {
                name: sha256_file(artifact_root / name) for name in result_artifacts
            },
        },
        "runtime_seconds": time.time() - start,
    }
    atomic_json(FROZEN_CHOICES_PATH, frozen)
    print(json.dumps(frozen, indent=2), flush=True)
    return frozen


def verify_frozen_choices(config: dict[str, Any]) -> dict[str, Any]:
    """Load the development freeze and fail closed on any changed dependency."""

    if not FROZEN_CHOICES_PATH.is_file():
        raise RuntimeError("Development choices have not been frozen")
    frozen = json.loads(FROZEN_CHOICES_PATH.read_text(encoding="utf-8"))
    if frozen.get("status") != "FROZEN_BEFORE_SEALED_TEST_PIXEL_DOWNLOAD":
        raise RuntimeError("Development artifact is not marked frozen")
    expected = {
        "locked_config_sha256": CONFIG_PATH,
        "protocol_sha256": ROOT / "protocol.md",
        "pre_payload_amendment_sha256": AMENDMENT_PATH,
        "pre_score_implementation_log_sha256": PRE_SCORE_LOG_PATH,
        "development_manifest_sha256": ROOT / "data" / "development" / "manifest.json",
        "sealed_test_manifest_sha256": ROOT / "data" / "sealed_test" / "manifest.json",
        "development_feature_cache_sha256": ROOT / "artifacts" / "development" / "feature_cache.npz",
        "experiment_script_sha256": Path(__file__),
        "legacy_weights_sha256": LEGACY_WEIGHTS_PATH,
        "vendor_prnu_sha256": VENDOR / "prnu" / "functions.py",
        "ffmpeg_sha256": FFMPEG,
    }
    for key, path in expected.items():
        if frozen.get("hashes", {}).get(key) != sha256_file(path):
            raise RuntimeError(f"Frozen dependency changed: {key} ({path})")
    development_root = ROOT / "artifacts" / "development"
    for name, expected_sha in frozen["hashes"]["development_result_artifacts"].items():
        if sha256_file(development_root / name) != expected_sha:
            raise RuntimeError(f"Frozen development result changed: {name}")
    sealed_manifest = json.loads((ROOT / "data" / "sealed_test" / "manifest.json").read_text())
    sealed_payload_present = any(
        (ROOT / "data" / "sealed_test" / item["local_path"]).exists()
        for item in sealed_manifest["files"]
    )
    if sealed_payload_present or SEALED_OPEN_RECEIPT_PATH.exists():
        if not SEALED_OPEN_RECEIPT_PATH.is_file():
            raise RuntimeError("Sealed payload exists without the pre-download freeze anchor")
        receipt = json.loads(SEALED_OPEN_RECEIPT_PATH.read_text(encoding="utf-8"))
        if receipt.get("status") != "SEALED_TEST_OPENED_WITH_FROZEN_CHOICES":
            raise RuntimeError("Sealed-test open receipt status is invalid")
        if receipt.get("frozen_dev_choices_sha256") != sha256_file(FROZEN_CHOICES_PATH):
            raise RuntimeError("Frozen choices changed after sealed-test opening")
        if receipt.get("sealed_test_manifest_sha256") != sha256_file(
            ROOT / "data" / "sealed_test" / "manifest.json"
        ):
            raise RuntimeError("Sealed-test manifest changed after opening")
    return frozen


def score_test_methods(
    features: dict[str, np.ndarray], frozen: dict[str, Any], legacy: dict[str, Any]
) -> np.ndarray:
    """Apply every fixed method to TEST20 without fitting or selection."""

    band_features = normalized_band_features(features)
    scores = np.full(
        (
            len(features["query_paths"]),
            len(CONDITIONS),
            len(METHODS),
            len(features["sensors"]),
        ),
        np.nan,
        dtype=np.float64,
    )
    scores[:, :, METHODS.index("classic_ncc"), :] = features["classic_scores"]
    for c, condition in enumerate(CONDITIONS):
        weights = {
            "legacy_chi_empirical_cutoff": legacy_weight(
                legacy, condition, "legacy_chi_empirical_cutoff"
            ),
            "legacy_chi_gaussian": legacy_weight(legacy, condition, "legacy_chi_gaussian"),
            "uniform_band_sum": np.asarray(
                frozen["weights"][condition]["uniform_band_sum"], dtype=np.float64
            ),
            "webcam_empirical_cutoff": np.asarray(
                frozen["weights"][condition]["webcam_empirical_cutoff"], dtype=np.float64
            ),
            "webcam_gaussian": np.asarray(
                frozen["weights"][condition]["webcam_gaussian"], dtype=np.float64
            ),
        }
        for method, weight in weights.items():
            if weight.shape != (band_features.shape[-1],) or not np.isfinite(weight).all():
                raise RuntimeError(f"Invalid frozen weight for {condition}/{method}")
            scores[:, c, METHODS.index(method), :] = band_features[:, c] @ weight
    if not np.isfinite(scores).all():
        raise RuntimeError("Sealed-test method tensor is incomplete/nonfinite")
    return scores


def device_rank1_vector(
    query_metrics: pd.DataFrame,
    sensors: list[str],
    method: str,
    conditions: Iterable[str],
) -> np.ndarray:
    conditions = tuple(conditions)
    subset = query_metrics[
        query_metrics.method.eq(method) & query_metrics.condition.isin(conditions)
    ]
    counts = subset.groupby(["query_sensor", "condition"]).size()
    expected_index = pd.MultiIndex.from_product([sensors, conditions])
    if set(counts.index) != set(expected_index) or not (counts == 4).all():
        raise RuntimeError(f"Endpoint does not contain four queries per device-condition: {method}")
    by_condition = (
        subset.groupby(["query_sensor", "condition"], as_index=False)
        .rank1.mean()
        .groupby("query_sensor")
        .rank1.mean()
    )
    if set(by_condition.index) != set(sensors):
        raise RuntimeError(f"Incomplete device endpoint for {method}/{conditions}")
    return by_condition.reindex(sensors).to_numpy(dtype=np.float64)


def factor_rank1_vector(
    registration_queries: pd.DataFrame,
    sensors: list[str],
    kind: str,
    factor: float,
) -> np.ndarray:
    subset = registration_queries[
        registration_queries.kind.eq(kind)
        & np.isclose(registration_queries.factor.to_numpy(dtype=float), float(factor), atol=1e-12, rtol=0)
    ]
    counts = subset.groupby("query_sensor").size()
    if set(counts.index) != set(sensors) or not (counts == 4).all():
        raise RuntimeError(f"Registration endpoint does not contain four queries per device: {kind}/{factor}")
    values = subset.groupby("query_sensor").rank1.mean()
    if set(values.index) != set(sensors):
        raise RuntimeError(f"Incomplete registration endpoint for {kind}/{factor}")
    return values.reindex(sensors).to_numpy(dtype=np.float64)


def score_matrix_query_rows(
    values: np.ndarray,
    features: dict[str, np.ndarray],
    *,
    kind: str,
    factor: float,
) -> pd.DataFrame:
    sensors = [str(item) for item in features["sensors"]]
    query_sensors = [str(item) for item in features["query_sensors"]]
    query_paths = [str(item) for item in features["query_paths"]]
    if values.shape != (len(query_paths), len(sensors)):
        raise ValueError("Registration score matrix has the wrong shape")
    rows: list[dict[str, Any]] = []
    for q, (query, query_sensor) in enumerate(zip(query_paths, query_sensors, strict=True)):
        rank, reciprocal_rank, top_tie = strict_rank(values[q], sensors.index(query_sensor))
        true_score = float(values[q, sensors.index(query_sensor)])
        rows.append(
            {
                "kind": kind,
                "query": query,
                "query_order": q,
                "query_sensor": query_sensor,
                "factor": float(factor),
                "rank": rank,
                "rank1": int(rank == 1),
                "reciprocal_rank": reciprocal_rank,
                "top_tie": top_tie,
                "true_score_tie_size": int(np.sum(values[q] == true_score)),
                "top_score_tie_size": int(np.sum(values[q] == values[q].max())),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_summary(
    label: str,
    treatment: np.ndarray,
    baseline: np.ndarray,
    indices: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    treatment = np.asarray(treatment, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    if treatment.shape != baseline.shape or treatment.shape != (20,):
        raise ValueError(f"Invalid bootstrap vectors for {label}")
    if not np.isfinite(treatment).all() or not np.isfinite(baseline).all():
        raise ValueError(f"Nonfinite bootstrap endpoint for {label}")
    if indices.shape != (BOOTSTRAPS, 20) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"Invalid bootstrap index tensor for {label}")
    if int(indices.min()) < 0 or int(indices.max()) >= 20:
        raise ValueError(f"Out-of-range bootstrap index for {label}")
    delta = treatment - baseline
    replicates = delta[indices].mean(axis=1)
    return (
        {
            "endpoint": label,
            "estimate": float(delta.mean()),
            "lo95": float(np.quantile(replicates, 0.025)),
            "hi95": float(np.quantile(replicates, 0.975)),
            "n_devices": int(len(delta)),
        },
        replicates,
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 0 else float("nan")


def weight_diagnostic_table(
    frozen: dict[str, Any], legacy: dict[str, Any], aggregate: pd.DataFrame
) -> pd.DataFrame:
    performance = aggregate.set_index("method")
    selected = frozen["selected_adaptive_candidate"]
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        fresh_bundle = frozen["weights"][condition]
        for legacy_name, fresh_name, legacy_key in (
            ("legacy_chi_empirical_cutoff", "webcam_empirical_cutoff", "empirical_cutoff"),
            ("legacy_chi_gaussian", "webcam_gaussian", "gaussian_weighting"),
        ):
            old = np.asarray(legacy["weights"][condition][legacy_key], dtype=np.float64)
            new = np.asarray(fresh_bundle[fresh_name], dtype=np.float64)
            old_unit = old / (np.sum(np.abs(old)) + EPS)
            new_unit = new / (np.sum(np.abs(new)) + EPS)
            pearson = correlation(old, new) if np.ptp(old) > 0 and np.ptp(new) > 0 else float("nan")
            rows.append(
                {
                    "condition": condition,
                    "legacy_method": legacy_name,
                    "matched_webcam_method": fresh_name,
                    "selected_webcam_candidate": int(fresh_name == selected),
                    "weight_cosine": cosine_similarity(old, new),
                    "weight_pearson": pearson,
                    "unit_l1_distance": float(np.sum(np.abs(old_unit - new_unit))),
                    "legacy_nonzero_bands": int(np.count_nonzero(old)),
                    "webcam_nonzero_bands": int(np.count_nonzero(new)),
                    "legacy_stress_rank1": float(
                        performance.loc[legacy_name, "device_macro_stress_rank1"]
                    ),
                    "webcam_stress_rank1": float(
                        performance.loc[fresh_name, "device_macro_stress_rank1"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def score_test() -> dict[str, Any]:
    """Run the single frozen TEST20 analysis and serialize all audit artifacts."""

    start = time.time()
    config = load_config()
    frozen = verify_frozen_choices(config)
    features = load_features("sealed_test")
    sensors = [str(item) for item in features["sensors"]]
    if sensors != config["dataset"]["sealed_test_devices"]:
        raise RuntimeError("Sealed-test feature/device order mismatch")
    artifact_root = ROOT / "artifacts" / "sealed_test"
    summary_path = artifact_root / "test_summary.json"
    if summary_path.exists():
        raise RuntimeError("Refusing to rerun the sealed-test analysis; test_summary.json already exists")
    legacy = json.loads(LEGACY_WEIGHTS_PATH.read_text(encoding="utf-8"))
    validate_legacy_weights(legacy, np.asarray(features["radial_centers"], dtype=np.float64))
    scores_tensor = score_test_methods(features, frozen, legacy)
    pair_scores = pair_score_table(scores_tensor, features)
    query_metrics, method_top_ties = query_metrics_from_pair_scores(pair_scores)
    method_metrics = method_metrics_from_queries(query_metrics)
    aggregate = aggregate_method_metrics(query_metrics)

    registration_pair_parts: list[pd.DataFrame] = []
    registration_query_parts: list[pd.DataFrame] = []
    for kind in ("crop80", "scale50"):
        pairs, queries = registration_tables(features, kind)
        registration_pair_parts.append(pairs)
        registration_query_parts.append(queries)
    registration_pairs = pd.concat(registration_pair_parts, ignore_index=True)
    registration_queries = pd.concat(registration_query_parts, ignore_index=True)
    registration_metrics = registration_factor_metrics(registration_queries)

    clean_support = score_matrix_query_rows(
        features["same_support_scores"][:, 0], features, kind="clean_support", factor=1.0
    )
    clean_support_vector = clean_support.groupby("query_sensor").rank1.mean().reindex(sensors).to_numpy()

    rng = np.random.default_rng(int(config["bootstrap"]["seed"]))
    indices = rng.integers(0, len(sensors), size=(BOOTSTRAPS, len(sensors)), dtype=np.int16)
    selected_method = str(frozen["selected_adaptive_candidate"])
    bootstrap_rows: list[dict[str, Any]] = []
    replicate_columns: dict[str, np.ndarray] = {}
    for endpoint, conditions in (
        ("adaptive_stress", STRESS_CONDITIONS),
        ("adaptive_clean", ("clean",)),
        *((f"adaptive_{condition}", (condition,)) for condition in STRESS_CONDITIONS),
    ):
        treatment = device_rank1_vector(query_metrics, sensors, selected_method, conditions)
        baseline = device_rank1_vector(query_metrics, sensors, "classic_ncc", conditions)
        row, replicates = bootstrap_summary(endpoint, treatment, baseline, indices)
        row.update({"treatment": selected_method, "baseline": "classic_ncc"})
        bootstrap_rows.append(row)
        replicate_columns[endpoint] = replicates

    selected_crop = float(frozen["selected_registration"]["crop80"])
    selected_scale = float(frozen["selected_registration"]["scale50"])
    registration_vectors: dict[str, dict[str, np.ndarray]] = {}
    for kind, selected_factor in (("crop80", selected_crop), ("scale50", selected_scale)):
        selected_vector = factor_rank1_vector(registration_queries, sensors, kind, selected_factor)
        identity_vector = factor_rank1_vector(registration_queries, sensors, kind, 1.0)
        row, replicates = bootstrap_summary(
            f"registration_{kind}", selected_vector, identity_vector, indices
        )
        row.update(
            {
                "treatment": f"factor_{selected_factor:g}",
                "baseline": "factor_1_raw_same_support",
            }
        )
        bootstrap_rows.append(row)
        replicate_columns[f"registration_{kind}"] = replicates
        registration_vectors[kind] = {"selected": selected_vector, "identity": identity_vector}

    bootstrap = pd.DataFrame(bootstrap_rows)
    adaptive_stress = bootstrap[bootstrap.endpoint.eq("adaptive_stress")].iloc[0]
    adaptive_clean = bootstrap[bootstrap.endpoint.eq("adaptive_clean")].iloc[0]
    stress_condition_rows = bootstrap[bootstrap.endpoint.str.startswith("adaptive_")].copy()
    stress_condition_rows = stress_condition_rows[
        stress_condition_rows.endpoint.isin([f"adaptive_{item}" for item in STRESS_CONDITIONS])
    ]
    crop_row = bootstrap[bootstrap.endpoint.eq("registration_crop80")].iloc[0]
    scale_row = bootstrap[bootstrap.endpoint.eq("registration_scale50")].iloc[0]

    crop_raw = registration_vectors["crop80"]["identity"]
    crop_registered = registration_vectors["crop80"]["selected"]
    clean_accuracy = float(clean_support_vector.mean())
    crop_raw_accuracy = float(crop_raw.mean())
    crop_registered_accuracy = float(crop_registered.mean())
    clean_to_crop_gap = clean_accuracy - crop_raw_accuracy
    fraction_gap_closed = (
        float((crop_registered_accuracy - crop_raw_accuracy) / clean_to_crop_gap)
        if clean_to_crop_gap > 0
        else float("nan")
    )

    gates = {
        "adaptive_promotion": {
            "selected_method": selected_method,
            "stress_delta_ge_0p05": bool(
                adaptive_stress["estimate"]
                >= float(config["decision_gates"]["adaptive_promotion"]["stress_rank1_delta_at_least"])
            ),
            "stress_delta_ci_low_gt_zero": bool(adaptive_stress["lo95"] > 0.0),
            "clean_delta_ge_minus_0p01": bool(
                adaptive_clean["estimate"]
                >= float(config["decision_gates"]["adaptive_promotion"]["clean_rank1_delta_at_least"])
            ),
            "no_stress_condition_delta_below_minus_0p05": bool(
                stress_condition_rows["estimate"].min()
                >= float(
                    config["decision_gates"]["adaptive_promotion"][
                        "no_single_stress_condition_delta_below"
                    ]
                )
            ),
            "minimum_20_devices": len(sensors)
            >= int(config["decision_gates"]["minimum_valid_devices"]),
        },
        "crop_registration": {
            "selected_factor": selected_crop,
            "rank1_delta_ge_0p20": bool(
                crop_row["estimate"]
                >= float(config["decision_gates"]["crop_registration"]["rank1_delta_at_least"])
            ),
            "rank1_delta_ci_low_gt_zero": bool(crop_row["lo95"] > 0.0),
            "fraction_clean_to_raw_gap_closed_ge_0p50": bool(
                np.isfinite(fraction_gap_closed)
                and fraction_gap_closed
                >= float(
                    config["decision_gates"]["crop_registration"][
                        "fraction_clean_to_raw_crop_gap_closed_at_least"
                    ]
                )
            ),
            "minimum_20_devices": len(sensors)
            >= int(config["decision_gates"]["minimum_valid_devices"]),
        },
        "scale_matched_operator": {
            "selected_factor": selected_scale,
            "noninferiority_ci_low_ge_minus_0p025": bool(
                scale_row["lo95"]
                >= float(
                    config["decision_gates"]["scale_matched_operator"][
                        "rank1_delta_ci_low_at_least"
                    ]
                )
            ),
            "improvement_ci_low_gt_zero": bool(scale_row["lo95"] > 0.0),
            "minimum_20_devices": len(sensors)
            >= int(config["decision_gates"]["minimum_valid_devices"]),
        },
    }
    for family_name in ("adaptive_promotion", "crop_registration"):
        family = gates[family_name]
        decision_values = [value for key, value in family.items() if isinstance(value, bool)]
        family["all_required_gates_pass"] = bool(all(decision_values))
    gates["scale_matched_operator"]["noninferiority_pass"] = bool(
        gates["scale_matched_operator"]["noninferiority_ci_low_ge_minus_0p025"]
        and gates["scale_matched_operator"]["minimum_20_devices"]
    )
    gates["scale_matched_operator"]["improvement_supported"] = bool(
        gates["scale_matched_operator"]["improvement_ci_low_gt_zero"]
        and gates["scale_matched_operator"]["minimum_20_devices"]
    )

    diagnostics = weight_diagnostic_table(frozen, legacy, aggregate)
    provenance_rows = []
    for q, query in enumerate(features["query_paths"]):
        for c, condition in enumerate(CONDITIONS):
            provenance_rows.append(
                {
                    "query": str(query),
                    "query_sensor": str(features["query_sensors"][q]),
                    "condition": condition,
                    "decoded_pixel_sha256": str(features["transform_pixel_sha256"][q, c]),
                    "derivative_file_sha256": str(features["derivative_file_sha256"][q, c]),
                }
            )
    provenance = pd.DataFrame(provenance_rows)

    artifact_root.mkdir(parents=True, exist_ok=True)
    tables = {
        "pair_scores.csv": pair_scores,
        "query_metrics.csv": query_metrics,
        "method_metrics.csv": method_metrics,
        "aggregate_metrics.csv": aggregate,
        "registration_pair_scores.csv": registration_pairs,
        "registration_query_metrics.csv": registration_queries,
        "registration_factor_metrics.csv": registration_metrics,
        "clean_support_query_metrics.csv": clean_support,
        "bootstrap_summary.csv": bootstrap,
        "weight_transfer_diagnostics.csv": diagnostics,
        "transform_provenance.csv": provenance,
    }
    for name, table in tables.items():
        table.to_csv(artifact_root / name, index=False)
    replicate_path = artifact_root / "bootstrap_replicates.npz"
    with replicate_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            device_indices=indices,
            device_order=np.asarray(sensors),
            **replicate_columns,
        )

    _, test_manifest_path, _ = paths_for_split("sealed_test")
    result_hashes = {name: sha256_file(artifact_root / name) for name in tables}
    result_hashes[replicate_path.name] = sha256_file(replicate_path)
    summary = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "status": "SEALED_TEST_SCORED_ONCE_WITH_FROZEN_DEVELOPMENT_CHOICES",
        "study_status": config["study_status"],
        "primary_method": "classic_ncc",
        "rank_convention": "Exact score ties receive the worst rank within the tied block; tied rank-1 is therefore not counted as rank-1.",
        "selected_adaptive_candidate": selected_method,
        "selected_registration": {"crop80": selected_crop, "scale50": selected_scale},
        "n_devices": len(sensors),
        "n_queries": len(features["query_paths"]),
        "conditions": list(CONDITIONS),
        "methods": list(METHODS),
        "strict_top_ties": {
            "method_query_condition_groups": int(method_top_ties),
            "registration_query_factor_groups": int(registration_queries.top_tie.sum()),
        },
        "crop_gap_diagnostic": {
            "clean_same_support_rank1": clean_accuracy,
            "raw_crop_same_support_rank1": crop_raw_accuracy,
            "registered_crop_same_support_rank1": crop_registered_accuracy,
            "gap_closure_defined": bool(np.isfinite(fraction_gap_closed)),
            "fraction_clean_to_raw_crop_gap_closed": (
                float(fraction_gap_closed) if np.isfinite(fraction_gap_closed) else None
            ),
        },
        "decision_gates": gates,
        "claim_boundary": config["dataset"]["claim_boundary"],
        "interpretation_rule": (
            "Legacy-versus-refit spectral comparisons diagnose compatibility with the pipeline-mismatch "
            "hypothesis; they cannot isolate extractor, resolution, camera domain, and codec as separate causes."
        ),
        "hashes": {
            "locked_config_sha256": sha256_file(CONFIG_PATH),
            "protocol_sha256": sha256_file(ROOT / "protocol.md"),
            "pre_payload_amendment_sha256": sha256_file(AMENDMENT_PATH),
            "frozen_dev_choices_sha256": sha256_file(FROZEN_CHOICES_PATH),
            "sealed_test_open_receipt_sha256": sha256_file(SEALED_OPEN_RECEIPT_PATH),
            "sealed_test_manifest_sha256": sha256_file(test_manifest_path),
            "sealed_test_feature_cache_sha256": sha256_file(artifact_root / "feature_cache.npz"),
            "experiment_script_sha256": sha256_file(Path(__file__)),
            "legacy_weights_sha256": sha256_file(LEGACY_WEIGHTS_PATH),
            "vendor_prnu_sha256": sha256_file(VENDOR / "prnu" / "functions.py"),
            "ffmpeg_sha256": sha256_file(FFMPEG),
            "result_artifacts": result_hashes,
        },
        "runtime_seconds_scoring_only": time.time() - start,
    }
    atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def verify_test_results() -> dict[str, Any]:
    config = load_config()
    frozen = verify_frozen_choices(config)
    del frozen
    artifact_root = ROOT / "artifacts" / "sealed_test"
    summary_path = artifact_root / "test_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "SEALED_TEST_SCORED_ONCE_WITH_FROZEN_DEVELOPMENT_CHOICES":
        raise RuntimeError("Sealed-test summary status is invalid")
    expected = {
        "locked_config_sha256": CONFIG_PATH,
        "protocol_sha256": ROOT / "protocol.md",
        "pre_payload_amendment_sha256": AMENDMENT_PATH,
        "frozen_dev_choices_sha256": FROZEN_CHOICES_PATH,
        "sealed_test_open_receipt_sha256": SEALED_OPEN_RECEIPT_PATH,
        "sealed_test_manifest_sha256": ROOT / "data" / "sealed_test" / "manifest.json",
        "sealed_test_feature_cache_sha256": artifact_root / "feature_cache.npz",
        "experiment_script_sha256": Path(__file__),
        "legacy_weights_sha256": LEGACY_WEIGHTS_PATH,
        "vendor_prnu_sha256": VENDOR / "prnu" / "functions.py",
        "ffmpeg_sha256": FFMPEG,
    }
    for key, path in expected.items():
        if summary["hashes"].get(key) != sha256_file(path):
            raise RuntimeError(f"Sealed-test dependency changed: {key}")
    for name, expected_sha in summary["hashes"]["result_artifacts"].items():
        if sha256_file(artifact_root / name) != expected_sha:
            raise RuntimeError(f"Sealed-test result changed: {name}")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def self_test() -> None:
    rng = np.random.default_rng(1234)
    residual = rng.normal(size=(13, 17)).astype(np.float32)
    image = rng.integers(1, 255, size=(13, 17, 3), dtype=np.uint8)
    fingerprints = rng.normal(size=(4, 13, 17)).astype(np.float32)
    mask = support_mask((13, 17), 2)
    matrix, square = prepare_masked_fingerprints(fingerprints, mask)
    observed = masked_ncc_from_matrices(residual, image, mask, matrix, square)
    expected_values = np.asarray(
        [correlation(residual[mask], expected_pattern(image, item)[mask]) for item in fingerprints]
    )
    # The direct reference forms the intensity*fingerprint image in float32,
    # while the vectorized algebra accumulates in float64.
    if not np.allclose(observed, expected_values, atol=5e-9, rtol=0):
        raise AssertionError("Vectorized masked NCC disagrees with direct centered NCC")
    if strict_rank(np.asarray([0.5, 0.5, 0.1]), 0) != (2, 0.5, 1):
        raise AssertionError("Exact ties are not assigned failure-conservative worst rank")
    if not np.array_equal(fingerprint_operator(fingerprints[0], "crop80", 1.0), fingerprints[0]):
        raise AssertionError("Identity fingerprint operator changed the input")
    positive = rng.normal(0.1, 1.0, size=(20, 20))
    negative = rng.normal(0.0, 1.0, size=(100, 20))
    bundle = fit_weight_bundle(positive, negative, np.linspace(0.025, 0.975, 20))
    for method in ADAPTIVE_CANDIDATES:
        weight = np.asarray(bundle[method])
        if weight.shape != (20,) or not np.isfinite(weight).all():
            raise AssertionError(f"Invalid self-test weight: {method}")
    indices = np.random.default_rng(SEED).integers(0, 20, size=(BOOTSTRAPS, 20), dtype=np.int16)
    row, replicates = bootstrap_summary(
        "self_test", np.asarray([1.0] * 10 + [0.0] * 10), np.zeros(20), indices
    )
    if not np.isclose(row["estimate"], 0.5) or len(replicates) != BOOTSTRAPS:
        raise AssertionError("Device bootstrap self-test failed")
    codec_image = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for codec_name, codec_output in (
        ("jpeg", jpeg_file_roundtrip(codec_image, 70)[0]),
        ("h264", h264_file_roundtrip(codec_image, 23)[0]),
    ):
        if codec_output.shape != codec_image.shape or codec_output.dtype != np.uint8:
            raise AssertionError(f"{codec_name} round-trip changed shape/dtype")
    print("self-test: PASS", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract_parser = subparsers.add_parser("extract")
    extract_parser.add_argument("--split", required=True, choices=["development", "sealed_test"])
    extract_parser.add_argument("--force", action="store_true")
    subparsers.add_parser("fit-development")
    subparsers.add_parser("score-test")
    subparsers.add_parser("verify-test")
    subparsers.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "extract":
        extract_features(args.split, force=bool(args.force))
    elif args.command == "fit-development":
        fit_development()
    elif args.command == "score-test":
        score_test()
    elif args.command == "verify-test":
        verify_test_results()
    elif args.command == "self-test":
        self_test()
    else:  # pragma: no cover
        raise RuntimeError(args.command)


if __name__ == "__main__":
    main()
