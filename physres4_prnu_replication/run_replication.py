#!/usr/bin/env python3
"""Execute the locked 20-device PHYSRES4 PRNU-Bench replication.

Global method weights are read from ``frozen_weights.json`` and are never fit
or selected using PHYSRES4 query pixels.  The only per-device estimate is the
allowed five-image view-1 enrollment fingerprint.  Every view-2 query is
scored once against the complete 20-device gallery under all three methods.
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
from typing import Any

import numpy as np
import pandas as pd
import PIL
from PIL import Image, features as pil_features


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "prnu_bench_20"
INPUT_MANIFEST_PATH = DATA_ROOT / "manifest.json"
CONFIG_PATH = ROOT / "locked_replication_config.json"
WEIGHTS_PATH = ROOT / "frozen_weights.json"
AMENDMENT_PATH = ROOT / "outcome_blind_amendment.md"
ARTIFACT_ROOT = ROOT / "artifacts" / "prnu_bench_20"
CACHE_PATH = ARTIFACT_ROOT / "feature_cache.npz"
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


METHODS = ("classic_ncc", "empirical_cutoff", "gaussian_weighting")
CONDITIONS = ("clean", "jpeg70", "jpeg30", "h264_crf23", "h264_crf35", "crop80", "scale50")
STRESS_FAMILIES = {
    "jpeg": ("jpeg70", "jpeg30"),
    "h264": ("h264_crf23", "h264_crf35"),
    "crop": ("crop80",),
    "scale": ("scale50",),
}
SHIFT_NULLS = ((37, 53), (37, -53), (-37, 53), (-37, -53), (73, 29), (73, -29), (-73, 29), (-73, -29))
SEED = 20260814
BOOTSTRAPS = 20_000
EPS = 1e-20


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_rgb(path: Path, canvas: tuple[int, int]) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    height, width = canvas
    if image.shape[0] < height or image.shape[1] < width:
        raise ValueError(f"{path} has shape {image.shape}, smaller than locked canvas {canvas}")
    # All selected webcams are 1920x1080; this rule remains deterministic if
    # an input happens to contain a larger native canvas.
    return np.ascontiguousarray(image[:height, :width])


def sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def jpeg_file_roundtrip(image: np.ndarray, quality: int) -> tuple[np.ndarray, str]:
    with tempfile.TemporaryDirectory(prefix="physres4-jpeg-") as directory:
        path = Path(directory) / "query.jpg"
        Image.fromarray(image).save(
            path,
            format="JPEG",
            quality=int(quality),
            subsampling=2,
            optimize=False,
            progressive=False,
        )
        file_sha256 = sha256_file(path)
        decoded = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        return decoded, file_sha256


def h264_file_roundtrip(image: np.ndarray, crf: int) -> tuple[np.ndarray, str]:
    if not FFMPEG.is_file():
        raise FileNotFoundError(FFMPEG)
    height, width = image.shape[:2]
    with tempfile.TemporaryDirectory(prefix="physres4-h264-") as directory:
        video = Path(directory) / "query.mp4"
        output = Path(directory) / "decoded.png"
        encode = [
            str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", "1", "-i", "-", "-frames:v", "2", "-c:v", "libx264",
            "-preset", "medium", "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
            "-g", "1", "-bf", "0", str(video),
        ]
        subprocess.run(encode, input=image.tobytes() * 2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        decode = [
            str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video), "-frames:v", "1", str(output),
        ]
        subprocess.run(decode, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        file_sha256 = sha256_file(video)
        decoded = np.asarray(Image.open(output).convert("RGB"), dtype=np.uint8)
        return decoded, file_sha256


def png_file_roundtrip(image: np.ndarray) -> tuple[np.ndarray, str]:
    with tempfile.TemporaryDirectory(prefix="physres4-png-") as directory:
        path = Path(directory) / "query.png"
        Image.fromarray(image).save(path, format="PNG", optimize=False)
        file_sha256 = sha256_file(path)
        decoded = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        return decoded, file_sha256


def transform(image: np.ndarray, condition: str) -> tuple[np.ndarray, str]:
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
            pil.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize((width, height), Image.Resampling.LANCZOS),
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


def radial_index(shape: tuple[int, int], bands: int) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(0.5)
    return np.minimum((radius * bands).astype(np.int16), bands - 1)


def standard_fingerprint(images: list[np.ndarray]) -> np.ndarray:
    return prnu.extract_multiple_aligned(images, levels=4, sigma=5.0, processes=1, tqdm_str=None).astype(np.float32)


def expected_pattern(image: np.ndarray, fingerprint: np.ndarray) -> np.ndarray:
    # Match the frozen PHYSRES3/CHI band-feature semantics exactly: no
    # zero_mean_total is applied to intensity times the enrolled fingerprint.
    intensity = prnu.rgb2gray(image).astype(np.float32)
    return (intensity * fingerprint).astype(np.float32)


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Direct centered spatial NCC used by the frozen classic baseline."""
    av = np.asarray(a, dtype=np.float64).ravel().copy()
    bv = np.asarray(b, dtype=np.float64).ravel().copy()
    av -= av.mean()
    bv -= bv.mean()
    denominator = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / denominator) if denominator > 0 else 0.0


def common_support_shift_terms(
    image: np.ndarray,
    residual: np.ndarray,
    fingerprint: np.ndarray,
    shift: tuple[int, int],
    bands: int,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    float,
    float,
]:
    """Return aligned and displaced terms on identical non-wrapping support."""
    dy, dx = shift
    height, width = residual.shape
    output_y = slice(max(dy, 0), height + min(dy, 0))
    output_x = slice(max(dx, 0), width + min(dx, 0))
    input_y = slice(max(-dy, 0), height - max(dy, 0))
    input_x = slice(max(-dx, 0), width - max(dx, 0))

    residual_crop = np.ascontiguousarray(residual[output_y, output_x])
    aligned_fingerprint = np.ascontiguousarray(fingerprint[output_y, output_x])
    displaced_fingerprint = np.ascontiguousarray(fingerprint[input_y, input_x])
    if residual_crop.shape != aligned_fingerprint.shape or residual_crop.shape != displaced_fingerprint.shape:
        raise AssertionError("Common-support slices do not match")

    intensity = prnu.rgb2gray(image).astype(np.float32)
    intensity_crop = np.ascontiguousarray(intensity[output_y, output_x])
    aligned_expected = (intensity_crop * aligned_fingerprint).astype(np.float32)
    displaced_expected = (intensity_crop * displaced_fingerprint).astype(np.float32)
    residual_fft = np.fft.fft2(residual_crop)
    aligned_fft = np.fft.fft2(aligned_expected)
    displaced_fft = np.fft.fft2(displaced_expected)
    flat_band_index = radial_index(residual_crop.shape, bands).ravel()
    return (
        band_terms(residual_fft, aligned_fft, flat_band_index, bands),
        band_terms(residual_fft, displaced_fft, flat_band_index, bands),
        correlation(residual_crop, aligned_expected),
        correlation(residual_crop, displaced_expected),
    )


def band_terms(
    residual_fft: np.ndarray,
    expected_fft: np.ndarray,
    flat_band_index: np.ndarray,
    bands: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cross = residual_fft * np.conj(expected_fft)
    c = np.bincount(flat_band_index, weights=np.real(cross).ravel(), minlength=bands).astype(np.float64)
    o = np.bincount(flat_band_index, weights=np.abs(residual_fft).ravel() ** 2, minlength=bands).astype(np.float64)
    p = np.bincount(flat_band_index, weights=np.abs(expected_fft).ravel() ** 2, minlength=bands).astype(np.float64)
    return c, o, p


def adaptive_score(cross: np.ndarray, observed: np.ndarray, expected: np.ndarray, weight: np.ndarray) -> float:
    """Dot frozen weights with individually normalized radial-band NCCs."""
    features = cross / np.sqrt(observed * expected + EPS)
    return float(np.dot(features, weight))


def cache_signature(manifest: dict[str, Any], config: dict[str, Any], weights: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": 1,
        "input_manifest_sha256": sha256_file(INPUT_MANIFEST_PATH),
        "locked_config_sha256": sha256_file(CONFIG_PATH),
        "frozen_weights_sha256": sha256_file(WEIGHTS_PATH),
        "run_script_sha256": sha256_file(Path(__file__)),
        "payload_sha256": sorted(item["sha256"] for item in manifest["files"]),
        "conditions": list(CONDITIONS),
        "canvas": config["analysis_canvas"],
        "ffmpeg_sha256": sha256_file(FFMPEG),
        "prnu_vendor_sha256": sha256_file(VENDOR / "prnu" / "functions.py"),
    }


def extract_or_load(
    manifest: dict[str, Any], config: dict[str, Any], frozen: dict[str, Any], force: bool
) -> dict[str, np.ndarray]:
    signature = cache_signature(manifest, config, frozen)
    if CACHE_PATH.is_file() and not force:
        with np.load(CACHE_PATH, allow_pickle=False) as stored:
            if json.loads(str(stored["signature"].item())) == signature:
                print("feature cache: verified reuse", flush=True)
                return {key: stored[key].copy() for key in stored.files if key != "signature"}

    canvas = (int(config["analysis_canvas"]["height"]), int(config["analysis_canvas"]["width"]))
    sensors = list(config["dataset"]["confirmatory_sensors"])
    files = manifest["files"]
    references = {sensor: [item for item in files if item["sensor"] == sensor and item["role"] == "reference"] for sensor in sensors}
    queries = [item for item in files if item["role"] == "query"]
    fingerprints = np.empty((len(sensors), *canvas), dtype=np.float32)
    for sensor_index, sensor in enumerate(sensors):
        images = [read_rgb(DATA_ROOT / item["local_path"], canvas) for item in references[sensor]]
        fingerprints[sensor_index] = standard_fingerprint(images)
        print(f"fingerprint {sensor_index + 1:02d}/{len(sensors):02d} {sensor}", flush=True)

    bands = int(config["prnu_extraction"]["radial_bands"])
    band_index = radial_index(canvas, bands)
    flat_band_index = band_index.ravel()
    shape = (len(queries), len(CONDITIONS), len(sensors), bands)
    cross = np.zeros(shape, dtype=np.float64)
    observed = np.zeros(shape, dtype=np.float64)
    expected = np.zeros(shape, dtype=np.float64)
    classic_scores = np.full(shape[:-1], np.nan, dtype=np.float64)
    aligned_shift_scores = np.full((len(queries), len(METHODS), len(SHIFT_NULLS)), np.nan, dtype=np.float64)
    shift_scores = np.full((len(queries), len(METHODS), len(SHIFT_NULLS)), np.nan, dtype=np.float64)
    transformed_pixel_sha256 = np.empty((len(queries), len(CONDITIONS)), dtype="<U64")
    derivative_file_sha256 = np.empty((len(queries), len(CONDITIONS)), dtype="<U64")

    for query_index, item in enumerate(queries):
        source = read_rgb(DATA_ROOT / item["local_path"], canvas)
        for condition_index, condition in enumerate(CONDITIONS):
            image, derivative_sha256 = transform(source, condition)
            transformed_pixel_sha256[query_index, condition_index] = sha256_array(image)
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
                classic_scores[query_index, condition_index, target_index] = correlation(residual, target_expected)
            if condition == "clean":
                true_index = sensors.index(item["sensor"])
                for shift_index, shift in enumerate(SHIFT_NULLS):
                    aligned_terms, displaced_terms, aligned_ncc, displaced_ncc = common_support_shift_terms(
                        image, residual, fingerprints[true_index], shift, bands
                    )
                    for method_index, method in enumerate(METHODS):
                        if method == "classic_ncc":
                            aligned_score, displaced_score = aligned_ncc, displaced_ncc
                        else:
                            weight = np.asarray(frozen["weights"][condition][method], dtype=np.float64)
                            aligned_score = adaptive_score(*aligned_terms, weight)
                            displaced_score = adaptive_score(*displaced_terms, weight)
                        aligned_shift_scores[query_index, method_index, shift_index] = aligned_score
                        shift_scores[query_index, method_index, shift_index] = displaced_score
        print(f"query {query_index + 1:03d}/{len(queries):03d} {item['repo_path']}", flush=True)

    payload = {
        "fingerprints": fingerprints,
        "cross": cross,
        "observed": observed,
        "expected": expected,
        "classic_scores": classic_scores,
        "aligned_shift_scores": aligned_shift_scores,
        "shift_scores": shift_scores,
        "transformed_pixel_sha256": transformed_pixel_sha256,
        "derivative_file_sha256": derivative_file_sha256,
        "query_paths": np.asarray([item["repo_path"] for item in queries]),
        "query_sensors": np.asarray([item["sensor"] for item in queries]),
        "sensors": np.asarray(sensors),
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = CACHE_PATH.with_suffix(".tmp.npz")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, signature=np.asarray(json.dumps(signature, sort_keys=True)), **payload)
    os.replace(temporary, CACHE_PATH)
    return payload


def ranks_from_group(group: pd.DataFrame) -> tuple[int, float]:
    true_scores = group.loc[group.is_true == 1, "score"].to_numpy(dtype=float)
    if len(true_scores) != 1:
        raise ValueError("query group must contain one true target")
    scores = group.score.to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("query group contains a nonfinite score")
    true_score = float(true_scores[0])
    # Conservative worst rank within an exact tie. A top tie is therefore a
    # rank-1 failure, independent of target identifier order.
    rank = int(np.sum(scores > true_score) + np.sum(scores == true_score))
    return rank, 1.0 / rank


def score_table(features: dict[str, np.ndarray], frozen: dict[str, Any]) -> pd.DataFrame:
    sensors = [str(item) for item in features["sensors"]]
    query_sensors = [str(item) for item in features["query_sensors"]]
    query_paths = [str(item) for item in features["query_paths"]]
    rows: list[dict[str, Any]] = []
    for q, (query_path, query_sensor) in enumerate(zip(query_paths, query_sensors, strict=True)):
        query_index = int(Path(query_path).stem.rsplit("_", 1)[-1]) if Path(query_path).stem.rsplit("_", 1)[-1].isdigit() else q % 4
        for c, condition in enumerate(CONDITIONS):
            for method in METHODS:
                weight = (
                    None
                    if method == "classic_ncc"
                    else np.asarray(frozen["weights"][condition][method], dtype=np.float64)
                )
                for t, target in enumerate(sensors):
                    score = (
                        float(features["classic_scores"][q, c, t])
                        if method == "classic_ncc"
                        else adaptive_score(
                            features["cross"][q, c, t],
                            features["observed"][q, c, t],
                            features["expected"][q, c, t],
                            weight,
                        )
                    )
                    rows.append(
                        {
                            "query": query_path,
                            "query_index": query_index,
                            "query_sensor": query_sensor,
                            "condition": condition,
                            "method": method,
                            "target_sensor": target,
                            "is_true": int(target == query_sensor),
                            "same_model": int((target in sensors[:7]) == (query_sensor in sensors[:7])),
                            "score": score,
                        }
                    )
    return pd.DataFrame(rows)


def validate_scored_design(scores: pd.DataFrame, config: dict[str, Any]) -> dict[str, int]:
    expected_sensors = int(len(config["dataset"]["confirmatory_sensors"]))
    expected_queries = expected_sensors * int(config["dataset"]["query_files_per_sensor"])
    expected_rows = expected_queries * len(CONDITIONS) * len(METHODS) * expected_sensors
    if len(scores) != expected_rows:
        raise RuntimeError(f"Score tensor has {len(scores)} rows; expected {expected_rows}")
    if not np.isfinite(scores.score.to_numpy(dtype=float)).all():
        raise RuntimeError("Nonfinite pair score; confirmatory decision is fail-closed")
    grouped = scores.groupby(["query", "condition", "method"], sort=False)
    if not (grouped.size() == expected_sensors).all():
        raise RuntimeError("A query-condition-method group does not contain the full gallery")
    if not (grouped.is_true.sum() == 1).all():
        raise RuntimeError("A query-condition-method group does not contain exactly one true target")
    if scores["query"].nunique() != expected_queries:
        raise RuntimeError("Unexpected number of unique query files")
    if scores["query_sensor"].nunique() != expected_sensors:
        raise RuntimeError("Unexpected number of query sensors")
    top_ties = int(grouped.score.apply(lambda values: int(np.sum(values == values.max()) > 1)).sum())
    return {
        "score_rows": int(len(scores)),
        "query_condition_method_groups": int(grouped.ngroups),
        "nonfinite_scores": 0,
        "incomplete_gallery_groups": 0,
        "strict_top_ties": top_ties,
    }


def summarize_scores(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    query_rows: list[dict[str, Any]] = []
    for keys, group in scores.groupby(["query", "query_sensor", "query_index", "condition", "method"], sort=False):
        rank, rr = ranks_from_group(group)
        query_rows.append(
            {
                "query": keys[0], "query_sensor": keys[1], "query_index": keys[2],
                "condition": keys[3], "method": keys[4], "rank": rank,
                "rank1": int(rank == 1), "reciprocal_rank": rr,
            }
        )
    query_metrics = pd.DataFrame(query_rows)
    rows: list[dict[str, Any]] = []
    for (condition, method), group in query_metrics.groupby(["condition", "method"], sort=False):
        sensor_metrics = group.groupby("query_sensor").agg(rank1=("rank1", "mean"), mrr=("reciprocal_rank", "mean"))
        pair = scores[(scores.condition == condition) & (scores.method == method) & (scores.same_model == 1)]
        same_model_query_rows = []
        for (query, query_sensor), candidates in pair.groupby(["query", "query_sensor"], sort=False):
            rank, reciprocal_rank = ranks_from_group(candidates)
            same_model_query_rows.append(
                {"query": query, "query_sensor": query_sensor, "rank1": int(rank == 1), "mrr": reciprocal_rank}
            )
        same_model_queries = pd.DataFrame(same_model_query_rows)
        same_model_sensor = same_model_queries.groupby("query_sensor").agg(rank1=("rank1", "mean"), mrr=("mrr", "mean"))
        rows.append(
            {
                "condition": condition,
                "method": method,
                "device_macro_rank1": float(sensor_metrics.rank1.mean()),
                "device_macro_mrr": float(sensor_metrics.mrr.mean()),
                "same_model_device_macro_rank1": float(same_model_sensor.rank1.mean()),
                "same_model_device_macro_mrr": float(same_model_sensor.mrr.mean()),
                "same_model_pair_auc": float(roc_auc_score(pair.is_true, pair.score)),
                "n_sensors": int(sensor_metrics.shape[0]),
                "n_queries": int(len(group)),
            }
        )
    return query_metrics, pd.DataFrame(rows)


def stress_by_sensor(query_metrics: pd.DataFrame) -> pd.DataFrame:
    stress_conditions = [condition for levels in STRESS_FAMILIES.values() for condition in levels]
    stress = query_metrics[query_metrics.condition.isin(stress_conditions)].copy()
    by_condition = stress.groupby(["query_sensor", "method", "condition"], as_index=False).rank1.mean()
    return (
        by_condition.groupby(["query_sensor", "method"], as_index=False)
        .rank1.mean()
        .rename(columns={"rank1": "stress_macro_rank1"})
    )


def bootstrap_deltas(query_metrics: pd.DataFrame, shift: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sensor_stress = stress_by_sensor(query_metrics).pivot(index="query_sensor", columns="method", values="stress_macro_rank1")
    clean = query_metrics[query_metrics.condition == "clean"].groupby(["query_sensor", "method"]).rank1.mean().unstack()
    shift_pivot = shift.groupby(["query_sensor", "method"]).aligned_minus_shifted.mean().unstack()
    clean = clean.reindex(sensor_stress.index)
    shift_pivot = shift_pivot.reindex(sensor_stress.index)
    sensors = list(sensor_stress.index)
    rng = np.random.default_rng(SEED)
    replicate_rows: list[dict[str, Any]] = []
    for replicate in range(BOOTSTRAPS):
        selected = rng.integers(0, len(sensors), len(sensors))
        for method in ("gaussian_weighting", "empirical_cutoff"):
            replicate_rows.append(
                {
                    "replicate": replicate,
                    "method": method,
                    "stress_delta": float(np.mean(sensor_stress[method].to_numpy()[selected] - sensor_stress["classic_ncc"].to_numpy()[selected])),
                    "clean_delta": float(np.mean(clean[method].to_numpy()[selected] - clean["classic_ncc"].to_numpy()[selected])),
                    "aligned_minus_shifted": float(np.mean(shift_pivot[method].to_numpy()[selected])),
                }
            )
    replicates = pd.DataFrame(replicate_rows)
    point_rows = []
    for method in ("gaussian_weighting", "empirical_cutoff"):
        group = replicates[replicates.method == method]
        point_rows.append(
            {
                "method": method,
                "stress_delta": float((sensor_stress[method] - sensor_stress.classic_ncc).mean()),
                "stress_delta_lo95": float(group.stress_delta.quantile(0.025)),
                "stress_delta_hi95": float(group.stress_delta.quantile(0.975)),
                "stress_delta_one_sided_lo97p5": float(group.stress_delta.quantile(0.025)),
                "clean_delta": float((clean[method] - clean.classic_ncc).mean()),
                "clean_delta_lo95": float(group.clean_delta.quantile(0.025)),
                "clean_delta_hi95": float(group.clean_delta.quantile(0.975)),
                "aligned_minus_shifted": float(shift_pivot[method].mean()),
                "aligned_minus_shifted_lo95": float(group.aligned_minus_shifted.quantile(0.025)),
                "aligned_minus_shifted_hi95": float(group.aligned_minus_shifted.quantile(0.975)),
            }
        )
    return pd.DataFrame(point_rows), replicates


def main(force: bool = False, bootstrap: int = BOOTSTRAPS) -> dict[str, Any]:
    global BOOTSTRAPS
    start = time.time()
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    locked_bootstraps = int(config["bootstrap"]["replicates"])
    if int(bootstrap) != locked_bootstraps:
        raise ValueError(f"Confirmatory run requires exactly {locked_bootstraps} bootstrap replicates")
    if int(config["bootstrap"]["seed"]) != SEED or int(config["seed"]) != SEED:
        raise ValueError("Locked seed does not match the analysis implementation")
    BOOTSTRAPS = locked_bootstraps
    manifest = json.loads(INPUT_MANIFEST_PATH.read_text(encoding="utf-8"))
    frozen = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    if frozen["status"] != "FROZEN_BEFORE_PHYSRES4_QUERY_SCORING":
        raise RuntimeError("Weights are not frozen")
    if frozen["hashes"]["locked_config_sha256"] != sha256_file(CONFIG_PATH):
        raise RuntimeError("Locked config changed after weight freeze")
    if frozen["hashes"]["input_manifest_sha256"] != sha256_file(INPUT_MANIFEST_PATH):
        raise RuntimeError("Input manifest changed after weight freeze")
    for item in manifest["files"]:
        path = DATA_ROOT / item["local_path"]
        if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"Payload verification failed: {path}")

    features = extract_or_load(manifest, config, frozen, force)
    scores = score_table(features, frozen)
    completeness = validate_scored_design(scores, config)
    query_metrics, method_metrics = summarize_scores(scores)

    shift_rows: list[dict[str, Any]] = []
    query_order = [str(item) for item in features["query_paths"]]
    for q, query in enumerate(query_order):
        sensor = str(features["query_sensors"][q])
        for m, method in enumerate(METHODS):
            for s, (dy, dx) in enumerate(SHIFT_NULLS):
                aligned = float(features["aligned_shift_scores"][q, m, s])
                shifted = float(features["shift_scores"][q, m, s])
                shift_rows.append(
                    {
                        "query": query,
                        "query_sensor": sensor,
                        "method": method,
                        "dy": dy,
                        "dx": dx,
                        "support_fraction": ((1080 - abs(dy)) * (1920 - abs(dx))) / (1080 * 1920),
                        "aligned": aligned,
                        "shifted": shifted,
                        "aligned_minus_shifted": aligned - shifted,
                    }
                )
    shift = pd.DataFrame(shift_rows)
    deltas, replicates = bootstrap_deltas(query_metrics, shift)
    stress = stress_by_sensor(query_metrics)

    family_map = {condition: family for family, conditions in STRESS_FAMILIES.items() for condition in conditions}
    per_family = query_metrics[query_metrics.condition.isin(family_map)].copy()
    per_family["family"] = per_family.condition.map(family_map)
    per_family = per_family.groupby(["family", "method", "query_sensor"]).rank1.mean().groupby(["family", "method"]).mean().reset_index()
    condition_pivot = method_metrics[
        method_metrics.condition.isin(config["endpoint"]["stress_conditions"])
    ].pivot(index="condition", columns="method", values="device_macro_rank1")

    provenance_rows: list[dict[str, Any]] = []
    for q, query in enumerate(query_order):
        for c, condition in enumerate(CONDITIONS):
            provenance_rows.append(
                {
                    "query": query,
                    "query_sensor": str(features["query_sensors"][q]),
                    "condition": condition,
                    "decoded_pixel_sha256": str(features["transformed_pixel_sha256"][q, c]),
                    "derivative_file_sha256": str(features["derivative_file_sha256"][q, c]),
                }
            )
    transform_provenance = pd.DataFrame(provenance_rows)

    gates: dict[str, dict[str, bool]] = {}
    for method in ("gaussian_weighting", "empirical_cutoff"):
        row = deltas[deltas.method == method].iloc[0]
        condition_deltas = condition_pivot[method] - condition_pivot.classic_ncc
        gates[method] = {
            "stress_delta_ge_0p05": bool(row.stress_delta >= 0.05),
            "stress_delta_ci_low_gt_zero": bool(row.stress_delta_one_sided_lo97p5 > 0.0),
            "clean_delta_ge_minus_0p01": bool(row.clean_delta >= -0.01),
            "no_stress_condition_delta_below_minus_0p05": bool(condition_deltas.min() >= -0.05),
            "aligned_shift_ci_low_gt_zero": bool(row.aligned_minus_shifted_lo95 > 0.0),
            "minimum_20_sensors": bool(query_metrics.query_sensor.nunique() >= 20),
        }

    scores.to_csv(ARTIFACT_ROOT / "pair_scores.csv", index=False)
    query_metrics.to_csv(ARTIFACT_ROOT / "query_metrics.csv", index=False)
    method_metrics.to_csv(ARTIFACT_ROOT / "method_metrics.csv", index=False)
    stress.to_csv(ARTIFACT_ROOT / "sensor_stress_metrics.csv", index=False)
    per_family.to_csv(ARTIFACT_ROOT / "family_metrics.csv", index=False)
    shift.to_csv(ARTIFACT_ROOT / "spatial_falsification.csv", index=False)
    transform_provenance.to_csv(ARTIFACT_ROOT / "transform_provenance.csv", index=False)
    deltas.to_csv(ARTIFACT_ROOT / "paired_device_bootstrap_summary.csv", index=False)
    replicates.to_csv(ARTIFACT_ROOT / "paired_device_bootstrap_replicates.csv", index=False)

    result_artifact_paths = [
        "pair_scores.csv",
        "query_metrics.csv",
        "method_metrics.csv",
        "sensor_stress_metrics.csv",
        "family_metrics.csv",
        "spatial_falsification.csv",
        "transform_provenance.csv",
        "paired_device_bootstrap_summary.csv",
        "paired_device_bootstrap_replicates.csv",
    ]
    result_artifact_hashes = {
        name: sha256_file(ARTIFACT_ROOT / name) for name in result_artifact_paths
    }

    ffmpeg_version = subprocess.run([str(FFMPEG), "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[:3]
    result = {
        "protocol_id": config["protocol_id"],
        "status": "COMPLETE_DISTINCT_VIEW_UNSEEN_DEVICE_REPLICATION",
        "primary_method": config["methods"]["primary"],
        "secondary_confirmatory_method": config["methods"]["secondary_confirmatory"],
        "baseline_method": config["methods"]["baseline"],
        "decision": {
            method: ("GO-ARM-A" if all(values.values()) else "NO-GO-ARM-A")
            for method, values in gates.items()
        },
        "gates": gates,
        "n_sensors": int(query_metrics.query_sensor.nunique()),
        "n_queries": int(query_metrics["query"].nunique()),
        "n_gallery_targets": 20,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": SEED,
        "completeness": completeness,
        "conditions": list(CONDITIONS),
        "stress_families": STRESS_FAMILIES,
        "stress_aggregation": "Equal weight to each sensor and each of six stress conditions.",
        "method_semantics": {
            "classic_ncc": "Direct globally centered spatial NCC.",
            "empirical_cutoff": "Frozen dot product over individually normalized radial-band NCC features.",
            "gaussian_weighting": "Frozen dot product over individually normalized radial-band NCC features.",
        },
        "method_metrics": method_metrics.to_dict(orient="records"),
        "paired_device_deltas": deltas.to_dict(orient="records"),
        "claim_boundary": config["dataset"]["claim_boundary"],
        "unavailable_conditions": config["unavailable_confirmatory_conditions"],
        "h264_boundary": "Real FFmpeg/libx264 encode/decode of still frames; not native moving-video capture.",
        "spatial_control": "Eight fixed displacements, each compared with its aligned control on identical non-wrapping common support.",
        "fusion_boundary": "No strict PAD+PRNU fusion number is computed because the current PAD corpus lacks physical unit IDs and independent enrollment sessions; see fusion_feasibility.md.",
        "runtime_seconds": time.time() - start,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "pywavelets": pywt.__version__,
            "pillow": PIL.__version__,
            "libjpeg": pil_features.version_codec("jpg"),
            "ffmpeg": ffmpeg_version,
        },
        "hashes": {
            "locked_config_sha256": sha256_file(CONFIG_PATH),
            "input_manifest_sha256": sha256_file(INPUT_MANIFEST_PATH),
            "frozen_weights_sha256": sha256_file(WEIGHTS_PATH),
            "analysis_script_sha256": sha256_file(Path(__file__)),
            "feature_cache_sha256": sha256_file(CACHE_PATH),
            "ffmpeg_binary_sha256": sha256_file(FFMPEG),
            "prnu_vendor_functions_sha256": sha256_file(VENDOR / "prnu" / "functions.py"),
            "preregistration_current_sha256": sha256_file(ROOT / "preregistration_draft.md"),
            "outcome_blind_amendment_sha256": sha256_file(AMENDMENT_PATH),
            "result_artifacts": result_artifact_hashes,
        },
    }
    atomic_json(ARTIFACT_ROOT / "summary.json", result)
    print(json.dumps(result, indent=2))
    return result


def self_test() -> None:
    rng = np.random.default_rng(7)
    cross = rng.normal(size=20)
    observed = rng.uniform(1, 4, size=20)
    expected = rng.uniform(1, 4, size=20)
    weight = np.ones(20)
    expected_adaptive = float(np.dot(cross / np.sqrt(observed * expected + EPS), weight))
    assert adaptive_score(cross, observed, expected, weight) == expected_adaptive
    fake = pd.DataFrame({
        "score": [0.8, 0.2, 0.1], "target_sensor": ["a", "b", "c"], "is_true": [1, 0, 0]
    })
    assert ranks_from_group(fake) == (1, 1.0)
    fake.score = [0.2, 0.8, 0.1]
    assert ranks_from_group(fake)[0] == 2
    image = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    residual = rng.normal(size=(96, 128)).astype(np.float32)
    fingerprint = rng.normal(size=(96, 128)).astype(np.float32)
    aligned, displaced, aligned_ncc, displaced_ncc = common_support_shift_terms(
        image, residual, fingerprint, (7, -11), 20
    )
    assert all(part.shape == (20,) for part in (*aligned, *displaced))
    assert all(np.isfinite(part).all() for part in (*aligned, *displaced))
    assert math.isfinite(aligned_ncc) and math.isfinite(displaced_ncc)
    assert correlation(residual, residual) > 1.0 - 1e-12
    print("run_replication self-test: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAPS)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        main(force=args.force, bootstrap=args.bootstrap)
