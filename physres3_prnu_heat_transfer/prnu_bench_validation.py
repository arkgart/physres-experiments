#!/usr/bin/env python3
"""Leakage-controlled PRNU-Bench validation with spectral inverse candidates.

The experiment uses a fixed, checksum-pinned PRNU-Bench pilot:

* five ``camera_19/view_1`` images estimate one standard db4-wavelet PRNU;
* the first five ``camera_19/view_2`` and ``camera_21/view_2`` images are the
  calibration pairs;
* the last five images from each sensor are a sealed evaluation set;
* camera_19 and camera_21 are distinct held-out Hama C-400 sensors.

All cutoffs, regularization values, symbol parameters, score directions, and
decision thresholds are fixed using calibration data only.  The sealed queries
are used once for final metrics and paired-query bootstrap uncertainty.

The Gaussian, G, Bernoulli-correction, and exact-Pochhammer curves are
*phenomenological spectral priors*.  JPEG, resizing, blur, camera processing,
and the PRNU extractor are not the Bernstein operator in the supplied paper;
this script does not claim that the paper symbols are physical codec models or
exact backward inverses for these images.

Examples
--------
    python3 prnu_bench_validation.py --self-test
    python3 prnu_bench_validation.py --bootstrap 5000
    python3 prnu_bench_validation.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "prnu_bench"
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "prnu_bench_validation"
DEFAULT_PRNU_VENDOR = Path("/Users/rick/Downloads/physres1_pilot/vendor/prnu-python")
DEFAULT_PYTHON_VENDOR = Path("/Users/rick/Downloads/physres1_pilot/vendor/python")


def _prepend_import_path(path: Path) -> None:
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)


_prepend_import_path(DEFAULT_PYTHON_VENDOR)
_prepend_import_path(DEFAULT_PRNU_VENDOR)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import PIL  # noqa: E402
import prnu  # noqa: E402
import pywt  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.special import gammaln  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402


SEED = 20260813
CONDITIONS = ("clean", "jpeg70", "jpeg30", "severe")
SHIFT_NULL = (37, 53)
WAVELET_LEVELS = 4
WAVELET_SIGMA = 5.0
DEFAULT_BANDS = 24
DEFAULT_BOOTSTRAP = 5000
CACHE_SCHEMA = 2
EPS = 1e-20

METHOD_ORDER = (
    "classic_ncc",
    "classic_pce",
    "empirical_regularized_cutoff",
    "gaussian_heat",
    "g_core",
    "g_plus_b2",
    "g_plus_b2_plus_b4",
    "exact_pochhammer_candidate",
    "unregularized_inverse",
)
PAPER_SYMBOL_METHODS = {
    "gaussian_heat",
    "g_core",
    "g_plus_b2",
    "g_plus_b2_plus_b4",
    "exact_pochhammer_candidate",
}


@dataclass(frozen=True)
class QueryRecord:
    relative_path: str
    path: str
    sensor: str
    view: str
    role: str
    label: int
    pair_index: int
    split: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class RunConfig:
    data_root: str
    artifact_root: str
    bands: int = DEFAULT_BANDS
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP
    seed: int = SEED
    wavelet_levels: int = WAVELET_LEVELS
    wavelet_sigma: float = WAVELET_SIGMA
    shift_y: int = SHIFT_NULL[0]
    shift_x: int = SHIFT_NULL[1]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_ready(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _capture_index(relative_path: str) -> int:
    stem = Path(relative_path).stem
    try:
        return int(stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Cannot parse capture index from {relative_path}") from exc


def load_protocol(data_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[QueryRecord]]:
    manifest_path = data_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = list(manifest["files"])
    references = sorted(
        (entry for entry in files if entry["role"] == "reference"),
        key=lambda entry: entry["local_path"],
    )
    positives = sorted(
        (entry for entry in files if entry["role"] == "positive"),
        key=lambda entry: entry["local_path"],
    )
    negatives = sorted(
        (entry for entry in files if entry["role"] == "hard_negative"),
        key=lambda entry: entry["local_path"],
    )
    if (len(references), len(positives), len(negatives)) != (5, 10, 10):
        raise ValueError("Expected exactly 5 reference, 10 positive, and 10 hard-negative images")
    if {entry["sensor"] for entry in references + positives} != {"camera_19"}:
        raise ValueError("Reference and positive images must be camera_19")
    if {entry["sensor"] for entry in negatives} != {"camera_21"}:
        raise ValueError("Hard negatives must be camera_21")
    if {entry["view"] for entry in references} != {"view_1"}:
        raise ValueError("Reference images must be view_1")
    if {entry["view"] for entry in positives + negatives} != {"view_2"}:
        raise ValueError("Queries must be view_2")

    queries: list[QueryRecord] = []
    for role, label, entries in [("positive", 1, positives), ("hard_negative", 0, negatives)]:
        for position, entry in enumerate(entries):
            queries.append(
                QueryRecord(
                    relative_path=str(entry["local_path"]),
                    path=str((data_root / entry["local_path"]).resolve()),
                    sensor=str(entry["sensor"]),
                    view=str(entry["view"]),
                    role=role,
                    label=label,
                    pair_index=position,
                    split="calibration" if position < 5 else "sealed_test",
                    bytes=int(entry["bytes"]),
                    sha256=str(entry["sha256"]),
                )
            )
    return manifest, references, queries


def verify_protocol_inputs(
    data_root: Path,
    manifest: dict[str, Any],
    references: list[dict[str, Any]],
    queries: list[QueryRecord],
) -> dict[str, Any]:
    selected = references + [
        {
            "local_path": query.relative_path,
            "bytes": query.bytes,
            "sha256": query.sha256,
        }
        for query in queries
    ]
    failures: list[str] = []
    for entry in selected:
        path = data_root / str(entry["local_path"])
        if not path.is_file():
            failures.append(f"missing:{entry['local_path']}")
            continue
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != int(entry["bytes"]):
            failures.append(f"bytes:{entry['local_path']}:{size}!={entry['bytes']}")
        if digest != str(entry["sha256"]):
            failures.append(f"sha256:{entry['local_path']}:{digest}!={entry['sha256']}")

    metadata_path = data_root / "support" / "metadata.csv"
    test_devices_path = data_root / "support" / "test_devices.npy"
    metadata = pd.read_csv(metadata_path)
    selected_metadata = metadata[
        metadata["Image Path"].str.startswith(("camera_19/", "camera_21/"))
    ][["Image Path", "Device Type", "Device Model"]].copy()
    models = {
        path.split("/", 1)[0]: (device_type, device_model)
        for path, device_type, device_model in selected_metadata.itertuples(index=False, name=None)
    }
    held_out = set(np.load(test_devices_path, allow_pickle=False).tolist())
    if models.get("camera_19") != ("web camera", "Hama C-400"):
        failures.append(f"metadata:camera_19:{models.get('camera_19')}")
    if models.get("camera_21") != ("web camera", "Hama C-400"):
        failures.append(f"metadata:camera_21:{models.get('camera_21')}")
    if not {"camera_19", "camera_21"}.issubset(held_out):
        failures.append("held_out_split:camera_19_or_camera_21_absent")
    if failures:
        raise RuntimeError("Input verification failed: " + "; ".join(failures))
    return {
        "selected_payloads_verified": len(selected),
        "selected_payload_bytes": int(sum(int(entry["bytes"]) for entry in selected)),
        "camera_19_model": models["camera_19"],
        "camera_21_model": models["camera_21"],
        "both_sensors_in_official_test_devices": True,
        "manifest_revision": manifest["dataset_revision"],
        "manifest_license": manifest["license"],
        "metadata_sha256": sha256_file(metadata_path),
        "test_devices_sha256": sha256_file(test_devices_path),
    }


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(image, mode="RGB").save(
        buffer,
        format="JPEG",
        quality=int(quality),
        subsampling=2,
        optimize=False,
        progressive=False,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8)


def degrade(image: np.ndarray, condition: str) -> np.ndarray:
    """Apply a deterministic in-memory query-only degradation."""

    if condition == "clean":
        return image.copy()
    if condition == "jpeg70":
        return jpeg_roundtrip(image, 70)
    if condition == "jpeg30":
        return jpeg_roundtrip(image, 30)
    if condition == "severe":
        blurred = gaussian_filter(image.astype(np.float32), sigma=(1.2, 1.2, 0.0))
        blurred_u8 = np.uint8(np.clip(np.rint(blurred), 0, 255))
        height, width = image.shape[:2]
        reduced = Image.fromarray(blurred_u8, mode="RGB").resize(
            (max(64, round(width * 0.35)), max(64, round(height * 0.35))),
            Image.Resampling.LANCZOS,
        )
        restored = reduced.resize((width, height), Image.Resampling.LANCZOS)
        return jpeg_roundtrip(np.asarray(restored, dtype=np.uint8), 10)
    raise ValueError(f"Unknown condition: {condition}")


def radial_index(shape: tuple[int, int], bands: int) -> tuple[np.ndarray, np.ndarray]:
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(0.5)
    index = np.minimum((radius * bands).astype(np.int16), bands - 1)
    centers = (np.arange(bands, dtype=np.float64) + 0.5) / bands
    return index, centers


def _band_sum(values: np.ndarray, flat_index: np.ndarray, bands: int) -> np.ndarray:
    return np.bincount(flat_index, weights=np.asarray(values).ravel(), minlength=bands).astype(np.float64)


def _expected_pattern(image: np.ndarray, fingerprint: np.ndarray) -> np.ndarray:
    intensity = prnu.rgb2gray(image).astype(np.float32) / 255.0
    expected = intensity * fingerprint
    return prnu.zero_mean_total(expected.copy()).astype(np.float32)


def _pce_from_correlation(
    correlation: np.ndarray,
    *,
    local_radius: int | None = None,
    exclusion_radius: int = 2,
) -> tuple[float, int, int]:
    height, width = correlation.shape
    center_y, center_x = height // 2, width // 2
    if local_radius is None:
        search = correlation
        offset_y = offset_x = 0
    else:
        y0 = max(0, center_y - local_radius)
        y1 = min(height, center_y + local_radius + 1)
        x0 = max(0, center_x - local_radius)
        x1 = min(width, center_x + local_radius + 1)
        search = correlation[y0:y1, x0:x1]
        offset_y, offset_x = y0, x0
    local_index = int(np.argmax(search))
    local_y, local_x = np.unravel_index(local_index, search.shape)
    peak_y, peak_x = local_y + offset_y, local_x + offset_x
    peak = float(correlation[peak_y, peak_x])
    floor = correlation.copy()
    floor[
        max(0, peak_y - exclusion_radius) : min(height, peak_y + exclusion_radius + 1),
        max(0, peak_x - exclusion_radius) : min(width, peak_x + exclusion_radius + 1),
    ] = 0.0
    energy = float(np.mean(np.square(floor, dtype=np.float64)))
    pce = math.copysign(peak * peak / max(energy, EPS), peak)
    return float(pce), int(peak_y - center_y), int(peak_x - center_x)


def pce_from_spectrum(cross_spectrum: np.ndarray, local_radius: int | None = None) -> tuple[float, int, int]:
    correlation = np.fft.fftshift(np.fft.ifft2(cross_spectrum).real)
    return _pce_from_correlation(correlation, local_radius=local_radius)


def feature_cache_signature(
    manifest_path: Path,
    references: list[dict[str, Any]],
    queries: list[QueryRecord],
    config: RunConfig,
) -> dict[str, Any]:
    return {
        "schema": CACHE_SCHEMA,
        "manifest_sha256": sha256_file(manifest_path),
        "selected_sha256": sorted(
            [str(entry["sha256"]) for entry in references] + [query.sha256 for query in queries]
        ),
        "prnu_vendor_sha256": sha256_file(DEFAULT_PRNU_VENDOR / "prnu" / "functions.py"),
        "bands": config.bands,
        "wavelet_levels": config.wavelet_levels,
        "wavelet_sigma": config.wavelet_sigma,
        "conditions": list(CONDITIONS),
        "shift_null": [config.shift_y, config.shift_x],
        "degradation": {
            "jpeg70": {"quality": 70, "subsampling": 2},
            "jpeg30": {"quality": 30, "subsampling": 2},
            "severe": {
                "gaussian_sigma": 1.2,
                "downsample_scale": 0.35,
                "resampling": "Pillow LANCZOS",
                "jpeg_quality": 10,
                "jpeg_subsampling": 2,
            },
        },
    }


def _load_feature_cache(path: Path, signature: dict[str, Any]) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as stored:
        stored_signature = json.loads(str(stored["signature"].item()))
        if stored_signature != signature:
            return None
        return {key: stored[key].copy() for key in stored.files if key != "signature"}


def _save_feature_cache(path: Path, signature: dict[str, Any], payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, signature=np.asarray(json.dumps(signature, sort_keys=True)), **payload)
    os.replace(temporary, path)


def extract_features(
    data_root: Path,
    references: list[dict[str, Any]],
    queries: list[QueryRecord],
    config: RunConfig,
    *,
    cache_path: Path,
    force: bool,
) -> dict[str, np.ndarray]:
    signature = feature_cache_signature(data_root / "manifest.json", references, queries, config)
    if not force:
        cached = _load_feature_cache(cache_path, signature)
        if cached is not None:
            print(f"feature cache: verified reuse {cache_path}", flush=True)
            return cached

    reference_images = [read_rgb(data_root / str(entry["local_path"])) for entry in references]
    shapes = {image.shape for image in reference_images}
    if len(shapes) != 1:
        raise ValueError(f"Reference images are not aligned equal-size images: {shapes}")
    print("extracting standard five-image db4 PRNU fingerprint", flush=True)
    fingerprint = prnu.extract_multiple_aligned(
        reference_images,
        levels=config.wavelet_levels,
        sigma=config.wavelet_sigma,
        processes=1,
        tqdm_str=None,
    ).astype(np.float32)
    height, width = fingerprint.shape
    band_index, radius = radial_index((height, width), config.bands)
    flat_band_index = band_index.ravel()
    n_queries, n_conditions, bands = len(queries), len(CONDITIONS), config.bands
    shape = (n_queries, n_conditions, bands)
    cross_band = np.zeros(shape, dtype=np.float64)
    observed_energy = np.zeros(shape, dtype=np.float64)
    expected_energy = np.zeros(shape, dtype=np.float64)
    shifted_cross_band = np.zeros(shape, dtype=np.float64)
    shifted_expected_energy = np.zeros(shape, dtype=np.float64)
    transfer_cross = np.zeros(shape, dtype=np.float64)
    clean_residual_energy = np.zeros((n_queries, bands), dtype=np.float64)
    global_pce = np.zeros((n_queries, n_conditions), dtype=np.float64)
    shifted_global_pce = np.zeros_like(global_pce)
    coordinate_pce = np.zeros_like(global_pce)
    shifted_coordinate_pce = np.zeros_like(global_pce)
    pce_dy = np.zeros((n_queries, n_conditions), dtype=np.int16)
    pce_dx = np.zeros_like(pce_dy)

    shifted_fingerprint = np.roll(fingerprint, (config.shift_y, config.shift_x), axis=(0, 1))
    for query_index, query in enumerate(queries):
        source = read_rgb(Path(query.path))
        if source.shape[:2] != (height, width):
            raise ValueError(f"Query has shape {source.shape}, expected {(height, width, 3)}: {query.path}")
        clean_residual = prnu.extract_single(
            source,
            levels=config.wavelet_levels,
            sigma=config.wavelet_sigma,
        ).astype(np.float32)
        clean_fft = np.fft.fft2(clean_residual)
        clean_residual_energy[query_index] = _band_sum(
            np.abs(clean_fft) ** 2, flat_band_index, bands
        )
        for condition_index, condition in enumerate(CONDITIONS):
            image = source if condition == "clean" else degrade(source, condition)
            residual = clean_residual if condition == "clean" else prnu.extract_single(
                image,
                levels=config.wavelet_levels,
                sigma=config.wavelet_sigma,
            ).astype(np.float32)
            residual_fft = clean_fft if condition == "clean" else np.fft.fft2(residual)
            expected = _expected_pattern(image, fingerprint)
            shifted_expected = _expected_pattern(image, shifted_fingerprint)
            expected_fft = np.fft.fft2(expected)
            shifted_expected_fft = np.fft.fft2(shifted_expected)
            cross_spectrum = residual_fft * np.conj(expected_fft)
            shifted_spectrum = residual_fft * np.conj(shifted_expected_fft)
            cross_band[query_index, condition_index] = _band_sum(
                np.real(cross_spectrum), flat_band_index, bands
            )
            observed_energy[query_index, condition_index] = _band_sum(
                np.abs(residual_fft) ** 2, flat_band_index, bands
            )
            expected_energy[query_index, condition_index] = _band_sum(
                np.abs(expected_fft) ** 2, flat_band_index, bands
            )
            shifted_cross_band[query_index, condition_index] = _band_sum(
                np.real(shifted_spectrum), flat_band_index, bands
            )
            shifted_expected_energy[query_index, condition_index] = _band_sum(
                np.abs(shifted_expected_fft) ** 2, flat_band_index, bands
            )
            transfer_cross[query_index, condition_index] = _band_sum(
                np.real(residual_fft * np.conj(clean_fft)), flat_band_index, bands
            )
            global_pce[query_index, condition_index], pce_dy[query_index, condition_index], pce_dx[
                query_index, condition_index
            ] = pce_from_spectrum(cross_spectrum)
            shifted_global_pce[query_index, condition_index] = pce_from_spectrum(shifted_spectrum)[0]
            coordinate_pce[query_index, condition_index] = pce_from_spectrum(
                cross_spectrum, local_radius=4
            )[0]
            shifted_coordinate_pce[query_index, condition_index] = pce_from_spectrum(
                shifted_spectrum, local_radius=4
            )[0]
        print(
            f"query features {query_index + 1:02d}/{n_queries:02d} "
            f"{query.sensor}/{query.split}/{query.pair_index}",
            flush=True,
        )

    payload = {
        "fingerprint": fingerprint,
        "radius": radius,
        "cross_band": cross_band,
        "observed_energy": observed_energy,
        "expected_energy": expected_energy,
        "shifted_cross_band": shifted_cross_band,
        "shifted_expected_energy": shifted_expected_energy,
        "transfer_cross": transfer_cross,
        "clean_residual_energy": clean_residual_energy,
        "global_pce": global_pce,
        "shifted_global_pce": shifted_global_pce,
        "coordinate_pce": coordinate_pce,
        "shifted_coordinate_pce": shifted_coordinate_pce,
        "pce_dy": pce_dy,
        "pce_dx": pce_dx,
        "query_paths": np.asarray([query.relative_path for query in queries]),
    }
    _save_feature_cache(cache_path, signature, payload)
    return payload


def weighted_ncc(
    cross_band: np.ndarray,
    observed_energy: np.ndarray,
    expected_energy: np.ndarray,
    filter_curve: np.ndarray,
) -> np.ndarray:
    curve = np.asarray(filter_curve, dtype=np.float64)
    numerator = np.asarray(cross_band, dtype=np.float64) @ curve
    residual_norm_sq = np.asarray(observed_energy, dtype=np.float64) @ np.square(curve)
    expected_norm_sq = np.sum(np.asarray(expected_energy, dtype=np.float64), axis=-1)
    return numerator / np.sqrt(np.maximum(residual_norm_sq * expected_norm_sq, EPS))


def empirical_attenuation(
    features: dict[str, np.ndarray], calibration_mask: np.ndarray, condition_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if CONDITIONS[condition_index] == "clean":
        ones = np.ones(features["radius"].shape, dtype=np.float64)
        return ones, ones, ones
    numerator = features["transfer_cross"][calibration_mask, condition_index].sum(axis=0)
    denominator = features["clean_residual_energy"][calibration_mask].sum(axis=0)
    raw = numerator / np.maximum(denominator, EPS)
    reference_scale = float(np.median(np.clip(raw[:3], 1e-12, None)))
    if not math.isfinite(reference_scale) or reference_scale <= 1e-12:
        reference_scale = float(np.max(np.clip(raw, 1e-12, None)))
    normalized = np.clip(raw / max(reference_scale, 1e-12), 1e-12, 1.0)
    isotonic = IsotonicRegression(increasing=False, y_min=1e-12, y_max=1.0)
    monotone = np.asarray(
        isotonic.fit_transform(features["radius"], normalized), dtype=np.float64
    )
    return raw, normalized, monotone


def gaussian_log_symbol(radius: np.ndarray, parameter: float) -> np.ndarray:
    return -float(parameter) * np.square(radius)


def g_log_symbol(radius: np.ndarray, n_eff: float) -> np.ndarray:
    y = np.clip(np.asarray(radius, dtype=np.float64), 0.0, 1.0 - 1e-9)
    g = y + (1.0 - y) * np.log1p(-y)
    return -float(n_eff) * g


def bernoulli_log_symbol(radius: np.ndarray, n_eff: float, order: int) -> np.ndarray:
    """Phenomenological truncation of the paper's log-symbol expansion."""

    y = np.clip(np.asarray(radius, dtype=np.float64), 0.0, 1.0 - 1e-9)
    remaining = float(n_eff) * (1.0 - y)
    value = g_log_symbol(y, n_eff)
    if order >= 2:
        value += (1.0 / 12.0) * (1.0 / float(n_eff) - 1.0 / remaining)
    if order >= 4:
        value -= (1.0 / 360.0) * (float(n_eff) ** -3 - remaining ** -3)
    return value


def exact_pochhammer_log_symbol(radius: np.ndarray, n_eff: float) -> np.ndarray:
    """Continuous-gamma version of the exact normalized Pochhammer candidate."""

    y = np.clip(np.asarray(radius, dtype=np.float64), 0.0, 1.0 - 1e-9)
    n_eff = float(n_eff)
    m = n_eff * y
    return (
        gammaln(n_eff + 1.0)
        - gammaln(n_eff - m + 1.0)
        - m * np.log(n_eff)
        + 0.5 * np.log1p(-y)
    )


def symbol_curve(method: str, radius: np.ndarray, parameter: float) -> np.ndarray:
    if parameter == 0.0:
        return np.ones_like(radius, dtype=np.float64)
    if method == "gaussian_heat":
        log_curve = gaussian_log_symbol(radius, parameter)
    elif method == "g_core":
        log_curve = g_log_symbol(radius, parameter)
    elif method == "g_plus_b2":
        log_curve = bernoulli_log_symbol(radius, parameter, order=2)
    elif method == "g_plus_b2_plus_b4":
        log_curve = bernoulli_log_symbol(radius, parameter, order=4)
    elif method == "exact_pochhammer_candidate":
        log_curve = exact_pochhammer_log_symbol(radius, parameter)
    else:
        raise ValueError(method)
    log_curve = np.asarray(log_curve, dtype=np.float64)
    log_curve -= log_curve[0]
    # The mathematical series is used only as a monotone radial prior here.
    log_curve = np.minimum.accumulate(np.minimum(log_curve, 0.0))
    return np.exp(np.clip(log_curve, -80.0, 0.0))


def fit_symbol_parameter(
    method: str, radius: np.ndarray, attenuation: np.ndarray, condition: str
) -> tuple[float, np.ndarray, float]:
    if condition == "clean":
        return 0.0, np.ones_like(radius), 0.0
    if method == "gaussian_heat":
        grid = np.geomspace(1e-3, 500.0, 600)
    else:
        # n_eff is merely an effective radial-strength coordinate.  It is not
        # interpreted as an actual Bernstein sample count in this experiment.
        grid = np.geomspace(8.0, 4096.0, 600)
    target = np.log(np.clip(attenuation, 1e-12, 1.0))
    best_loss = float("inf")
    best_parameter = float(grid[0])
    best_curve = np.ones_like(radius)
    for parameter in grid:
        curve = symbol_curve(method, radius, float(parameter))
        loss = float(np.mean(np.square(np.log(np.clip(curve, 1e-12, 1.0)) - target)))
        if loss < best_loss - 1e-15:
            best_loss = loss
            best_parameter = float(parameter)
            best_curve = curve
    return best_parameter, best_curve, best_loss


def paired_values(
    scores: np.ndarray, labels: np.ndarray, pair_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    unique_pairs = np.unique(pair_indices)
    positives = []
    negatives = []
    for pair in unique_pairs:
        positive = scores[(pair_indices == pair) & (labels == 1)]
        negative = scores[(pair_indices == pair) & (labels == 0)]
        if len(positive) != 1 or len(negative) != 1:
            raise ValueError(f"Pair {pair} does not contain exactly one positive and one negative")
        positives.append(float(positive[0]))
        negatives.append(float(negative[0]))
    return np.asarray(positives), np.asarray(negatives)


def score_objective(scores: np.ndarray, labels: np.ndarray, pairs: np.ndarray) -> tuple[float, float, float]:
    auc = float(roc_auc_score(labels, scores))
    positive, negative = paired_values(scores, labels, pairs)
    paired_win = float(np.mean(positive > negative) + 0.5 * np.mean(positive == negative))
    pooled = math.sqrt(0.5 * (float(np.var(positive)) + float(np.var(negative))) + 1e-20)
    separation = float((np.mean(positive) - np.mean(negative)) / pooled)
    return auc, paired_win, separation


def fit_regularization(
    curve: np.ndarray,
    calibration_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    labels: np.ndarray,
    pairs: np.ndarray,
) -> tuple[np.ndarray, float, tuple[float, float, float]]:
    cross, observed, expected = calibration_arrays
    grid = np.geomspace(1e-6, 10.0, 72)
    best_key: tuple[float, ...] | None = None
    best_filter = np.ones_like(curve)
    best_lambda = float(grid[-1])
    best_objective = (float("nan"), float("nan"), float("nan"))
    for regularization in grid:
        candidate = curve / (np.square(curve) + float(regularization))
        scores = weighted_ncc(cross, observed, expected, candidate)
        objective = score_objective(scores, labels, pairs)
        nonzero = candidate[np.abs(candidate) > 1e-15]
        gain = float(nonzero.max() / max(nonzero.min(), 1e-15)) if len(nonzero) else float("inf")
        key = (*objective, -math.log1p(gain), math.log(float(regularization)))
        if best_key is None or key > best_key:
            best_key = key
            best_filter = candidate
            best_lambda = float(regularization)
            best_objective = objective
    return best_filter, best_lambda, best_objective


def fit_empirical_cutoff(
    attenuation: np.ndarray,
    calibration_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    labels: np.ndarray,
    pairs: np.ndarray,
) -> tuple[np.ndarray, int, float, tuple[float, float, float]]:
    cross, observed, expected = calibration_arrays
    lambda_grid = np.geomspace(1e-6, 10.0, 72)
    minimum_bands = min(4, len(attenuation))
    best_key: tuple[float, ...] | None = None
    best_filter = np.ones_like(attenuation)
    best_cutoff = len(attenuation)
    best_lambda = float(lambda_grid[-1])
    best_objective = (float("nan"), float("nan"), float("nan"))
    for cutoff in range(minimum_bands, len(attenuation) + 1):
        for regularization in lambda_grid:
            candidate = attenuation / (np.square(attenuation) + float(regularization))
            candidate = candidate.copy()
            candidate[cutoff:] = 0.0
            scores = weighted_ncc(cross, observed, expected, candidate)
            objective = score_objective(scores, labels, pairs)
            nonzero = candidate[candidate > 1e-15]
            gain = float(nonzero.max() / max(nonzero.min(), 1e-15)) if len(nonzero) else float("inf")
            key = (*objective, -math.log1p(gain), -float(cutoff), math.log(float(regularization)))
            if best_key is None or key > best_key:
                best_key = key
                best_filter = candidate
                best_cutoff = cutoff
                best_lambda = float(regularization)
                best_objective = objective
    return best_filter, best_cutoff, best_lambda, best_objective


def fit_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    values = np.unique(np.asarray(scores, dtype=np.float64))
    if len(values) == 1:
        candidates = values
    else:
        candidates = np.r_[
            np.nextafter(values[0], -np.inf),
            (values[:-1] + values[1:]) / 2.0,
            np.nextafter(values[-1], np.inf),
        ]
    records = []
    for threshold in candidates:
        prediction = (scores >= threshold).astype(int)
        balanced = float(balanced_accuracy_score(labels, prediction))
        records.append((balanced, -abs(float(threshold) - float(np.median(scores))), float(threshold)))
    best = max(records)
    return best[2], best[0]


def classification_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    pairs: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    prediction = scores >= threshold
    positive, negative = paired_values(scores, labels, pairs)
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "sensitivity": float(np.mean(prediction[labels == 1])),
        "specificity": float(np.mean(~prediction[labels == 0])),
        "paired_win_rate": float(
            np.mean(positive > negative) + 0.5 * np.mean(positive == negative)
        ),
        "mean_paired_margin": float(np.mean(positive - negative)),
        "median_paired_margin": float(np.median(positive - negative)),
        "mean_positive_score": float(np.mean(scores[labels == 1])),
        "mean_negative_score": float(np.mean(scores[labels == 0])),
    }


def fit_and_score(
    features: dict[str, np.ndarray], queries: list[QueryRecord]
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[tuple[str, str], np.ndarray],
    pd.DataFrame,
]:
    labels = np.asarray([query.label for query in queries], dtype=int)
    pair_indices = np.asarray([query.pair_index for query in queries], dtype=int)
    splits = np.asarray([query.split for query in queries])
    calibration_mask = splits == "calibration"
    score_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    radial_rows: list[dict[str, Any]] = []
    fitted_filters: dict[tuple[str, str], np.ndarray] = {}

    for condition_index, condition in enumerate(CONDITIONS):
        cross = features["cross_band"][:, condition_index]
        observed = features["observed_energy"][:, condition_index]
        expected = features["expected_energy"][:, condition_index]
        calibration_arrays = (
            cross[calibration_mask],
            observed[calibration_mask],
            expected[calibration_mask],
        )
        calibration_labels = labels[calibration_mask]
        calibration_pairs = pair_indices[calibration_mask]
        raw_attenuation, normalized_attenuation, attenuation = empirical_attenuation(
            features, calibration_mask, condition_index
        )
        model_curves: dict[str, np.ndarray] = {}
        filters: dict[str, np.ndarray] = {"classic_ncc": np.ones_like(attenuation)}
        fit_info: dict[str, dict[str, Any]] = {
            "classic_ncc": {"parameter": None, "regularization": None, "cutoff_bands": None},
            "classic_pce": {"parameter": None, "regularization": None, "cutoff_bands": None},
        }

        empirical_filter, cutoff, empirical_lambda, empirical_objective = fit_empirical_cutoff(
            attenuation, calibration_arrays, calibration_labels, calibration_pairs
        )
        filters["empirical_regularized_cutoff"] = empirical_filter
        fit_info["empirical_regularized_cutoff"] = {
            "parameter": None,
            "regularization": empirical_lambda,
            "cutoff_bands": cutoff,
            "symbol_fit_log_mse": None,
            "calibration_objective": empirical_objective,
        }

        for method in sorted(PAPER_SYMBOL_METHODS, key=METHOD_ORDER.index):
            parameter, curve, fit_loss = fit_symbol_parameter(
                method, features["radius"], attenuation, condition
            )
            model_curves[method] = curve
            fitted_filter, regularization, objective = fit_regularization(
                curve, calibration_arrays, calibration_labels, calibration_pairs
            )
            filters[method] = fitted_filter
            fit_info[method] = {
                "parameter": parameter,
                "regularization": regularization,
                "cutoff_bands": None,
                "symbol_fit_log_mse": fit_loss,
                "calibration_objective": objective,
            }

        unregularized = 1.0 / np.maximum(attenuation, 1e-300)
        unregularized /= max(float(np.max(unregularized)), 1.0)
        filters["unregularized_inverse"] = unregularized
        unregularized_scores_cal = weighted_ncc(
            *calibration_arrays, unregularized
        )
        fit_info["unregularized_inverse"] = {
            "parameter": None,
            "regularization": 0.0,
            "cutoff_bands": None,
            "symbol_fit_log_mse": None,
            "calibration_objective": score_objective(
                unregularized_scores_cal, calibration_labels, calibration_pairs
            ),
            "inverse_gain_ratio": float(
                np.max(1.0 / np.maximum(attenuation, 1e-300))
                / np.min(1.0 / np.maximum(attenuation, 1e-300))
            ),
        }

        method_scores: dict[str, np.ndarray] = {
            method: weighted_ncc(cross, observed, expected, curve)
            for method, curve in filters.items()
        }
        method_scores["classic_pce"] = features["global_pce"][:, condition_index]
        for method in METHOD_ORDER:
            scores = method_scores[method]
            threshold, calibration_balanced = fit_threshold(
                scores[calibration_mask], calibration_labels
            )
            for query, score in zip(queries, scores, strict=True):
                score_rows.append(
                    {
                        "condition": condition,
                        "method": method,
                        "query": query.relative_path,
                        "sensor": query.sensor,
                        "role": query.role,
                        "label": query.label,
                        "pair_index": query.pair_index,
                        "split": query.split,
                        "score": float(score),
                        "calibration_threshold": threshold,
                    }
                )
            info = fit_info[method]
            objective = info.get("calibration_objective")
            if objective is None:
                objective = score_objective(
                    scores[calibration_mask], calibration_labels, calibration_pairs
                )
            active_filter = filters.get(method)
            nonzero = active_filter[np.abs(active_filter) > 1e-15] if active_filter is not None else np.asarray([])
            fit_rows.append(
                {
                    "condition": condition,
                    "method": method,
                    "fit_split": "calibration_only",
                    "phenomenological_paper_symbol": method in PAPER_SYMBOL_METHODS,
                    "parameter": info.get("parameter"),
                    "regularization": info.get("regularization"),
                    "cutoff_bands": info.get("cutoff_bands"),
                    "symbol_fit_log_mse": info.get("symbol_fit_log_mse"),
                    "calibration_auc": objective[0],
                    "calibration_paired_win_rate": objective[1],
                    "calibration_standardized_separation": objective[2],
                    "calibration_threshold": threshold,
                    "calibration_threshold_balanced_accuracy": calibration_balanced,
                    "filter_nonzero_bands": int(len(nonzero)) if active_filter is not None else None,
                    "filter_gain_ratio": (
                        float(np.max(np.abs(nonzero)) / max(np.min(np.abs(nonzero)), 1e-15))
                        if len(nonzero)
                        else None
                    ),
                    "unregularized_inverse_gain_ratio": info.get("inverse_gain_ratio"),
                }
            )
            if active_filter is not None:
                fitted_filters[(condition, method)] = active_filter.copy()

        for band, radius in enumerate(features["radius"]):
            row: dict[str, Any] = {
                "condition": condition,
                "band": band,
                "radius": float(radius),
                "empirical_transfer_raw": float(raw_attenuation[band]),
                "empirical_transfer_normalized": float(normalized_attenuation[band]),
                "empirical_transfer_monotone": float(attenuation[band]),
            }
            for method in PAPER_SYMBOL_METHODS:
                row[f"{method}_forward_curve"] = float(model_curves[method][band])
            for method, curve in filters.items():
                row[f"{method}_inverse_filter"] = float(curve[band])
            radial_rows.append(row)

    scores_frame = pd.DataFrame(score_rows)
    fits_frame = pd.DataFrame(fit_rows)
    metrics_rows: list[dict[str, Any]] = []
    for (condition, method, split), group in scores_frame.groupby(
        ["condition", "method", "split"], sort=False
    ):
        threshold = float(group["calibration_threshold"].iloc[0])
        metrics_rows.append(
            {
                "condition": condition,
                "method": method,
                "split": split,
                "n_positive": int((group.label == 1).sum()),
                "n_negative": int((group.label == 0).sum()),
                "threshold_source": "calibration_only",
                "threshold": threshold,
                **classification_metrics(
                    group.score.to_numpy(),
                    group.label.to_numpy(),
                    group.pair_index.to_numpy(),
                    threshold,
                ),
            }
        )
    return scores_frame, fits_frame, pd.DataFrame(radial_rows), fitted_filters, pd.DataFrame(metrics_rows)


def paired_query_bootstrap(
    scores: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sealed = scores[scores.split == "sealed_test"].copy()
    replicate_rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        condition_frame = sealed[sealed.condition == condition]
        by_method: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for method in METHOD_ORDER:
            method_frame = condition_frame[condition_frame.method == method]
            positive, negative = paired_values(
                method_frame.score.to_numpy(),
                method_frame.label.to_numpy(),
                method_frame.pair_index.to_numpy(),
            )
            by_method[method] = (
                positive,
                negative,
                float(method_frame.calibration_threshold.iloc[0]),
            )
        rng = np.random.default_rng(stable_seed(seed, condition, "paired_query_bootstrap"))
        n_pairs = len(by_method["classic_ncc"][0])
        for replicate in range(replicates):
            selected = rng.integers(0, n_pairs, n_pairs)
            baseline_positive, baseline_negative, baseline_threshold = by_method["classic_ncc"]
            baseline_scores = np.r_[baseline_positive[selected], baseline_negative[selected]]
            bootstrap_labels = np.r_[np.ones(n_pairs, dtype=int), np.zeros(n_pairs, dtype=int)]
            baseline_auc = float(roc_auc_score(bootstrap_labels, baseline_scores))
            baseline_balanced = float(
                balanced_accuracy_score(bootstrap_labels, baseline_scores >= baseline_threshold)
            )
            for method in METHOD_ORDER:
                positive, negative, threshold = by_method[method]
                sampled_scores = np.r_[positive[selected], negative[selected]]
                auc = float(roc_auc_score(bootstrap_labels, sampled_scores))
                balanced = float(
                    balanced_accuracy_score(bootstrap_labels, sampled_scores >= threshold)
                )
                paired_win = float(
                    np.mean(positive[selected] > negative[selected])
                    + 0.5 * np.mean(positive[selected] == negative[selected])
                )
                replicate_rows.append(
                    {
                        "condition": condition,
                        "replicate": replicate,
                        "method": method,
                        "auc": auc,
                        "balanced_accuracy": balanced,
                        "paired_win_rate": paired_win,
                        "mean_paired_margin": float(
                            np.mean(positive[selected] - negative[selected])
                        ),
                        "auc_delta_vs_classic_ncc": auc - baseline_auc,
                        "balanced_accuracy_delta_vs_classic_ncc": balanced
                        - baseline_balanced,
                    }
                )
    replicates_frame = pd.DataFrame(replicate_rows)
    summary_rows: list[dict[str, Any]] = []
    metrics = (
        "auc",
        "balanced_accuracy",
        "paired_win_rate",
        "mean_paired_margin",
        "auc_delta_vs_classic_ncc",
        "balanced_accuracy_delta_vs_classic_ncc",
    )
    for (condition, method), group in replicates_frame.groupby(["condition", "method"], sort=False):
        row: dict[str, Any] = {
            "condition": condition,
            "method": method,
            "replicates": replicates,
            "resampling_unit": "paired_query_index_one_positive_plus_one_negative",
        }
        for metric in metrics:
            values = group[metric].to_numpy()
            row[f"{metric}_bootstrap_mean"] = float(np.mean(values))
            row[f"{metric}_lo95"] = float(np.quantile(values, 0.025))
            row[f"{metric}_hi95"] = float(np.quantile(values, 0.975))
        summary_rows.append(row)
    return replicates_frame, pd.DataFrame(summary_rows)


def spatial_falsification(
    features: dict[str, np.ndarray],
    queries: list[QueryRecord],
    fitted_filters: dict[tuple[str, str], np.ndarray],
    *,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    sealed_positive = np.asarray(
        [query.split == "sealed_test" and query.label == 1 for query in queries]
    )
    for condition_index, condition in enumerate(CONDITIONS):
        cross = features["cross_band"][:, condition_index]
        shifted_cross = features["shifted_cross_band"][:, condition_index]
        observed = features["observed_energy"][:, condition_index]
        expected = features["expected_energy"][:, condition_index]
        shifted_expected = features["shifted_expected_energy"][:, condition_index]
        methods = [method for method in METHOD_ORDER if method != "classic_pce"]
        for method in methods:
            curve = fitted_filters[(condition, method)]
            aligned_scores = weighted_ncc(cross, observed, expected, curve)
            shifted_scores = weighted_ncc(shifted_cross, observed, shifted_expected, curve)
            for query_index in np.flatnonzero(sealed_positive):
                rows.append(
                    {
                        "condition": condition,
                        "method": method,
                        "query": queries[query_index].relative_path,
                        "pair_index": queries[query_index].pair_index,
                        "aligned_score": float(aligned_scores[query_index]),
                        "shifted_score": float(shifted_scores[query_index]),
                        "aligned_minus_shifted": float(
                            aligned_scores[query_index] - shifted_scores[query_index]
                        ),
                        "shift": f"{SHIFT_NULL[0]}x{SHIFT_NULL[1]}",
                    }
                )
        for method, aligned_values, shifted_values in [
            (
                "classic_pce",
                features["global_pce"][:, condition_index],
                features["shifted_global_pce"][:, condition_index],
            ),
            (
                "coordinate_fixed_pce_window4",
                features["coordinate_pce"][:, condition_index],
                features["shifted_coordinate_pce"][:, condition_index],
            ),
        ]:
            for query_index in np.flatnonzero(sealed_positive):
                rows.append(
                    {
                        "condition": condition,
                        "method": method,
                        "query": queries[query_index].relative_path,
                        "pair_index": queries[query_index].pair_index,
                        "aligned_score": float(aligned_values[query_index]),
                        "shifted_score": float(shifted_values[query_index]),
                        "aligned_minus_shifted": float(
                            aligned_values[query_index] - shifted_values[query_index]
                        ),
                        "shift": f"{SHIFT_NULL[0]}x{SHIFT_NULL[1]}",
                    }
                )
    frame = pd.DataFrame(rows)
    summary_rows: list[dict[str, Any]] = []
    for (condition, method), group in frame.groupby(["condition", "method"], sort=False):
        deltas = group.aligned_minus_shifted.to_numpy()
        rng = np.random.default_rng(stable_seed(seed, condition, method, "spatial_falsification"))
        draws = np.empty(bootstrap_replicates, dtype=np.float64)
        for index in range(bootstrap_replicates):
            selected = rng.integers(0, len(deltas), len(deltas))
            draws[index] = float(np.mean(deltas[selected]))
        summary_rows.append(
            {
                "condition": condition,
                "method": method,
                "n_sealed_positive_queries": len(deltas),
                "mean_aligned_score": float(group.aligned_score.mean()),
                "mean_shifted_score": float(group.shifted_score.mean()),
                "mean_aligned_minus_shifted": float(np.mean(deltas)),
                "median_aligned_minus_shifted": float(np.median(deltas)),
                "fraction_aligned_higher": float(
                    np.mean(deltas > 0) + 0.5 * np.mean(deltas == 0)
                ),
                "mean_delta_lo95": float(np.quantile(draws, 0.025)),
                "mean_delta_hi95": float(np.quantile(draws, 0.975)),
            }
        )
    return frame, pd.DataFrame(summary_rows)


def summarize_result(
    metrics: pd.DataFrame,
    fits: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    falsification_summary: pd.DataFrame,
) -> dict[str, Any]:
    sealed = metrics[metrics.split == "sealed_test"].copy()
    calibration = metrics[metrics.split == "calibration"].copy()
    honest_selected = []
    descriptive_best = []
    for condition in CONDITIONS:
        calibration_condition = calibration[calibration.condition == condition].copy()
        calibration_condition["method_order"] = calibration_condition.method.map(
            {method: index for index, method in enumerate(METHOD_ORDER)}
        )
        selected_row = calibration_condition.sort_values(
            ["auc", "paired_win_rate", "balanced_accuracy", "method_order"],
            ascending=[False, False, False, True],
            kind="mergesort",
        ).iloc[0]
        sealed_selected = sealed[
            (sealed.condition == condition) & (sealed.method == selected_row.method)
        ].iloc[0]
        honest_selected.append(
            {
                "condition": condition,
                "method_selected_on_calibration": selected_row.method,
                "calibration_auc": selected_row.auc,
                "sealed_auc": sealed_selected.auc,
                "sealed_balanced_accuracy": sealed_selected.balanced_accuracy,
                "sealed_paired_win_rate": sealed_selected.paired_win_rate,
            }
        )
        sealed_condition = sealed[sealed.condition == condition].copy()
        sealed_condition["method_order"] = sealed_condition.method.map(
            {method: index for index, method in enumerate(METHOD_ORDER)}
        )
        best_row = sealed_condition.sort_values(
            ["auc", "paired_win_rate", "balanced_accuracy", "method_order"],
            ascending=[False, False, False, True],
            kind="mergesort",
        ).iloc[0]
        descriptive_best.append(
            {
                "condition": condition,
                "method": best_row.method,
                "sealed_auc": best_row.auc,
                "sealed_balanced_accuracy": best_row.balanced_accuracy,
                "sealed_paired_win_rate": best_row.paired_win_rate,
                "warning": "post-hoc descriptive winner; not an additional validation selection",
            }
        )
    clean_shift = falsification_summary[
        (falsification_summary.condition == "clean")
        & falsification_summary.method.isin(["classic_ncc", "coordinate_fixed_pce_window4"])
    ]
    return {
        "status": "exploratory_small_same_model_device_validation",
        "claim_boundary": (
            "This tests device-specific PRNU continuity in 5 sealed positive and 5 sealed "
            "same-model negative queries per condition. It is not liveness, face identity, "
            "cryptographic provenance, or deployment validation."
        ),
        "generalization_boundary": (
            "This is a pair-specific camera_19-versus-camera_21 pilot: both classes contribute "
            "five calibration queries, while neither class's five sealed queries contributes "
            "to any fit. It is not unseen-negative-sensor or unseen-camera-model generalization."
        ),
        "paper_symbol_boundary": (
            "Gaussian/G/B2/B4/Pochhammer curves are phenomenological radial priors. "
            "The experiment does not identify JPEG or camera processing with the paper's "
            "Bernstein forward operator and does not claim exact backward inversion."
        ),
        "honest_calibration_selected_results": honest_selected,
        "posthoc_descriptive_sealed_winners": descriptive_best,
        "clean_spatial_falsification": clean_shift.to_dict(orient="records"),
        "n_calibration_queries": 10,
        "n_sealed_queries": 10,
        "sealed_positive": 5,
        "sealed_same_model_negative": 5,
        "uncertainty_warning": (
            "Only five paired query indices are sealed; percentile bootstrap intervals are "
            "descriptive and discrete, not population-level guarantees."
        ),
        "bootstrap_summary_rows": len(bootstrap_summary),
        "fit_rows": len(fits),
    }


def run_validation(config: RunConfig, *, force: bool, verify_inputs: bool) -> dict[str, Any]:
    started = time.monotonic()
    data_root = Path(config.data_root).resolve()
    artifact_root = Path(config.artifact_root).resolve()
    if not artifact_root.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError(f"Artifact root must remain inside the new project: {PROJECT_ROOT}")
    artifact_root.mkdir(parents=True, exist_ok=True)
    manifest, references, queries = load_protocol(data_root)
    verification = (
        verify_protocol_inputs(data_root, manifest, references, queries)
        if verify_inputs
        else {"status": "skipped_by_cli"}
    )
    feature_cache = artifact_root / "feature_cache_v2.npz"
    features = extract_features(
        data_root,
        references,
        queries,
        config,
        cache_path=feature_cache,
        force=force,
    )
    np.save(artifact_root / "reference_fingerprint.npy", features["fingerprint"])
    scores, fits, radial, fitted_filters, metrics = fit_and_score(features, queries)
    bootstrap_replicates, bootstrap_summary = paired_query_bootstrap(
        scores, replicates=config.bootstrap_replicates, seed=config.seed
    )
    falsification, falsification_summary = spatial_falsification(
        features,
        queries,
        fitted_filters,
        bootstrap_replicates=config.bootstrap_replicates,
        seed=config.seed,
    )

    _atomic_csv(artifact_root / "query_scores.csv", scores)
    _atomic_csv(artifact_root / "fitted_parameters.csv", fits)
    _atomic_csv(artifact_root / "radial_transfer_and_filters.csv", radial)
    _atomic_csv(artifact_root / "method_metrics.csv", metrics)
    _atomic_csv(artifact_root / "paired_query_bootstrap_replicates.csv", bootstrap_replicates)
    _atomic_csv(artifact_root / "paired_query_bootstrap_summary.csv", bootstrap_summary)
    _atomic_csv(artifact_root / "spatial_falsification.csv", falsification)
    _atomic_csv(artifact_root / "spatial_falsification_summary.csv", falsification_summary)

    summary = summarize_result(metrics, fits, bootstrap_summary, falsification_summary)
    summary.update(
        {
            "seed": config.seed,
            "conditions": list(CONDITIONS),
            "methods": list(METHOD_ORDER),
            "input_verification": verification,
            "runtime_seconds": time.monotonic() - started,
        }
    )
    _atomic_json(artifact_root / "summary.json", summary)

    output_files = sorted(
        path for path in artifact_root.iterdir() if path.is_file() and path.name != "provenance.json"
    )
    provenance = {
        "protocol": {
            "reference": "all five camera_19/view_1 images",
            "calibration": "first five lexicographic images per query class",
            "sealed_test": "last five lexicographic images per query class",
            "positive_sensor": "camera_19",
            "hard_negative_sensor": "camera_21",
            "same_model": "Hama C-400",
            "fit_rule": "all parameters, inverse filters, method directions, and thresholds use calibration only",
            "generalization_scope": (
                "pair-specific camera_19-versus-camera_21 calibration; sealed query outcomes "
                "never enter fitting; not unseen-negative-sensor generalization"
            ),
            "bootstrap_unit": "paired query index (one positive and one hard negative)",
        },
        "paper_symbols_are_phenomenological": True,
        "paper_symbol_disclaimer": summary["paper_symbol_boundary"],
        "dataset": {
            "id": manifest["dataset_id"],
            "revision": manifest["dataset_revision"],
            "license": manifest["license"],
            "source": manifest["source"],
            "citation": manifest["citation"],
            "manifest_path": str(data_root / "manifest.json"),
            "manifest_sha256": sha256_file(data_root / "manifest.json"),
        },
        "config": asdict(config),
        "degradations": feature_cache_signature(
            data_root / "manifest.json", references, queries, config
        )["degradation"],
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": PIL.__version__,
            "pywavelets": pywt.__version__,
        },
        "code": {
            "analysis_path": str(Path(__file__).resolve()),
            "analysis_sha256": sha256_file(Path(__file__)),
            "prnu_vendor_path": str(DEFAULT_PRNU_VENDOR),
            "prnu_vendor_functions_sha256": sha256_file(
                DEFAULT_PRNU_VENDOR / "prnu" / "functions.py"
            ),
            "prnu_vendor_license": "MIT",
        },
        "input_verification": verification,
        "outputs": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in output_files
        },
    }
    _atomic_json(artifact_root / "provenance.json", provenance)
    print(json.dumps(_json_ready(summary), indent=2), flush=True)
    return {"summary": summary, "metrics": metrics, "provenance": provenance}


def self_test() -> None:
    """Deterministic synthetic/unit checks; writes no project artifacts."""

    rng = np.random.default_rng(SEED)
    images = rng.integers(8, 248, size=(2, 64, 64, 3), dtype=np.uint8)
    fingerprint = prnu.extract_multiple_aligned(
        list(images), levels=2, sigma=5.0, processes=1, tqdm_str=None
    )
    assert fingerprint.shape == (64, 64) and np.all(np.isfinite(fingerprint))
    residual = prnu.extract_single(images[0], levels=2, sigma=5.0)
    expected = _expected_pattern(images[0], fingerprint)
    index, radius = radial_index(residual.shape, 12)
    residual_fft = np.fft.fft2(residual)
    expected_fft = np.fft.fft2(expected)
    cross = _band_sum(np.real(residual_fft * np.conj(expected_fft)), index.ravel(), 12)
    observed = _band_sum(np.abs(residual_fft) ** 2, index.ravel(), 12)
    expected_energy = _band_sum(np.abs(expected_fft) ** 2, index.ravel(), 12)
    band_ncc = weighted_ncc(
        cross[None, :], observed[None, :], expected_energy[None, :], np.ones(12)
    )[0]
    direct_ncc = float(
        np.dot(residual.ravel(), expected.ravel())
        / max(float(np.linalg.norm(residual) * np.linalg.norm(expected)), EPS)
    )
    # FFT accumulation is float64 while the direct vendored residual path is
    # float32; agreement at 1e-8 is stringent for this mixed-precision check.
    assert math.isclose(float(band_ncc), direct_ncc, rel_tol=1e-8, abs_tol=1e-8)

    for condition in CONDITIONS:
        first = degrade(images[0], condition)
        second = degrade(images[0], condition)
        assert first.shape == images[0].shape and first.dtype == np.uint8
        assert np.array_equal(first, second)
    attenuation = np.exp(-3.0 * radius**2)
    for method in PAPER_SYMBOL_METHODS:
        parameter, curve, loss = fit_symbol_parameter(method, radius, attenuation, "jpeg70")
        assert parameter > 0 and np.all(np.isfinite(curve)) and np.all(curve > 0)
        assert np.all(np.diff(curve) <= 1e-12) and math.isfinite(loss)

    pattern = rng.normal(size=(96, 96)).astype(np.float64)
    spectrum = np.fft.fft2(pattern) * np.conj(np.fft.fft2(pattern))
    aligned_pce, dy, dx = pce_from_spectrum(spectrum, local_radius=4)
    shifted_pattern = np.roll(pattern, SHIFT_NULL, axis=(0, 1))
    shifted_spectrum = np.fft.fft2(pattern) * np.conj(np.fft.fft2(shifted_pattern))
    shifted_pce = pce_from_spectrum(shifted_spectrum, local_radius=4)[0]
    assert aligned_pce > shifted_pce and (dy, dx) == (0, 0)

    scores = np.asarray([0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.3, 0.1, -0.1, 0.0])
    labels = np.r_[np.ones(5, dtype=int), np.zeros(5, dtype=int)]
    pairs = np.r_[np.arange(5), np.arange(5)]
    threshold, balanced = fit_threshold(scores, labels)
    assert balanced >= 0.9 and math.isfinite(threshold)
    assert score_objective(scores, labels, pairs)[0] > 0.9
    assert DEFAULT_ARTIFACT_ROOT.resolve().is_relative_to(PROJECT_ROOT.resolve())
    print("prnu_bench_validation self-test: PASS")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the leakage-controlled PRNU-Bench heat-symbol validation."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--bands", type=int, default=DEFAULT_BANDS)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--force", action="store_true", help="Rebuild the valid feature cache.")
    parser.add_argument(
        "--skip-input-verification",
        action="store_true",
        help="Skip SHA-256/byte verification (recorded in provenance; not recommended).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic synthetic/unit checks and exit without writing artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.bands < 8 or args.bands > 64:
        raise ValueError("--bands must be in [8, 64]")
    if args.bootstrap < 100:
        raise ValueError("--bootstrap must be at least 100")
    config = RunConfig(
        data_root=str(args.data_root.resolve()),
        artifact_root=str(args.artifact_root.resolve()),
        bands=int(args.bands),
        bootstrap_replicates=int(args.bootstrap),
    )
    run_validation(
        config,
        force=bool(args.force),
        verify_inputs=not bool(args.skip_input_verification),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
