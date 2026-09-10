#!/usr/bin/env python3
"""Fit the locked PHYSRES3-CHI method definitions without PHYSRES4 payloads.

The PHYSRES4 config was hashed before the input payload manifest was resolved.
This script now freezes per-condition NCC, empirical-cutoff, and Gaussian
weights using only the pre-existing PHYSRES1 CHI calibration/evaluation split.
No PHYSRES4 image path is opened here.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "locked_replication_config.json"
INPUT_MANIFEST_PATH = ROOT / "data" / "prnu_bench_20" / "manifest.json"
OUTPUT_PATH = ROOT / "frozen_weights.json"
OLD_ROOT = Path("/Users/rick/Downloads/physres1_pilot")
CHI_MANIFEST = OLD_ROOT / "data" / "chi_iso_subset_manifest.csv"
CHI_CACHE = OLD_ROOT / "results" / "feature_cache.npz"
PHYSRES3_SOURCE = Path("/Users/rick/Downloads/physres3_prnu_heat_transfer/prnu_heat_experiment.py")
VENDOR = OLD_ROOT / "vendor" / "prnu-python"
PYTHON_VENDOR = OLD_ROOT / "vendor" / "python"
SEED = 20260814
N_BANDS = 20
CONDITIONS = ("clean", "jpeg70", "jpeg30", "h264_crf23", "h264_crf35", "crop80", "scale50")


for value in (VENDOR, PYTHON_VENDOR):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

import prnu  # noqa: E402
from PIL import Image  # noqa: E402


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def radial_index(shape: tuple[int, int], n_bands: int = N_BANDS) -> tuple[np.ndarray, np.ndarray]:
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(0.5)
    index = np.minimum((radius * n_bands).astype(np.int16), n_bands - 1)
    centers = (np.arange(n_bands, dtype=float) + 0.5) / n_bands
    return index, centers


def standard_fingerprint(images: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    intensity = np.stack([prnu.rgb2gray(image) for image in images]).astype(np.float64)
    numerator = np.sum(residuals.astype(np.float64) * intensity, axis=0)
    denominator = np.sum(intensity**2, axis=0) + 1.0
    fingerprint = (numerator / denominator).astype(np.float32)
    fingerprint = prnu.zero_mean_total(fingerprint.copy())
    return prnu.wiener_dft(fingerprint, float(fingerprint.std(ddof=1))).astype(np.float32)


def band_features(
    residual: np.ndarray,
    intensity: np.ndarray,
    fingerprint: np.ndarray,
    band_index: np.ndarray,
) -> np.ndarray:
    observed = np.fft.fft2(residual).ravel()
    expected = np.fft.fft2(intensity * fingerprint).ravel()
    index = band_index.ravel()
    cross = np.bincount(index, np.real(observed * np.conj(expected)), minlength=N_BANDS)
    observed_energy = np.bincount(index, np.abs(observed) ** 2, minlength=N_BANDS)
    expected_energy = np.bincount(index, np.abs(expected) ** 2, minlength=N_BANDS)
    return cross / np.sqrt(observed_energy * expected_energy + 1e-20)


def degrade(image: np.ndarray, condition: str) -> np.ndarray:
    # Parameter routing was locked before the future payload paths were opened.
    # H.264 development fitting uses the closest pre-existing CHI degradation
    # family: CRF23 -> JPEG70, CRF35 -> JPEG30.  The actual PHYSRES4 queries are
    # encoded through libx264 and never used for refitting.
    if condition == "clean":
        return image.copy()
    if condition in {"jpeg70", "h264_crf23"}:
        quality = 70
        from io import BytesIO
        buf = BytesIO()
        Image.fromarray(image).save(buf, "JPEG", quality=quality, subsampling=2, optimize=False, progressive=False)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    if condition in {"jpeg30", "h264_crf35"}:
        quality = 30
        from io import BytesIO
        buf = BytesIO()
        Image.fromarray(image).save(buf, "JPEG", quality=quality, subsampling=2, optimize=False, progressive=False)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    pil = Image.fromarray(image)
    if condition == "crop80":
        height, width = image.shape[:2]
        crop_h, crop_w = round(height * 0.8), round(width * 0.8)
        y0, x0 = (height - crop_h) // 2, (width - crop_w) // 2
        return np.asarray(
            pil.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize((width, height), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    if condition == "scale50":
        height, width = image.shape[:2]
        return np.asarray(
            pil.resize((round(width * 0.5), round(height * 0.5)), Image.Resampling.LANCZOS).resize(
                (width, height), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )
    raise ValueError(condition)


def fit_weights(positive: np.ndarray, negative: np.ndarray, radius: np.ndarray) -> dict[str, Any]:
    pooled_var = 0.5 * (positive.var(axis=0) + negative.var(axis=0)) + 1e-8
    effect = (positive.mean(axis=0) - negative.mean(axis=0)) / np.sqrt(pooled_var)
    # EC reproduces PHYSRES3's calibration-AUC selection and smallest-cutoff tie break.
    best_auc = -np.inf
    best_cutoff = 1
    from sklearn.metrics import roc_auc_score
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    for cutoff in range(1, N_BANDS + 1):
        weight = np.maximum(effect[:cutoff], 0.0) / np.sqrt(pooled_var[:cutoff])
        scores = np.r_[positive[:, :cutoff] @ weight, negative[:, :cutoff] @ weight]
        auc = float(roc_auc_score(labels, scores))
        if auc > best_auc + 1e-12:
            best_auc, best_cutoff = auc, cutoff
    empirical = np.zeros(N_BANDS, dtype=float)
    empirical[:best_cutoff] = np.maximum(effect[:best_cutoff], 0.0) / np.sqrt(pooled_var[:best_cutoff])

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
        "classic_ncc": np.ones(N_BANDS).tolist(),
        "empirical_cutoff": empirical.tolist(),
        "gaussian_weighting": gaussian.tolist(),
        "effect": effect.tolist(),
        "pooled_variance": pooled_var.tolist(),
        "empirical_cutoff_bands": int(best_cutoff),
        "empirical_calibration_auc": float(best_auc),
        "gaussian_tau": float(best[1]),
        "gaussian_intercept": float(best[3]),
        "gaussian_fit_mse": float(best[0]),
    }


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["protocol_status"] != "LOCKED_BEFORE_PHYSRES4_PAYLOAD_DOWNLOAD_OR_SCORING":
        raise RuntimeError("Protocol config is not locked")
    manifest = pd.read_csv(CHI_MANIFEST)
    cache = np.load(CHI_CACHE, allow_pickle=True)
    images = cache["images"]
    residuals = cache["residuals"]
    paths = [str(item) for item in cache["paths"]]
    path_index = {path: index for index, path in enumerate(paths)}
    devices = sorted(manifest.device.unique())
    band_index, radius = radial_index(images.shape[1:3])
    fingerprints: dict[str, np.ndarray] = {}
    for device in devices:
        rows = manifest[(manifest.device == device) & (manifest.split == "VERIFIER_PRIVATE")]
        chosen = [path_index[str(path)] for path in rows.relative_path]
        fingerprints[device] = standard_fingerprint(images[chosen], residuals[chosen])

    calibration_rows = manifest[manifest.split.eq("REAL_CAL")]
    condition_weights: dict[str, Any] = {}
    for condition in CONDITIONS:
        positive: list[np.ndarray] = []
        negative: list[np.ndarray] = []
        for count, (_, row) in enumerate(calibration_rows.iterrows(), start=1):
            path = str(row.relative_path)
            image = images[path_index[path]] if condition == "clean" else degrade(images[path_index[path]], condition)
            residual = cache["residuals"][path_index[path]] if condition == "clean" else prnu.extract_single(image, levels=4, sigma=5)
            intensity = prnu.rgb2gray(image).astype(np.float32)
            for target in devices:
                feature = band_features(residual, intensity, fingerprints[target], band_index)
                (positive if target == row.device else negative).append(feature)
        condition_weights[condition] = fit_weights(np.asarray(positive), np.asarray(negative), radius)
        print(
            condition,
            "cutoff=", condition_weights[condition]["empirical_cutoff_bands"],
            "tau=", f"{condition_weights[condition]['gaussian_tau']:.9g}",
            flush=True,
        )

    output = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "status": "FROZEN_BEFORE_PHYSRES4_QUERY_SCORING",
        "fit_dataset": "PHYSRES1 CHI ISO: REAL_CAL queries and VERIFIER_PRIVATE fingerprints",
        "fit_physical_devices": devices,
        "future_test_payloads_opened": False,
        "conditions": list(CONDITIONS),
        "radial_centers": radius.tolist(),
        "weights": condition_weights,
        "condition_proxy_note": {
            "h264_crf23": "weights frozen from CHI JPEG70 development residuals",
            "h264_crf35": "weights frozen from CHI JPEG30 development residuals"
        },
        "hashes": {
            "locked_config_sha256": sha256_file(CONFIG_PATH),
            "input_manifest_sha256": sha256_file(INPUT_MANIFEST_PATH),
            "chi_manifest_sha256": sha256_file(CHI_MANIFEST),
            "chi_cache_sha256": sha256_file(CHI_CACHE),
            "physres3_definition_source_sha256": sha256_file(PHYSRES3_SOURCE),
            "prnu_vendor_functions_sha256": sha256_file(VENDOR / "prnu" / "functions.py"),
            "freeze_script_sha256_before_output": sha256_file(Path(__file__)),
        },
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT_PATH)
    print("frozen_weights_sha256", sha256_file(OUTPUT_PATH))


if __name__ == "__main__":
    main()
