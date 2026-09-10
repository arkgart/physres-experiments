#!/usr/bin/env python3
"""Run a resource-bounded, sealed-split PHYSRES-1 pilot on CHI ISO images.

This experiment is deliberately narrower than the full preregistration.  It
uses ten Nikon D90 devices, a 512x512 centered crop, the standard wavelet PRNU
extractor, 20 private and 16 public reference images per device, and a 41-point
global-gain family.  Calibration selects the gain and witness interval; test
data are opened only after those choices are frozen.
"""

from __future__ import annotations

import hashlib
import gc
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


ROOT = Path("/Users/rick/Downloads/physres1_pilot")
DATA_ROOT = ROOT / "data" / "chi_iso_subset"
MANIFEST_PATH = ROOT / "data" / "chi_iso_subset_manifest.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "results" / "feature_cache.npz"
CROP_SIZE = 512
LEVELS = 4
SIGMA = 5
SEED = 20260812
# The upstream fingerprint estimator and copy-attack implementation operate on
# 8-bit image intensities.  Pilot images put the mean-matching region near
# alpha=0.003; 0.012 also spans the 50 dB quality boundary.
GAINS = np.linspace(0.0, 0.012, 41)
ATTACKER_BUDGETS = (4, 8, 16)
N_BINS = 15

# Import the vendored upstream implementation after local dependencies are set
# by the wrapper/Notebook.  Importing here makes the source path explicit.
import prnu  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_crop(relative_path: str) -> np.ndarray:
    image = np.asarray(Image.open(DATA_ROOT / relative_path).convert("RGB"))
    return prnu.cut_ctr(image, (CROP_SIZE, CROP_SIZE, 3)).copy()


def rgb_gray_unit(image: np.ndarray) -> np.ndarray:
    return prnu.rgb2gray(image).astype(np.float32) / 255.0


def rgb_gray_raw(image: np.ndarray) -> np.ndarray:
    return prnu.rgb2gray(image).astype(np.float32)


def fingerprint(paths: list[str]) -> np.ndarray:
    images = [load_crop(path) for path in paths]
    return prnu.extract_multiple_aligned(
        images,
        levels=LEVELS,
        sigma=SIGMA,
        processes=1,
        tqdm_str=None,
    )


def residual(image: np.ndarray) -> np.ndarray:
    return prnu.extract_single(image, levels=LEVELS, sigma=SIGMA)


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    av = a.ravel().astype(np.float64)
    bv = b.ravel().astype(np.float64)
    denom = math.sqrt(float(av @ av) * float(bv @ bv))
    return float(av @ bv / denom) if denom else float("nan")


def score(image: np.ndarray, verifier_fingerprint: np.ndarray) -> float:
    gray = rgb_gray_raw(image)
    w = residual(image).astype(np.float64)
    pattern = gray.astype(np.float64) * verifier_fingerprint.astype(np.float64)
    mask = (gray > 0.05 * 255.0) & (gray < 0.95 * 255.0)
    numerator = float(np.sum(w[mask] * pattern[mask]))
    denominator = float(np.sum(pattern[mask] ** 2)) + 1e-12
    return numerator / denominator


def attack(image: np.ndarray, attacker_fingerprint: np.ndarray, alpha: float) -> np.ndarray:
    image_float = image.astype(np.float32)
    multiplier = 1.0 + alpha * attacker_fingerprint[:, :, None]
    forged = np.rint(np.clip(image_float * multiplier, 0.0, 255.0))
    return forged.astype(np.uint8)


def quality(original: np.ndarray, forged: np.ndarray) -> tuple[float, float]:
    original_f = original.astype(np.float64)
    forged_f = forged.astype(np.float64)
    mse = float(np.mean((original_f - forged_f) ** 2))
    psnr = 100.0 if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
    clipped = float(np.mean((forged == 0) | (forged == 255)))
    return psnr, clipped


def linearized_attack_terms(
    image: np.ndarray,
    host_residual: np.ndarray,
    attacker_fingerprint: np.ndarray,
    verifier_fingerprint: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return intercept, gain response, perturbation RMS, clip thresholds.

    The score arm uses the standard first-order PRNU copy-attack model
    W(J_alpha) = W(J) + alpha * J*K_A.  Re-extracting a nonlinear wavelet
    residual for all 88,560 variants would obscure the intended location-family
    test and wastefully repeat the same denoising operation.  A held-out exact
    recomputation audit below measures this approximation's error.
    """

    gray = rgb_gray_raw(image).astype(np.float64)
    verifier_pattern = gray * verifier_fingerprint.astype(np.float64)
    attacker_pattern = gray * attacker_fingerprint.astype(np.float64)
    mask = (gray > 0.05 * 255.0) & (gray < 0.95 * 255.0)
    denominator = float(np.sum(verifier_pattern[mask] ** 2)) + 1e-12
    intercept = float(np.sum(host_residual[mask] * verifier_pattern[mask]) / denominator)
    response = float(np.sum(attacker_pattern[mask] * verifier_pattern[mask]) / denominator)

    perturbation = image.astype(np.float64) * attacker_fingerprint[:, :, None].astype(np.float64)
    rms = float(np.sqrt(np.mean(perturbation**2)))

    # New clipping is monotone over the nonnegative gain range.  Its value at
    # the largest tested gain is therefore a conservative bound for every row;
    # pre-existing 0/255 values are not charged to the attack.
    image_float = image.astype(np.float64)
    k3 = np.broadcast_to(attacker_fingerprint[:, :, None], image.shape).astype(np.float64)
    raw_at_max = image_float * (1.0 + float(GAINS[-1]) * k3)
    newly_clipped = ((image_float < 255.0) & (raw_at_max > 255.0)) | (
        (image_float > 0.0) & (raw_at_max < 0.0)
    )
    max_clipped_fraction = float(np.mean(newly_clipped))
    return intercept, response, rms, max_clipped_fraction


def longest_positive_interval(r: np.ndarray, q: np.ndarray) -> tuple[int, int, float]:
    diff = np.asarray(r) - np.asarray(q)
    best_value = -np.inf
    best = (0, 0)
    for lo in range(len(diff)):
        cumulative = 0.0
        for hi in range(lo, len(diff)):
            cumulative += float(diff[hi])
            if cumulative > best_value + 1e-15:
                best_value = cumulative
                best = (lo, hi)
    return best[0], best[1], float(best_value)


def pmf(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    return counts.astype(float) / counts.sum()


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def mixture_lp(real_pmf: np.ndarray, primitive_pmfs: np.ndarray) -> tuple[np.ndarray, float]:
    # Variables are primitive weights followed by absolute residual slacks.
    bins, primitives = primitive_pmfs.shape
    c = np.r_[np.zeros(primitives), 0.5 * np.ones(bins)]
    a_ub = []
    b_ub = []
    for sign in (-1.0, 1.0):
        for b in range(bins):
            row = np.zeros(primitives + bins)
            row[:primitives] = sign * primitive_pmfs[b]
            row[primitives + b] = -1.0
            a_ub.append(row)
            b_ub.append(sign * real_pmf[b])
    a_eq = np.zeros((1, primitives + bins))
    a_eq[0, :primitives] = 1.0
    solved = linprog(
        c,
        A_ub=np.asarray(a_ub),
        b_ub=np.asarray(b_ub),
        A_eq=a_eq,
        b_eq=np.ones(1),
        bounds=[(0.0, None)] * (primitives + bins),
        method="highs",
    )
    if not solved.success:
        raise RuntimeError(solved.message)
    return solved.x[:primitives], float(solved.fun)


def bootstrap_auc_upper(features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    unique_groups = np.unique(groups)
    folds = min(5, len(unique_groups))
    predictions = np.full(len(labels), np.nan)
    for train, test in GroupKFold(folds).split(features, labels, groups):
        model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
        model.fit(features[train], labels[train])
        predictions[test] = model.predict_proba(features[test])[:, 1]
    raw_observed = roc_auc_score(labels, predictions)
    observed = max(raw_observed, 1.0 - raw_observed)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(1000):
        selected = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in selected])
        if len(np.unique(labels[indices])) == 2:
            raw = roc_auc_score(labels[indices], predictions[indices])
            boot.append(max(raw, 1.0 - raw))
    return float(observed), float(np.quantile(boot, 0.95))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    devices = sorted(manifest["device"].unique())

    verifier: dict[str, np.ndarray] = {}
    attacker: dict[tuple[str, int], np.ndarray] = {}
    split_half_rows: list[dict[str, float | str]] = []
    for device in devices:
        private = manifest[(manifest.device == device) & (manifest.split == "VERIFIER_PRIVATE")].sort_values("rank")
        public = manifest[(manifest.device == device) & (manifest.split == "ATTACKER_PUBLIC")].sort_values("rank")
        first = fingerprint(private.relative_path.iloc[:10].tolist())
        second = fingerprint(private.relative_path.iloc[10:20].tolist())
        verifier[device] = fingerprint(private.relative_path.tolist())
        split_half_rows.append({"device": device, "split_half_correlation": correlation(first, second)})
        for budget in ATTACKER_BUDGETS:
            attacker[(device, budget)] = fingerprint(public.relative_path.iloc[:budget].tolist())

    # Standard Wiener processing already removes most shared chart structure;
    # validate that same-device halves dominate all wrong-camera pairs.
    wrong = []
    for i, left in enumerate(devices):
        for right in devices[i + 1 :]:
            wrong.append(correlation(verifier[left], verifier[right]))
    split_half = pd.DataFrame(split_half_rows)
    split_half["wrong_camera_median"] = float(np.median(wrong))
    split_half["wrong_camera_max"] = float(np.max(wrong))
    split_half.to_csv(RESULTS / "split_half_validation.csv", index=False)

    # Build or reuse image/residual cache.  Each physical image is extracted once.
    cache_signature = sha256_file(MANIFEST_PATH)
    if CACHE.exists():
        cached = np.load(CACHE, allow_pickle=True)
        if str(cached["signature"].item()) != cache_signature:
            CACHE.unlink()
    if not CACHE.exists():
        paths = manifest.relative_path.tolist()
        images = np.empty((len(paths), CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        residuals = np.empty((len(paths), CROP_SIZE, CROP_SIZE), dtype=np.float32)
        for index, path in enumerate(paths):
            image = load_crop(path)
            images[index] = image
            residuals[index] = residual(image)
            if (index + 1) % 50 == 0:
                print(f"residual cache {index + 1}/{len(paths)}", flush=True)
        np.savez_compressed(CACHE, signature=cache_signature, paths=np.asarray(paths), images=images, residuals=residuals)
    cached = np.load(CACHE, allow_pickle=True)
    path_index = {str(path): index for index, path in enumerate(cached["paths"])}
    images = cached["images"]
    residuals = cached["residuals"]

    def cached_score(relative_path: str, target: str) -> float:
        index = path_index[relative_path]
        gray = prnu.rgb2gray(images[index]).astype(np.float64)
        pattern = gray * verifier[target].astype(np.float64)
        mask = (gray > 0.05 * 255.0) & (gray < 0.95 * 255.0)
        return float(np.sum(residuals[index][mask] * pattern[mask]) / (np.sum(pattern[mask] ** 2) + 1e-12))

    real_rows: list[dict[str, object]] = []
    for target in devices:
        for split in ("REAL_PILOT", "REAL_CAL", "REAL_TEST"):
            subset = manifest[(manifest.device == target) & (manifest.split == split)]
            for path in subset.relative_path:
                real_rows.append(
                    {
                        "target": target,
                        "split": split,
                        "path": path,
                        "score": cached_score(path, target),
                    }
                )
    real_scores = pd.DataFrame(real_rows)

    # As prescribed in the calibration stage, estimate a per-device real center
    # and robust scale from REAL_CAL only.  This prevents between-device score
    # units from masquerading as within-device dispersion.
    normalizer_rows = []
    normalizers: dict[str, tuple[float, float]] = {}
    for target in devices:
        values = real_scores[(real_scores.target == target) & (real_scores.split == "REAL_CAL")].score.to_numpy()
        center = float(np.median(values))
        scale = float(1.4826 * np.median(np.abs(values - center)))
        scale = max(scale, 1e-6)
        normalizers[target] = (center, scale)
        normalizer_rows.append({"target": target, "calibration_center": center, "calibration_scale": scale})
    pd.DataFrame(normalizer_rows).to_csv(RESULTS / "device_normalizers.csv", index=False)
    real_scores["z"] = real_scores.apply(
        lambda row: (row.score - normalizers[row.target][0]) / normalizers[row.target][1], axis=1
    )
    real_scores.to_csv(RESULTS / "real_scores.csv", index=False)

    spoof_rows: list[dict[str, object]] = []
    for target in devices:
        for donor in devices:
            if donor == target:
                continue
            for split in ("HOST_PILOT", "HOST_CAL", "HOST_TEST"):
                subset = manifest[(manifest.device == donor) & (manifest.split == split)]
                for path in subset.relative_path:
                    cache_index = path_index[path]
                    original = images[cache_index]
                    for budget in ATTACKER_BUDGETS:
                        intercept, response, perturbation_rms, max_clipped_fraction = linearized_attack_terms(
                            original,
                            residuals[cache_index],
                            attacker[(target, budget)],
                            verifier[target],
                        )
                        for alpha in GAINS:
                            value = intercept + float(alpha) * response
                            psnr = (
                                100.0
                                if alpha == 0 or perturbation_rms == 0
                                else 20.0 * math.log10(255.0 / (float(alpha) * perturbation_rms))
                            )
                            clipped = 0.0 if alpha == 0 else max_clipped_fraction
                            spoof_rows.append(
                                {
                                    "target": target,
                                    "donor": donor,
                                    "host_path": path,
                                    "split": split,
                                    "budget": budget,
                                    "alpha": float(alpha),
                                    "score": value,
                                    "z": (value - normalizers[target][0]) / normalizers[target][1],
                                    "psnr": psnr,
                                    "clipped_fraction": clipped,
                                }
                            )
    spoofs = pd.DataFrame(spoof_rows)
    spoofs.to_csv(RESULTS / "spoof_scores.csv", index=False)

    # Exact wavelet-residual audit of the first-order sweep approximation on a
    # deterministic held-out subset spanning cameras, budgets, and gains.
    audit_rows = []
    audit_gains = tuple(float(value) for value in GAINS[[0, 10, 20, 30, 40]])
    for target_index, target in enumerate(devices):
        donor = devices[(target_index + 1) % len(devices)]
        rows = manifest[(manifest.device == donor) & (manifest.split == "HOST_PILOT")].sort_values("rank").iloc[:1]
        for path in rows.relative_path:
            original = images[path_index[path]]
            for budget in ATTACKER_BUDGETS:
                for alpha in audit_gains:
                    predicted = spoofs[
                        (spoofs.target == target)
                        & (spoofs.donor == donor)
                        & (spoofs.host_path == path)
                        & (spoofs.split == "HOST_PILOT")
                        & (spoofs.budget == budget)
                        & (spoofs.alpha == alpha)
                    ].score.iloc[0]
                    exact = score(attack(original, attacker[(target, budget)], alpha), verifier[target])
                    audit_rows.append(
                        {
                            "target": target,
                            "donor": donor,
                            "host_path": path,
                            "budget": budget,
                            "alpha": alpha,
                            "predicted_score": predicted,
                            "exact_score": exact,
                            "error": predicted - exact,
                        }
                    )
    linearization_audit = pd.DataFrame(audit_rows)
    linearization_audit.to_csv(RESULTS / "linearization_audit.csv", index=False)

    # Pilot-only bins.  Fifteen bins are used instead of the planned 51 because
    # the resource-bounded pilot has only 60 real calibration/test scores.
    pilot_z = real_scores[real_scores.split == "REAL_PILOT"].z.to_numpy()
    inner = np.unique(np.quantile(pilot_z, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    edges = np.r_[-np.inf, inner, np.inf]

    cal_real = real_scores[real_scores.split == "REAL_CAL"].z.to_numpy()
    test_real = real_scores[real_scores.split == "REAL_TEST"].z.to_numpy()
    r_cal = pmf(cal_real, edges)
    r_test = pmf(test_real, edges)

    primitive_rows = []
    for budget in ATTACKER_BUDGETS:
        for alpha in GAINS:
            cal = spoofs[(spoofs.split == "HOST_CAL") & (spoofs.budget == budget) & (spoofs.alpha == alpha)]
            test = spoofs[(spoofs.split == "HOST_TEST") & (spoofs.budget == budget) & (spoofs.alpha == alpha)]
            q_cal = pmf(cal.z.to_numpy(), edges)
            q_test = pmf(test.z.to_numpy(), edges)
            primitive_rows.append(
                {
                    "budget": budget,
                    "alpha": float(alpha),
                    "cal_tv": tv(r_cal, q_cal),
                    "cal_pmf": q_cal,
                    "test_pmf": q_test,
                    "test_mean": float(test.z.mean()),
                    "test_scale": float(1.4826 * np.median(np.abs(test.z - np.median(test.z)))),
                    "min_psnr": float(test.psnr.min()),
                    "max_clipped_fraction": float(test.clipped_fraction.max()),
                }
            )
    primitives = pd.DataFrame(primitive_rows)
    best_index = int(primitives.cal_tv.argmin())
    best = primitives.iloc[best_index]
    lo, hi, cal_interval = longest_positive_interval(r_cal, best.cal_pmf)

    # Freeze gain/library choice, interval, and calibration-fitted LP weights.
    cal_matrix = np.column_stack(primitives.cal_pmf.tolist())
    test_matrix = np.column_stack(primitives.test_pmf.tolist())
    weights, cal_lp_tv = mixture_lp(r_cal, cal_matrix)
    test_mixture = test_matrix @ weights
    test_lp_tv = tv(r_test, test_mixture)

    q_star = np.asarray(best.test_pmf)
    d_star = tv(r_test, q_star)
    d_interval = float(r_test[lo : hi + 1].sum() - q_star[lo : hi + 1].sum())
    epsilon_int = d_star - d_interval
    window_probabilities = test_matrix[lo : hi + 1].sum(axis=0)
    epsilon_b = float(np.max(window_probabilities) - window_probabilities[best_index])
    certificate_error = epsilon_int + epsilon_b
    certified_lower = d_star - certificate_error
    mixture_improvement = d_star - test_lp_tv
    positive_mixture_improvement = max(0.0, mixture_improvement)

    best_budget, best_alpha = int(best.budget), float(best.alpha)
    real_scale = float(1.4826 * np.median(np.abs(test_real - np.median(test_real))))
    mean_gap = float(abs(best.test_mean - test_real.mean()) / real_scale) if real_scale else float("inf")
    best_test_rows = spoofs[
        (spoofs.split == "HOST_TEST") & (spoofs.budget == best_budget) & (spoofs.alpha == best_alpha)
    ]
    device_diagnostics = []
    for target in devices:
        r_values = real_scores[(real_scores.target == target) & (real_scores.split == "REAL_TEST")].z.to_numpy()
        q_values = best_test_rows[best_test_rows.target == target].z.to_numpy()
        r_center = float(np.median(r_values))
        q_center = float(np.median(q_values))
        r_scale = float(1.4826 * np.median(np.abs(r_values - r_center)))
        q_scale = float(1.4826 * np.median(np.abs(q_values - q_center)))
        device_diagnostics.append(
            {
                "target": target,
                "real_center": r_center,
                "spoof_center": q_center,
                "real_scale": r_scale,
                "spoof_scale": q_scale,
                "scale_ratio": q_scale / max(r_scale, 1e-12),
            }
        )
    device_diagnostics = pd.DataFrame(device_diagnostics)
    device_diagnostics.to_csv(RESULTS / "device_diagnostics.csv", index=False)
    scale_ratio = float(device_diagnostics.scale_ratio.median())
    scale_ratio_fraction_gt_one = float(np.mean(device_diagnostics.scale_ratio > 1.0))

    # Low-frequency/encoding leakage audit on the best primitive versus real.
    # Features are deliberately nuisance-only: 8x8 pooled RGB, luminance mean/
    # std, clipping rate, and in-memory encoded length.
    leak_features = []
    leak_labels = []
    leak_groups = []
    for _, row in manifest[manifest.split == "REAL_TEST"].iterrows():
        image = images[path_index[row.relative_path]]
        pooled = image.reshape(8, CROP_SIZE // 8, 8, CROP_SIZE // 8, 3).mean((1, 3)).ravel() / 255.0
        gray = rgb_gray_unit(image)
        leak_features.append(np.r_[pooled, gray.mean(), gray.std(), np.mean((image == 0) | (image == 255))])
        leak_labels.append(0)
        leak_groups.append(str(row.relative_path))
    best_test = spoofs[(spoofs.split == "HOST_TEST") & (spoofs.budget == best_budget) & (spoofs.alpha == best_alpha)]
    for _, row in best_test.iterrows():
        original = images[path_index[row.host_path]]
        forged = attack(original, attacker[(row.target, best_budget)], best_alpha)
        pooled = forged.reshape(8, CROP_SIZE // 8, 8, CROP_SIZE // 8, 3).mean((1, 3)).ravel() / 255.0
        gray = rgb_gray_unit(forged)
        leak_features.append(np.r_[pooled, gray.mean(), gray.std(), np.mean((forged == 0) | (forged == 255))])
        leak_labels.append(1)
        leak_groups.append(str(row.host_path))
    leakage_auc, leakage_auc_u95 = bootstrap_auc_upper(
        np.asarray(leak_features), np.asarray(leak_labels), np.asarray(leak_groups)
    )

    # Common-origin add-on: same-device residual pairs versus cross-device
    # product-null pairs, using test images only and no target fingerprint.
    residual_map: dict[str, list[np.ndarray]] = {}
    for device in devices:
        rows = manifest[(manifest.device == device) & (manifest.split == "REAL_TEST")]
        residual_map[device] = [residuals[path_index[path]] for path in rows.relative_path]
    same_corr = []
    null_corr = []
    for i, device in enumerate(devices):
        vectors = residual_map[device]
        for left in range(len(vectors)):
            for right in range(left + 1, len(vectors)):
                same_corr.append(correlation(vectors[left], vectors[right]))
        other = devices[(i + 1) % len(devices)]
        for left, right in zip(vectors, residual_map[other], strict=True):
            null_corr.append(correlation(left, right))
    pair_auc = roc_auc_score(
        np.r_[np.ones(len(same_corr)), np.zeros(len(null_corr))],
        np.r_[same_corr, null_corr],
    )
    pd.DataFrame(
        {
            "kind": ["same_device"] * len(same_corr) + ["product_null"] * len(null_corr),
            "correlation": same_corr + null_corr,
        }
    ).to_csv(RESULTS / "pair_correlations.csv", index=False)

    # Wrong-target and sign-reversal controls at the frozen gain.
    control_rows = []
    for target_index, target in enumerate(devices):
        wrong_target = devices[(target_index + 1) % len(devices)]
        hosts = manifest[(manifest.device == wrong_target) & (manifest.split == "HOST_TEST")]
        for path in hosts.relative_path:
            original = images[path_index[path]]
            for name, fp, alpha in (
                ("best", attacker[(target, best_budget)], best_alpha),
                ("wrong_target", attacker[(wrong_target, best_budget)], best_alpha),
                ("sign_reversal", attacker[(target, best_budget)], -best_alpha),
            ):
                forged = attack(original, fp, alpha)
                control_rows.append(
                    {
                        "target": target,
                        "control": name,
                        "z": (score(forged, verifier[target]) - normalizers[target][0]) / normalizers[target][1],
                    }
                )
    controls = pd.DataFrame(control_rows)
    controls.to_csv(RESULTS / "controls.csv", index=False)

    summary = {
        "scope": "resource-bounded ten-camera CHI ISO pilot; not the preregistered 20-camera confirmation",
        "seed": SEED,
        "devices": devices,
        "image_count": int(len(manifest)),
        "crop": [CROP_SIZE, CROP_SIZE],
        "bins": int(len(edges) - 1),
        "primitive_count": int(len(primitives)),
        "best_budget": best_budget,
        "best_alpha": best_alpha,
        "witness_bins_zero_based": [int(lo), int(hi)],
        "calibration_tv": float(best.cal_tv),
        "calibration_interval_gap": float(cal_interval),
        "test_d_star": d_star,
        "test_d_interval": d_interval,
        "epsilon_interval": epsilon_int,
        "epsilon_B": epsilon_b,
        "certificate_error": certificate_error,
        "certified_mixture_tv_lower_bound": certified_lower,
        "calibration_lp_tv": cal_lp_tv,
        "test_frozen_lp_tv": test_lp_tv,
        "test_frozen_lp_improvement": mixture_improvement,
        "test_frozen_lp_positive_improvement": positive_mixture_improvement,
        "test_real_robust_scale": real_scale,
        "test_best_spoof_robust_scale": float(best.test_scale),
        "median_device_scale_ratio": scale_ratio,
        "fraction_devices_scale_ratio_gt_one": scale_ratio_fraction_gt_one,
        "mean_gap_in_real_scales": mean_gap,
        "min_test_psnr_db": float(best.min_psnr),
        "max_test_clipped_fraction": float(best.max_clipped_fraction),
        "leakage_auc": leakage_auc,
        "leakage_auc_u95": leakage_auc_u95,
        "same_device_pair_correlation_median": float(np.median(same_corr)),
        "product_null_pair_correlation_median": float(np.median(null_corr)),
        "same_vs_product_pair_auc": float(pair_auc),
        "linearization_exact_correlation": float(
            np.corrcoef(linearization_audit.predicted_score, linearization_audit.exact_score)[0, 1]
        ),
        "linearization_rmse": float(np.sqrt(np.mean(linearization_audit.error**2))),
        "linearization_max_abs_error": float(np.max(np.abs(linearization_audit.error))),
        "split_half_correlation_median": float(split_half.split_half_correlation.median()),
        "wrong_camera_correlation_max": float(np.max(wrong)),
        "gates": {
            "split_half_valid": bool(split_half.split_half_correlation.min() > np.max(wrong)),
            "linearization_correlation_0p99": bool(
                np.corrcoef(linearization_audit.predicted_score, linearization_audit.exact_score)[0, 1] >= 0.99
            ),
            "quality_psnr_50": bool(best.min_psnr >= 50.0),
            "quality_clipping_0p001": bool(best.max_clipped_fraction <= 0.001),
            "leakage_u95_le_0p55": bool(leakage_auc_u95 <= 0.55),
            "mean_match_0p1_scale": bool(mean_gap <= 0.1),
            "underdispersion_ratio_1p10_and_75pct": bool(
                scale_ratio > 1.10 and scale_ratio_fraction_gt_one >= 0.75
            ),
            "interval_error_0p01": bool(epsilon_int <= 0.01),
            "certificate_error_0p01": bool(certificate_error <= 0.01),
            "mixture_improvement_0p005": bool(positive_mixture_improvement < 0.005),
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "hashes": {
            "manifest_sha256": sha256_file(MANIFEST_PATH),
            "script_sha256": sha256_file(Path(__file__)),
        },
    }

    primitives.drop(columns=["cal_pmf", "test_pmf"]).to_csv(RESULTS / "primitive_summary.csv", index=False)
    pd.DataFrame(
        {
            "primitive_index": np.arange(len(primitives)),
            "budget": primitives.budget,
            "alpha": primitives.alpha,
            "lp_weight": weights,
            "test_window_probability": window_probabilities,
        }
    ).to_csv(RESULTS / "mixture_weights.csv", index=False)
    np.savez(
        RESULTS / "certificate_arrays.npz",
        edges=edges,
        r_cal=r_cal,
        r_test=r_test,
        q_star=q_star,
        test_mixture=test_mixture,
        test_matrix=test_matrix,
        weights=weights,
    )
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del images, residuals, cached
    gc.collect()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
