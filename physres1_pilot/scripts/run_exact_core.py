#!/usr/bin/env python3
"""Exact PHYSRES core arm: M=16 and 41 global gains on sealed CHI splits."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import prnu


ROOT = Path("/Users/rick/Downloads/physres1_pilot")
RESULTS = ROOT / "results"
MANIFEST = ROOT / "data" / "chi_iso_subset_manifest.csv"
CACHE = RESULTS / "feature_cache.npz"
GAINS = np.linspace(0.0, 0.012, 41)
SEED = 20260812

_IMAGES: np.ndarray
_PATH_INDEX: dict[str, int]
_VERIFIER: dict[str, np.ndarray]
_ATTACKER: dict[str, np.ndarray]
_NORMALIZERS: dict[str, tuple[float, float]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def attack(image: np.ndarray, fingerprint: np.ndarray, alpha: float) -> np.ndarray:
    forged = image.astype(np.float32) * (1.0 + alpha * fingerprint[:, :, None])
    return np.rint(np.clip(forged, 0.0, 255.0)).astype(np.uint8)


def score(image: np.ndarray, fingerprint: np.ndarray) -> float:
    gray = prnu.rgb2gray(image).astype(np.float64)
    w = prnu.extract_single(image, levels=4, sigma=5).astype(np.float64)
    pattern = gray * fingerprint.astype(np.float64)
    mask = (gray > 0.05 * 255.0) & (gray < 0.95 * 255.0)
    return float(np.sum(w[mask] * pattern[mask]) / (np.sum(pattern[mask] ** 2) + 1e-12))


def quality(original: np.ndarray, forged: np.ndarray) -> tuple[float, float]:
    difference = original.astype(np.float64) - forged.astype(np.float64)
    mse = float(np.mean(difference**2))
    psnr = 100.0 if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
    original_f = original.astype(np.float64)
    newly_clipped = (
        ((forged == 255) & (original_f < 255.0))
        | ((forged == 0) & (original_f > 0.0))
    )
    return psnr, float(np.mean(newly_clipped))


def worker(task: tuple[str, str, str, str]) -> list[dict[str, object]]:
    target, donor, path, split = task
    original = _IMAGES[_PATH_INDEX[path]]
    output = []
    for alpha in GAINS:
        forged = attack(original, _ATTACKER[target], float(alpha))
        value = score(forged, _VERIFIER[target])
        psnr, clipped = quality(original, forged)
        center, scale = _NORMALIZERS[target]
        output.append(
            {
                "target": target,
                "donor": donor,
                "host_path": path,
                "split": split,
                "alpha": float(alpha),
                "score": value,
                "z": (value - center) / scale,
                "psnr": psnr,
                "newly_clipped_fraction": clipped,
            }
        )
    return output


def pmf(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    return counts.astype(float) / counts.sum()


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def interval_witness(r: np.ndarray, q: np.ndarray) -> tuple[int, int, float]:
    difference = r - q
    best = (-np.inf, 0, 0)
    for lo in range(len(difference)):
        value = 0.0
        for hi in range(lo, len(difference)):
            value += float(difference[hi])
            if value > best[0] + 1e-15:
                best = (value, lo, hi)
    return best[1], best[2], float(best[0])


def mixture_lp(real: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, float]:
    bins, primitives = matrix.shape
    objective = np.r_[np.zeros(primitives), 0.5 * np.ones(bins)]
    a_ub = []
    b_ub = []
    for sign in (-1.0, 1.0):
        for bin_index in range(bins):
            row = np.zeros(primitives + bins)
            row[:primitives] = sign * matrix[bin_index]
            row[primitives + bin_index] = -1.0
            a_ub.append(row)
            b_ub.append(sign * real[bin_index])
    a_eq = np.zeros((1, primitives + bins))
    a_eq[0, :primitives] = 1.0
    solved = linprog(
        objective,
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


def leakage_audit(
    manifest: pd.DataFrame,
    best_alpha: float,
    devices: list[str],
) -> tuple[float, float]:
    features = []
    labels = []
    groups = []
    for _, row in manifest[manifest.split == "REAL_TEST"].iterrows():
        image = _IMAGES[_PATH_INDEX[row.relative_path]]
        pooled = image.reshape(8, 64, 8, 64, 3).mean((1, 3)).ravel() / 255.0
        gray = prnu.rgb2gray(image).astype(np.float64) / 255.0
        features.append(np.r_[pooled, gray.mean(), gray.std(), np.mean((image == 0) | (image == 255))])
        labels.append(0)
        groups.append(str(row.relative_path))
    for target in devices:
        for donor in devices:
            if target == donor:
                continue
            rows = manifest[(manifest.device == donor) & (manifest.split == "HOST_TEST")]
            for path in rows.relative_path:
                forged = attack(_IMAGES[_PATH_INDEX[path]], _ATTACKER[target], best_alpha)
                pooled = forged.reshape(8, 64, 8, 64, 3).mean((1, 3)).ravel() / 255.0
                gray = prnu.rgb2gray(forged).astype(np.float64) / 255.0
                features.append(np.r_[pooled, gray.mean(), gray.std(), np.mean((forged == 0) | (forged == 255))])
                labels.append(1)
                groups.append(str(path))
    features = np.asarray(features)
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    predictions = np.full(len(labels), np.nan)
    for train, test in GroupKFold(5).split(features, labels, groups):
        model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
        model.fit(features[train], labels[train])
        predictions[test] = model.predict_proba(features[test])[:, 1]
    raw = roc_auc_score(labels, predictions)
    observed = max(raw, 1.0 - raw)
    rng = np.random.default_rng(SEED)
    unique = np.unique(groups)
    boot = []
    for _ in range(1000):
        chosen = rng.choice(unique, len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in chosen])
        if len(np.unique(labels[indices])) == 2:
            value = roc_auc_score(labels[indices], predictions[indices])
            boot.append(max(value, 1.0 - value))
    return float(observed), float(np.quantile(boot, 0.95))


def bootstrap_certificate(
    real_scores: pd.DataFrame,
    exact: pd.DataFrame,
    devices: list[str],
    edges: np.ndarray,
    best_alpha: float,
    lo: int,
    hi: int,
    weights: np.ndarray,
    repetitions: int = 2000,
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    records = []
    test = exact[exact.split == "HOST_TEST"].copy()
    real = real_scores[real_scores.split == "REAL_TEST"].copy()
    real_by_target = {target: real[real.target == target].z.to_numpy() for target in devices}
    spoof_by_target = {}
    for target in devices:
        pivot = (
            test[test.target == target]
            .pivot(index=["donor", "host_path"], columns="gain_index", values="z")
            .reindex(columns=np.arange(len(GAINS)))
        )
        if pivot.isna().any().any():
            raise RuntimeError(f"incomplete paired gain matrix for {target}")
        spoof_by_target[target] = pivot.to_numpy()
    for _ in range(repetitions):
        selected_targets = rng.choice(devices, len(devices), replace=True)
        real_draws = []
        spoof_draws = []
        for target in selected_targets:
            r_values = real_by_target[target]
            real_draws.append(rng.choice(r_values, len(r_values), replace=True))
            target_matrix = spoof_by_target[target]
            chosen_hosts = rng.integers(0, len(target_matrix), len(target_matrix))
            spoof_draws.append(target_matrix[chosen_hosts])
        r_pmf = pmf(np.concatenate(real_draws), edges)
        spoof_matrix = np.vstack(spoof_draws)
        matrix = np.column_stack([pmf(spoof_matrix[:, index], edges) for index in range(len(GAINS))])
        best_index = int(np.flatnonzero(np.isclose(GAINS, best_alpha))[0])
        q = matrix[:, best_index]
        d_star = tv(r_pmf, q)
        d_interval = float(r_pmf[lo : hi + 1].sum() - q[lo : hi + 1].sum())
        epsilon_int = d_star - d_interval
        window = matrix[lo : hi + 1].sum(axis=0)
        epsilon_b = float(window.max() - window[best_index])
        frozen_mixture_tv = tv(r_pmf, matrix @ weights)
        records.append(
            {
                "d_star": d_star,
                "epsilon_interval": epsilon_int,
                "epsilon_B": epsilon_b,
                "certificate_error": epsilon_int + epsilon_b,
                "positive_mixture_improvement": max(0.0, d_star - frozen_mixture_tv),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    global _IMAGES, _PATH_INDEX, _VERIFIER, _ATTACKER, _NORMALIZERS
    manifest = pd.read_csv(MANIFEST)
    devices = sorted(manifest.device.unique())
    cache = np.load(CACHE, allow_pickle=True)
    _IMAGES = cache["images"]
    _PATH_INDEX = {str(path): index for index, path in enumerate(cache["paths"])}

    data_root = ROOT / "data" / "chi_iso_subset"

    def load(paths: list[str]) -> list[np.ndarray]:
        from PIL import Image

        return [
            prnu.cut_ctr(np.asarray(Image.open(data_root / path).convert("RGB")), (512, 512, 3)).copy()
            for path in paths
        ]

    _VERIFIER = {}
    _ATTACKER = {}
    for device in devices:
        private = manifest[(manifest.device == device) & (manifest.split == "VERIFIER_PRIVATE")].sort_values("rank")
        public = manifest[(manifest.device == device) & (manifest.split == "ATTACKER_PUBLIC")].sort_values("rank")
        _VERIFIER[device] = prnu.extract_multiple_aligned(load(private.relative_path.tolist()), processes=1, tqdm_str=None)
        _ATTACKER[device] = prnu.extract_multiple_aligned(load(public.relative_path.iloc[:16].tolist()), processes=1, tqdm_str=None)

    normalizers_frame = pd.read_csv(RESULTS / "device_normalizers.csv")
    _NORMALIZERS = {
        row.target: (float(row.calibration_center), float(row.calibration_scale))
        for _, row in normalizers_frame.iterrows()
    }

    tasks = []
    for target in devices:
        for donor in devices:
            if target == donor:
                continue
            for split in ("HOST_CAL", "HOST_TEST"):
                rows = manifest[(manifest.device == donor) & (manifest.split == split)]
                tasks.extend((target, donor, path, split) for path in rows.relative_path)

    exact_path = RESULTS / "exact_core_scores.csv"
    expected_rows = len(tasks) * len(GAINS)
    if exact_path.exists():
        exact = pd.read_csv(exact_path)
        if len(exact) != expected_rows:
            exact_path.unlink()
    if not exact_path.exists():
        rows = []
        context = mp.get_context("fork")
        with context.Pool(processes=4) as pool:
            for index, result in enumerate(pool.imap_unordered(worker, tasks, chunksize=1), start=1):
                rows.extend(result)
                if index % 20 == 0 or index == len(tasks):
                    print(f"exact base images {index}/{len(tasks)}", flush=True)
        exact = pd.DataFrame(rows).sort_values(["target", "donor", "host_path", "alpha"]).reset_index(drop=True)
        exact.to_csv(exact_path, index=False)
    else:
        print(f"reusing {len(exact)} exact forged scores", flush=True)
    exact["gain_index"] = np.rint(exact.alpha / (GAINS[1] - GAINS[0])).astype(int)

    real_scores = pd.read_csv(RESULTS / "real_scores.csv")
    edges = np.load(RESULTS / "certificate_arrays.npz")["edges"]
    r_cal = pmf(real_scores[real_scores.split == "REAL_CAL"].z.to_numpy(), edges)
    r_test = pmf(real_scores[real_scores.split == "REAL_TEST"].z.to_numpy(), edges)

    primitive_rows = []
    for gain_index, alpha in enumerate(GAINS):
        calibration = exact[(exact.split == "HOST_CAL") & (exact.gain_index == gain_index)]
        test = exact[(exact.split == "HOST_TEST") & (exact.gain_index == gain_index)]
        primitive_rows.append(
            {
                "alpha": float(alpha),
                "cal_pmf": pmf(calibration.z.to_numpy(), edges),
                "test_pmf": pmf(test.z.to_numpy(), edges),
                "cal_tv": tv(r_cal, pmf(calibration.z.to_numpy(), edges)),
                "test_mean": float(test.z.mean()),
                "min_psnr": float(test.psnr.min()),
                "max_newly_clipped_fraction": float(test.newly_clipped_fraction.max()),
            }
        )
    primitives = pd.DataFrame(primitive_rows)
    best_index = int(primitives.cal_tv.argmin())
    best = primitives.iloc[best_index]
    best_alpha = float(best.alpha)
    lo, hi, cal_interval = interval_witness(r_cal, np.asarray(best.cal_pmf))
    cal_matrix = np.column_stack(primitives.cal_pmf.tolist())
    test_matrix = np.column_stack(primitives.test_pmf.tolist())
    weights, cal_lp_tv = mixture_lp(r_cal, cal_matrix)

    q = np.asarray(best.test_pmf)
    d_star = tv(r_test, q)
    d_interval = float(r_test[lo : hi + 1].sum() - q[lo : hi + 1].sum())
    epsilon_int = d_star - d_interval
    window = test_matrix[lo : hi + 1].sum(axis=0)
    epsilon_b = float(window.max() - window[best_index])
    certificate_error = epsilon_int + epsilon_b
    test_mixture_tv = tv(r_test, test_matrix @ weights)
    signed_improvement = d_star - test_mixture_tv

    best_test = exact[(exact.split == "HOST_TEST") & (exact.gain_index == best_index)]
    device_rows = []
    for target in devices:
        r_values = real_scores[(real_scores.target == target) & (real_scores.split == "REAL_TEST")].z.to_numpy()
        q_values = best_test[best_test.target == target].z.to_numpy()
        r_scale = float(1.4826 * np.median(np.abs(r_values - np.median(r_values))))
        q_scale = float(1.4826 * np.median(np.abs(q_values - np.median(q_values))))
        device_rows.append(
            {
                "target": target,
                "real_mean": float(r_values.mean()),
                "spoof_mean": float(q_values.mean()),
                "real_scale": r_scale,
                "spoof_scale": q_scale,
                "scale_ratio": q_scale / max(r_scale, 1e-12),
            }
        )
    device_frame = pd.DataFrame(device_rows)
    device_frame.to_csv(RESULTS / "exact_core_device_diagnostics.csv", index=False)
    median_ratio = float(device_frame.scale_ratio.median())
    fraction_ratio_gt_one = float(np.mean(device_frame.scale_ratio > 1.0))
    pooled_real_scale = float(1.4826 * np.median(np.abs(real_scores[real_scores.split == "REAL_TEST"].z - np.median(real_scores[real_scores.split == "REAL_TEST"].z))))
    mean_gap = float(abs(best_test.z.mean() - real_scores[real_scores.split == "REAL_TEST"].z.mean()) / pooled_real_scale)

    leakage_auc, leakage_u95 = leakage_audit(manifest, best_alpha, devices)
    bootstrap = bootstrap_certificate(real_scores, exact, devices, edges, best_alpha, lo, hi, weights)
    bootstrap.to_csv(RESULTS / "exact_core_bootstrap.csv", index=False)

    summary = {
        "scope": "exact ten-camera CHI ISO core pilot, M=16, 41 fixed gains; not a 20-camera confirmation",
        "image_count": int(len(manifest)),
        "test_forged_variant_count": int(len(exact[exact.split == "HOST_TEST"])),
        "best_alpha": best_alpha,
        "witness_bins_zero_based": [int(lo), int(hi)],
        "calibration_tv": float(best.cal_tv),
        "calibration_interval_gap": float(cal_interval),
        "test_d_star": d_star,
        "test_d_interval": d_interval,
        "epsilon_interval": epsilon_int,
        "epsilon_B": epsilon_b,
        "certificate_error": certificate_error,
        "certificate_error_u95_device_bootstrap": float(bootstrap.certificate_error.quantile(0.95)),
        "certified_mixture_tv_lower_bound": max(0.0, d_star - certificate_error),
        "calibration_lp_tv": cal_lp_tv,
        "test_frozen_lp_tv": test_mixture_tv,
        "test_frozen_lp_signed_improvement": signed_improvement,
        "test_frozen_lp_positive_improvement": max(0.0, signed_improvement),
        "positive_improvement_u95_device_bootstrap": float(bootstrap.positive_mixture_improvement.quantile(0.95)),
        "mean_gap_in_real_scales": mean_gap,
        "median_device_scale_ratio": median_ratio,
        "fraction_devices_scale_ratio_gt_one": fraction_ratio_gt_one,
        "min_test_psnr_db": float(best.min_psnr),
        "max_newly_clipped_fraction": float(best.max_newly_clipped_fraction),
        "leakage_discriminability_auc": leakage_auc,
        "leakage_discriminability_auc_u95": leakage_u95,
        "gates": {
            "quality_psnr_50": bool(best.min_psnr >= 50.0),
            "quality_clipping_0p001": bool(best.max_newly_clipped_fraction <= 0.001),
            "leakage_u95_le_0p55": bool(leakage_u95 <= 0.55),
            "mean_match_0p1_scale": bool(mean_gap <= 0.1),
            "underdispersion_ratio_1p10_and_75pct": bool(median_ratio > 1.10 and fraction_ratio_gt_one >= 0.75),
            "interval_error_0p01": bool(epsilon_int <= 0.01),
            "certificate_u95_0p01": bool(bootstrap.certificate_error.quantile(0.95) <= 0.01),
            "mixture_improvement_u95_0p005": bool(bootstrap.positive_mixture_improvement.quantile(0.95) < 0.005),
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "hashes": {
            "manifest_sha256": sha256_file(MANIFEST),
            "script_sha256": sha256_file(Path(__file__)),
        },
    }
    primitives.drop(columns=["cal_pmf", "test_pmf"]).to_csv(RESULTS / "exact_core_primitive_summary.csv", index=False)
    pd.DataFrame({"alpha": GAINS, "lp_weight": weights, "test_window_probability": window}).to_csv(
        RESULTS / "exact_core_mixture_weights.csv", index=False
    )
    np.savez(
        RESULTS / "exact_core_arrays.npz",
        edges=edges,
        r_cal=r_cal,
        r_test=r_test,
        q_star=q,
        test_matrix=test_matrix,
        weights=weights,
    )
    (RESULTS / "exact_core_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
