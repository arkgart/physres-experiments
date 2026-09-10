#!/usr/bin/env python3
"""Leakage-safe PRNU attribution tests with heat-inspired spectral matching.

This extension is intentionally separate from the earlier PHYSRES-1 and
PHYSRES-2 artifacts.  It reuses their immutable CHI ISO image/residual cache,
fits every non-baseline spectral choice on REAL_CAL images from other physical
cameras, and evaluates once on REAL_TEST images from held-out cameras.

The "heat" methods below are engineering transfers of the supplied backward-
heat paper's stability principle.  They are not claimed to be its Bernstein
sampling inverse: camera processing and JPEG are not that operator.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.special import gammaln
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path("/Users/rick/Downloads/physres3_prnu_heat_transfer")
OLD_ROOT = Path("/Users/rick/Downloads/physres1_pilot")
MANIFEST_PATH = OLD_ROOT / "data" / "chi_iso_subset_manifest.csv"
CACHE_PATH = OLD_ROOT / "results" / "feature_cache.npz"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "figures"
SEED = 20260813
N_BANDS = 20
HOLDOUT_FOLDS = (tuple(f"IC_{n}" for n in range(190, 195)), tuple(f"IC_{n}" for n in range(195, 200)))


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_prnu_import() -> None:
    for path in (OLD_ROOT / "vendor" / "prnu-python", OLD_ROOT / "vendor" / "python"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


_ensure_prnu_import()
import prnu  # noqa: E402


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


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float64).ravel()
    bv = np.asarray(b, dtype=np.float64).ravel()
    av -= av.mean()
    bv -= bv.mean()
    denominator = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / denominator) if denominator > 0 else 0.0


def jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=int(quality), optimize=False)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"), dtype=np.uint8)


def degrade(image: np.ndarray, condition: str) -> np.ndarray:
    if condition == "clean":
        return image.copy()
    if condition.startswith("jpeg"):
        return jpeg_roundtrip(image, int(condition[4:]))
    if condition.startswith("resize"):
        scale = float(condition[6:])
        pil = Image.fromarray(image)
        small = pil.resize((round(image.shape[1] * scale), round(image.shape[0] * scale)), Image.Resampling.LANCZOS)
        return np.asarray(small.resize((image.shape[1], image.shape[0]), Image.Resampling.LANCZOS), dtype=np.uint8)
    if condition == "severe":
        blurred = gaussian_filter(image.astype(np.float32), sigma=(1.2, 1.2, 0.0))
        blurred = np.uint8(np.clip(np.rint(blurred), 0, 255))
        pil = Image.fromarray(blurred)
        small = pil.resize((128, 128), Image.Resampling.LANCZOS)
        restored = np.asarray(
            small.resize((image.shape[1], image.shape[0]), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        return jpeg_roundtrip(restored, 10)
    raise ValueError(f"unknown condition: {condition}")


def band_features(
    residual: np.ndarray,
    intensity: np.ndarray,
    fingerprint: np.ndarray,
    band_index: np.ndarray,
    n_bands: int = N_BANDS,
) -> np.ndarray:
    observed = np.fft.fft2(residual).ravel()
    expected = np.fft.fft2(intensity * fingerprint).ravel()
    index = band_index.ravel()
    cross = np.bincount(index, np.real(observed * np.conj(expected)), minlength=n_bands)
    observed_energy = np.bincount(index, np.abs(observed) ** 2, minlength=n_bands)
    expected_energy = np.bincount(index, np.abs(expected) ** 2, minlength=n_bands)
    return cross / np.sqrt(observed_energy * expected_energy + 1e-20)


def gaussian_heat_log_symbol(radius: np.ndarray, tau: float) -> np.ndarray:
    return -float(tau) * radius**2


def bernstein_g_log_symbol(radius: np.ndarray, n_eff: float) -> np.ndarray:
    y = np.clip(radius, 0.0, 1.0 - 1e-9)
    g = y + (1.0 - y) * np.log1p(-y)
    return -float(n_eff) * g


def bernoulli_log_symbol(radius: np.ndarray, n_eff: float, order: int) -> np.ndarray:
    """Phenomenological paper-symbol candidate on a fixed radial grid."""

    y = np.clip(radius, 0.0, 1.0 - 1e-9)
    n_minus_m = n_eff * (1.0 - y)
    value = bernstein_g_log_symbol(y, n_eff)
    if order >= 2:
        value += (1.0 / 12.0) * (1.0 / n_eff - 1.0 / n_minus_m)
    if order >= 4:
        value -= (1.0 / 360.0) * (n_eff ** -3 - n_minus_m ** -3)
    return value


def exact_pochhammer_log_symbol(radius: np.ndarray, n_eff: float) -> np.ndarray:
    y = np.clip(radius, 0.0, 1.0 - 1e-9)
    m = n_eff * y
    return (
        gammaln(n_eff + 1.0)
        - gammaln(n_eff - m + 1.0)
        - m * np.log(n_eff)
        + 0.5 * np.log1p(-y)
    )


def model_log_curve(model: str, radius: np.ndarray, parameter: float) -> np.ndarray:
    if model == "gaussian":
        return gaussian_heat_log_symbol(radius, parameter)
    if model == "g_core":
        return bernstein_g_log_symbol(radius, parameter)
    if model == "g_b2":
        return bernoulli_log_symbol(radius, parameter, order=2)
    if model == "g_b2_b4":
        return bernoulli_log_symbol(radius, parameter, order=4)
    if model == "exact_pochhammer":
        return exact_pochhammer_log_symbol(radius, parameter)
    raise ValueError(model)


def fit_symbol_model(
    positive: np.ndarray,
    negative: np.ndarray,
    radius: np.ndarray,
    model: str,
) -> tuple[np.ndarray, float, float]:
    """Fit a nonnegative radial score curve using calibration devices only."""

    pooled_var = 0.5 * (positive.var(axis=0) + negative.var(axis=0)) + 1e-8
    effect = (positive.mean(axis=0) - negative.mean(axis=0)) / np.sqrt(pooled_var)
    target = np.clip(effect, 0.0, None)
    target = target / (target.max() + 1e-12)
    if model == "gaussian":
        grid = np.geomspace(0.01, 300.0, 500)
    else:
        grid = np.geomspace(max(N_BANDS + 1.0, 21.0), 5000.0, 500)
    best = (float("inf"), float(grid[0]), np.ones_like(radius))
    for parameter in grid:
        curve = np.exp(model_log_curve(model, radius, float(parameter)))
        curve /= curve.max() + 1e-12
        intercept = float(np.mean(target - curve))
        mse = float(np.mean((target - (curve + intercept)) ** 2))
        if mse < best[0]:
            best = (mse, float(parameter), curve)
    score_weight = np.maximum(effect, 0.0) * best[2]
    return score_weight, best[1], best[0]


def fit_empirical_cutoff(positive: np.ndarray, negative: np.ndarray) -> tuple[np.ndarray, int]:
    pooled_var = 0.5 * (positive.var(axis=0) + negative.var(axis=0)) + 1e-8
    effect = (positive.mean(axis=0) - negative.mean(axis=0)) / np.sqrt(pooled_var)
    best_auc = -np.inf
    best_m = 1
    for m in range(1, positive.shape[1] + 1):
        weight = np.maximum(effect[:m], 0.0) / np.sqrt(pooled_var[:m])
        scores = np.r_[positive[:, :m] @ weight, negative[:, :m] @ weight]
        labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
        auc = roc_auc_score(labels, scores)
        if auc > best_auc + 1e-12:
            best_auc, best_m = float(auc), m
    result = np.zeros(positive.shape[1], dtype=float)
    result[:best_m] = np.maximum(effect[:best_m], 0.0) / np.sqrt(pooled_var[:best_m])
    return result, best_m


def fit_unregularized_inverse(positive: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, float]:
    attenuation = np.clip(np.abs(positive.mean(axis=0)), 1e-4, None)
    inverse = 1.0 / attenuation
    inverse /= np.linalg.norm(inverse) + 1e-12
    return inverse, float(inverse.max() / max(inverse.min(), 1e-12))


def pair_matrix(
    query_rows: pd.DataFrame,
    images: np.ndarray,
    residuals: dict[tuple[str, str], np.ndarray],
    path_index: dict[str, int],
    devices: list[str],
    fingerprints: dict[str, np.ndarray],
    band_index: np.ndarray,
    condition: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    queries: list[str] = []
    targets: list[str] = []
    for _, row in query_rows.iterrows():
        path = str(row.relative_path)
        image = images[path_index[path]] if condition == "clean" else degrade(images[path_index[path]], condition)
        residual = residuals[(path, condition)]
        intensity = prnu.rgb2gray(image).astype(np.float32)
        for target in devices:
            expected = intensity * fingerprints[target]
            features.append(
                np.r_[
                    band_features(residual, intensity, fingerprints[target], band_index),
                    correlation(residual, expected),
                ]
            )
            labels.append(int(target == row.device))
            queries.append(path)
            targets.append(target)
    return np.asarray(features), np.asarray(labels), np.asarray(queries), np.asarray(targets)


def reciprocal_rank(labels: np.ndarray, scores: np.ndarray, queries: np.ndarray) -> tuple[float, float, np.ndarray]:
    ranks = []
    for query in np.unique(queries):
        mask = queries == query
        order = np.argsort(scores[mask], kind="mergesort")[::-1]
        true_position = int(np.flatnonzero(labels[mask][order] == 1)[0]) + 1
        ranks.append(true_position)
    ranks = np.asarray(ranks, dtype=int)
    return float(np.mean(ranks == 1)), float(np.mean(1.0 / ranks)), ranks


def verification_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    auc = float(roc_auc_score(labels, scores))
    fpr, tpr, thresholds = roc_curve(labels, scores)
    index = int(np.argmin(np.abs(fpr - (1.0 - tpr))))
    return {"pair_auc": auc, "eer": float(0.5 * (fpr[index] + 1.0 - tpr[index])), "eer_threshold": float(thresholds[index])}


def bootstrap_rank1_delta(
    baseline_ranks: np.ndarray,
    candidate_ranks: np.ndarray,
    repetitions: int = 4000,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    n = len(baseline_ranks)
    draws = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        selected = rng.integers(0, n, n)
        draws[i] = np.mean(candidate_ranks[selected] == 1) - np.mean(baseline_ranks[selected] == 1)
    return float(draws.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main(quick: bool = False) -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    cache = np.load(CACHE_PATH, allow_pickle=True)
    images = cache["images"]
    base_residuals = cache["residuals"]
    paths = [str(value) for value in cache["paths"]]
    path_index = {path: i for i, path in enumerate(paths)}
    devices = sorted(manifest.device.unique())
    band_index, radius = radial_index(images.shape[1:3])

    fingerprints: dict[str, np.ndarray] = {}
    for device in devices:
        rows = manifest[(manifest.device == device) & (manifest.split == "VERIFIER_PRIVATE")]
        chosen = [path_index[str(path)] for path in rows.relative_path]
        fingerprints[device] = standard_fingerprint(images[chosen], base_residuals[chosen])

    conditions = ["clean", "jpeg70", "jpeg30", "resize0.6", "severe"]
    if quick:
        conditions = ["clean", "severe"]
    relevant = manifest[manifest.split.isin(["REAL_CAL", "REAL_TEST"])]
    residuals: dict[tuple[str, str], np.ndarray] = {}
    for count, (_, row) in enumerate(relevant.iterrows(), start=1):
        path = str(row.relative_path)
        residuals[(path, "clean")] = base_residuals[path_index[path]]
        for condition in conditions:
            if condition == "clean":
                continue
            residuals[(path, condition)] = prnu.extract_single(degrade(images[path_index[path]], condition), levels=4, sigma=5)
        if count % 40 == 0 or count == len(relevant):
            print(f"query residuals: {count}/{len(relevant)}", flush=True)

    rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    for condition in conditions:
        for fold_index, evaluation_devices_tuple in enumerate(HOLDOUT_FOLDS):
            evaluation_devices = list(evaluation_devices_tuple)
            calibration_devices = [device for device in devices if device not in evaluation_devices]
            cal_rows = manifest[(manifest.split == "REAL_CAL") & manifest.device.isin(calibration_devices)]
            test_rows = manifest[(manifest.split == "REAL_TEST") & manifest.device.isin(evaluation_devices)]
            # Strict sensor holdout: neither held-out queries nor their gallery
            # fingerprints contribute pair scores to transfer-weight fitting.
            cal_x, cal_y, _, _ = pair_matrix(
                cal_rows,
                images,
                residuals,
                path_index,
                calibration_devices,
                fingerprints,
                band_index,
                condition,
            )
            test_x, test_y, test_query, test_target = pair_matrix(
                test_rows, images, residuals, path_index, devices, fingerprints, band_index, condition
            )
            positive = cal_x[cal_y == 1, :N_BANDS]
            negative = cal_x[cal_y == 0, :N_BANDS]
            methods: dict[str, tuple[np.ndarray, dict[str, float]]] = {
                "classic_ncc": (np.r_[np.zeros(N_BANDS), 1.0], {}),
                "baseline_band_sum": (np.r_[np.ones(N_BANDS), 0.0], {}),
            }
            cutoff_weight, cutoff = fit_empirical_cutoff(positive, negative)
            methods["empirical_condition_cutoff"] = (
                np.r_[cutoff_weight, 0.0],
                {"cutoff_bands": float(cutoff)},
            )
            for model in ("gaussian", "g_core", "g_b2", "g_b2_b4", "exact_pochhammer"):
                weight, parameter, fit_mse = fit_symbol_model(positive, negative, radius, model)
                methods[model] = (
                    np.r_[weight, 0.0],
                    {"parameter": parameter, "fit_mse": fit_mse},
                )
            inverse_weight, inverse_condition = fit_unregularized_inverse(positive, radius)
            methods["unregularized_inverse"] = (
                np.r_[inverse_weight, 0.0],
                {"inverse_condition_proxy": inverse_condition},
            )

            # Flexible upper comparator, fitted only on held-out-camera-free calibration data.
            flexible = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=SEED),
            )
            flexible.fit(cal_x, cal_y)

            for method, (weight, fit_info) in methods.items():
                scores = test_x @ weight
                rank1, mrr, ranks = reciprocal_rank(test_y, scores, test_query)
                metrics = verification_metrics(test_y, scores)
                record = {
                    "condition": condition,
                    "fold": fold_index,
                    "method": method,
                    "rank1": rank1,
                    "mrr": mrr,
                    **metrics,
                    **fit_info,
                }
                rows.append(record)
                fit_rows.append({"condition": condition, "fold": fold_index, "method": method, **fit_info})
                for query, target, label, score in zip(test_query, test_target, test_y, scores, strict=True):
                    prediction_rows.append(
                        {"condition": condition, "fold": fold_index, "method": method, "query": query, "target": target, "label": int(label), "score": float(score)}
                    )
            flexible_scores = flexible.predict_proba(test_x)[:, 1]
            rank1, mrr, ranks = reciprocal_rank(test_y, flexible_scores, test_query)
            rows.append(
                {"condition": condition, "fold": fold_index, "method": "flexible_band_logit", "rank1": rank1, "mrr": mrr, **verification_metrics(test_y, flexible_scores)}
            )
            for query, target, label, score in zip(test_query, test_target, test_y, flexible_scores, strict=True):
                prediction_rows.append(
                    {"condition": condition, "fold": fold_index, "method": "flexible_band_logit", "query": query, "target": target, "label": int(label), "score": float(score)}
                )
            print(f"evaluated {condition}, camera fold {fold_index + 1}/2", flush=True)

    fold_results = pd.DataFrame(rows)
    predictions = pd.DataFrame(prediction_rows)
    summary = (
        fold_results.groupby(["condition", "method"], as_index=False)
        .agg(rank1=("rank1", "mean"), mrr=("mrr", "mean"), pair_auc=("pair_auc", "mean"), eer=("eer", "mean"))
    )

    bootstrap_rows = []
    for condition in conditions:
        subset = predictions[predictions.condition == condition]
        base = subset[subset.method == "classic_ncc"]
        _, _, base_ranks = reciprocal_rank(
            base.label.to_numpy(),
            base.score.to_numpy(),
            (base["fold"].astype(str) + "::" + base["query"]).to_numpy(),
        )
        for method in sorted(subset.method.unique()):
            candidate = subset[subset.method == method]
            _, _, candidate_ranks = reciprocal_rank(
                candidate.label.to_numpy(),
                candidate.score.to_numpy(),
                (candidate["fold"].astype(str) + "::" + candidate["query"]).to_numpy(),
            )
            mean, lo, hi = bootstrap_rank1_delta(base_ranks, candidate_ranks)
            bootstrap_rows.append({"condition": condition, "method": method, "rank1_delta": mean, "rank1_delta_lo95": lo, "rank1_delta_hi95": hi})
    bootstrap = pd.DataFrame(bootstrap_rows)
    summary = summary.merge(bootstrap, on=["condition", "method"], how="left")

    # Coordinate-fixed falsification: roll every fingerprint 37x53 pixels.
    shift_rows = []
    test_rows = manifest[manifest.split == "REAL_TEST"]
    for condition in ("clean", "severe"):
        for shifted in (False, True):
            scores = []
            labels = []
            queries = []
            for _, row in test_rows.iterrows():
                path = str(row.relative_path)
                image = images[path_index[path]] if condition == "clean" else degrade(images[path_index[path]], condition)
                intensity = prnu.rgb2gray(image)
                residual = residuals[(path, condition)]
                for target in devices:
                    fingerprint = fingerprints[target]
                    if shifted:
                        fingerprint = np.roll(fingerprint, (37, 53), axis=(0, 1))
                    scores.append(correlation(residual, intensity * fingerprint))
                    labels.append(int(target == row.device))
                    queries.append(path)
            rank1, mrr, _ = reciprocal_rank(np.asarray(labels), np.asarray(scores), np.asarray(queries))
            shift_rows.append({"condition": condition, "fingerprint": "shifted_37x53" if shifted else "aligned", "rank1": rank1, "mrr": mrr, **verification_metrics(np.asarray(labels), np.asarray(scores))})
    shift_control = pd.DataFrame(shift_rows)

    fold_results.to_csv(ARTIFACTS / "chi_fold_results.csv", index=False)
    predictions.to_csv(ARTIFACTS / "chi_predictions.csv", index=False)
    summary.to_csv(ARTIFACTS / "chi_method_summary.csv", index=False)
    bootstrap.to_csv(ARTIFACTS / "chi_rank1_bootstrap.csv", index=False)
    shift_control.to_csv(ARTIFACTS / "chi_shift_control.csv", index=False)

    # Gate: rank-1 must improve at least 5 points in severe degradation, clean
    # loss <=1 point, and the paired 95% interval must exclude zero.
    severe = summary[summary.condition == "severe"].set_index("method")
    clean = summary[summary.condition == "clean"].set_index("method")
    # The deployable method class is predeclared.  The flexible logit is an
    # upper comparator only and paper-symbol candidates are reported as
    # ablations; selecting the winner after viewing sealed outcomes would be
    # result shopping.
    best_method = "empirical_condition_cutoff"
    best = severe.loc[best_method]
    gates = {
        "severe_rank1_gain_ge_0p05": bool(best.rank1_delta >= 0.05),
        "severe_rank1_delta_ci_excludes_zero": bool(best.rank1_delta_lo95 > 0.0),
        "clean_rank1_loss_le_0p01": bool(
            clean.loc[best_method, "rank1"] >= clean.loc["classic_ncc", "rank1"] - 0.01
        ),
        "aligned_beats_spatial_shift_clean": bool(
            shift_control.query("condition == 'clean' and fingerprint == 'aligned'").rank1.iloc[0]
            > shift_control.query("condition == 'clean' and fingerprint == 'shifted_37x53'").rank1.iloc[0]
        ),
        "unregularized_inverse_not_best": bool(severe.loc["unregularized_inverse", "rank1"] < best.rank1),
    }
    result = {
        "scope": "ten Nikon D90 physical-camera CHI ISO extension; camera-held-out transfer fitting",
        "seed": SEED,
        "best_severe_method": best_method,
        "best_severe_rank1": float(best.rank1),
        "baseline_severe_rank1": float(severe.loc["classic_ncc", "rank1"]),
        "best_severe_rank1_delta": float(best.rank1_delta),
        "best_severe_rank1_delta_ci95": [float(best.rank1_delta_lo95), float(best.rank1_delta_hi95)],
        "best_clean_rank1": float(clean.loc[best_method, "rank1"]),
        "baseline_clean_rank1": float(clean.loc["classic_ncc", "rank1"]),
        "aligned_clean_rank1": float(shift_control.query("condition == 'clean' and fingerprint == 'aligned'").rank1.iloc[0]),
        "shifted_clean_rank1": float(shift_control.query("condition == 'clean' and fingerprint == 'shifted_37x53'").rank1.iloc[0]),
        "gates": gates,
        "decision": "GO" if all(gates.values()) else "NO-GO",
        "limitations": [
            "The supplied backward-heat symbol is not the physical codec forward operator; candidate fits are phenomenological.",
            "This pilot uses ten same-model still-image cameras and deterministic in-memory degradations, not independent video transcodes.",
            "PRNU authenticates the acquisition sensor; it does not by itself establish scene liveness.",
        ],
        "versions": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__},
        "hashes": {"manifest_sha256": sha256_file(MANIFEST_PATH), "script_sha256": sha256_file(Path(__file__))},
        "protocol_audit": {
            "strict_sensor_holdout": True,
            "calibration_pair_gallery": "calibration cameras only",
            "evaluation_gallery": "all ten cameras",
            "declared_primary_extension": "empirical_condition_cutoff",
            "flexible_band_logit_role": "upper comparator only",
        },
    }
    (ARTIFACTS / "chi_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="only clean and severe conditions")
    args = parser.parse_args()
    main(quick=args.quick)
