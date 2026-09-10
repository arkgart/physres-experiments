#!/usr/bin/env python3
"""PHYSRES7: leakage-aware temporal PAD + aggregate PRNU fusion.

This retrospective experiment reuses the 29 native live/physical-replay pairs
that pass PHYSRES3's fixed 320x320 PRNU crop.  Every reported evaluation unit
is a whole clip and every uncertainty resample is one of the 25 declared
recorder components.  Frames are used only inside a clip-level extractor.

The primary fusion is a genuinely nested stack:

* five fixed outer recorder-component folds are used for evaluation;
* the other four folds are cross-fitted to create meta-training predictions;
* the two base models are refit on all four outer-training folds;
* the fusion model never sees a held-out outer-fold label.

The fixed zero-lag NCC arm is retained as a clearly post-hoc candidate.  The
separate-selfie arm is a cross-file sensitivity, not session-disjoint camera
authentication.  No result from this script is a general liveness claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.stats import binomtest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 20260824
DEFAULT_SHUFFLES = 64
DEFAULT_BOOTSTRAPS = 20_000
PAD_C = 0.1
FUSION_C = 0.1
SELFIE_DECLARED_DEVICE_MISMATCH = "U_0001e96803--62429a307e1d23128a3b43cd"

DOWNLOADS = Path("/Users/rick/Downloads")
PAD_ROOT = DOWNLOADS / "physres2_real_pad"
PRNU_ROOT = DOWNLOADS / "physres3_prnu_heat_transfer"
PRNU_ARTIFACTS = PRNU_ROOT / "artifacts" / "video_continuity"
OUTPUT_ROOT = DOWNLOADS / "physres7_temporal_pad_prnu_fusion"

PAD_MANIFEST = PAD_ROOT / "artifacts" / "manifest.csv"
PAD_FEATURES = PAD_ROOT / "artifacts" / "features_v3.npz"
PAD_FEATURE_META = PAD_ROOT / "artifacts" / "feature_cache_meta_v3.json"
PRNU_MANIFEST = PRNU_ARTIFACTS / "manifest.csv"

for module_path in [PAD_ROOT / "src", PRNU_ROOT]:
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

import pad_experiment as pad  # noqa: E402
import video_continuity as vc  # noqa: E402
from temporal_transfer import feature_vector as temporal_prnu_vector  # noqa: E402


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _signed_log(value: float | np.ndarray) -> float | np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    result = np.sign(array) * np.log1p(np.abs(array))
    return float(result) if result.ndim == 0 else result


def build_analysis_manifest() -> pd.DataFrame:
    """Join PHYSRES2 feature rows to PHYSRES3's authoritative fold manifest."""

    p3 = pd.read_csv(PRNU_MANIFEST)
    p3 = p3.loc[p3["eligible"].eq(True)].copy()
    p2 = pd.read_csv(PAD_MANIFEST).reset_index(names="pad_cache_row")
    p2_by_path = p2.set_index("path", drop=False)
    rows: list[dict[str, Any]] = []
    for record in p3.itertuples(index=False):
        for probe, label, path in [
            ("live", 0, record.live_path),
            ("replay", 1, record.replay_path),
        ]:
            if path not in p2_by_path.index:
                raise AssertionError(f"PHYSRES2 cache has no exact path match: {path}")
            match = p2_by_path.loc[path]
            if isinstance(match, pd.DataFrame):
                raise AssertionError(f"Duplicate PHYSRES2 path: {path}")
            if str(match["source_id"]) != record.source_id or int(match["label"]) != label:
                raise AssertionError("Cross-project source/label mapping disagrees")
            rows.append(
                {
                    "source_id": record.source_id,
                    "source_key": record.source_key,
                    "probe": probe,
                    "label": label,
                    "fold": int(record.fold),
                    "recorder_component": record.recorder_component,
                    "recorder_component_size": int(record.recorder_component_size),
                    "clip_id": match["clip_id"],
                    "pad_cache_row": int(match["pad_cache_row"]),
                    "path": path,
                    "live_path": record.live_path,
                    "replay_path": record.replay_path,
                    "live_device_model": record.live_device_model,
                    "replay_recorder_model": record.replay_recorder_model,
                    "replay_playback_model": record.replay_playback_model,
                }
            )
    frame = pd.DataFrame(rows).sort_values(["source_id", "label"]).reset_index(drop=True)
    if len(frame) != 58 or frame["source_id"].nunique() != 29:
        raise AssertionError("Expected 58 clips from 29 eligible source pairs")
    if frame["recorder_component"].nunique() != 25:
        raise AssertionError("Expected 25 recorder components")
    if not frame.groupby("source_id")["label"].agg(lambda x: set(x) == {0, 1}).all():
        raise AssertionError("Every source must contain one live and one replay clip")
    if not frame.groupby("recorder_component")["fold"].nunique().eq(1).all():
        raise AssertionError("A recorder component crosses outer folds")
    expected_fold_sources = {0: 6, 1: 6, 2: 5, 3: 6, 4: 6}
    observed = frame.groupby("fold")["source_id"].nunique().to_dict()
    if observed != expected_fold_sources:
        raise AssertionError(f"Unexpected fixed fold loads: {observed}")
    return frame


def fold_identity_audit() -> pd.DataFrame:
    """Flag role-crossing model strings; these are model labels, not serial IDs."""

    manifest = pd.read_csv(PRNU_MANIFEST)
    manifest = manifest.loc[manifest["eligible"].eq(True)].copy()
    role_columns = [
        "live_device_model",
        "replay_recorder_model",
        "replay_playback_model",
    ]
    records: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        for role in role_columns:
            value = str(getattr(row, role)).strip()
            normalized = re.sub(r"\s+", " ", value.lower())
            if normalized:
                records.append(
                    {
                        "normalized_model": normalized,
                        "declared_model": value,
                        "role": role,
                        "source_id": row.source_id,
                        "fold": int(row.fold),
                    }
                )
    long = pd.DataFrame(records)
    rows = []
    for model, group in long.groupby("normalized_model"):
        if group["role"].nunique() > 1 and group["fold"].nunique() > 1:
            rows.append(
                {
                    "normalized_model": model,
                    "declared_labels": " | ".join(sorted(group["declared_model"].unique())),
                    "roles": " | ".join(sorted(group["role"].unique())),
                    "folds": " | ".join(map(str, sorted(group["fold"].unique()))),
                    "n_sources": int(group["source_id"].nunique()),
                    "source_ids": " | ".join(sorted(group["source_id"].unique())),
                    "interpretation": (
                        "same normalized model label crosses acquisition roles/folds; "
                        "this does not prove the same physical device"
                    ),
                }
            )
    return pd.DataFrame(rows)


def _pad_cache_signature(frame: pd.DataFrame, shuffles: int) -> dict[str, Any]:
    return {
        "schema": 1,
        "feature_protocol": "physres7_identical_frame_pad_shuffle_v1",
        "pad_analysis_sha256": sha256_file(PAD_ROOT / "src" / "pad_experiment.py"),
        "pad_features_sha256": sha256_file(PAD_FEATURES),
        "pad_feature_meta_sha256": sha256_file(PAD_FEATURE_META),
        "prnu_manifest_sha256": sha256_file(PRNU_MANIFEST),
        "shuffles": int(shuffles),
        "seed": SEED,
        "clip_ids": frame["clip_id"].tolist(),
    }


def load_or_build_pad_features(
    frame: pd.DataFrame, *, shuffles: int, force: bool
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load four RGB PAD arms and construct an identical-frame shuffle null."""

    cache_path = OUTPUT_ROOT / "pad_feature_cache.npz"
    signature = _pad_cache_signature(frame, shuffles)
    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as stored:
            actual = json.loads(str(stored["signature"].item()))
            if actual == signature:
                arrays = {
                    "pad_single": stored["single"].copy(),
                    "pad_unordered16": stored["unordered"].copy(),
                    "pad_ordered": stored["ordered"].copy(),
                    "pad_shuffled64": stored["shuffled"].copy(),
                }
                details = json.loads(str(stored["details"].item()))
                return arrays, details

    with PAD_FEATURE_META.open() as handle:
        cache_meta = json.load(handle)
    clip_to_row = {clip_id: index for index, clip_id in enumerate(cache_meta["clip_ids"])}
    expected_rows = np.asarray([clip_to_row[clip_id] for clip_id in frame["clip_id"]], dtype=int)
    if not np.array_equal(expected_rows, frame["pad_cache_row"].to_numpy()):
        raise AssertionError("PAD row order disagrees with feature-cache metadata")
    with np.load(PAD_FEATURES, allow_pickle=False) as stored:
        single = stored["still_center"][expected_rows].copy()
        unordered = stored["multi_static"][expected_rows].copy()
        ordered = stored["temporal"][expected_rows].copy()

    shuffled = np.empty_like(ordered)
    max_ordered_temporal_error = 0.0
    for index, row in frame.iterrows():
        frames, _ = pad.decode_video(Path(row["path"]), n_frames=16, size=128)
        centered = pad.center_view(frames)
        fresh_temporal, _ = pad.temporal_features(centered)
        cache_temporal = ordered[index, unordered.shape[1] :]
        error = float(np.max(np.abs(fresh_temporal - cache_temporal)))
        max_ordered_temporal_error = max(max_ordered_temporal_error, error)
        shuffle_vectors = []
        for replicate in range(shuffles):
            rng = np.random.default_rng(
                stable_seed(SEED, row["source_id"], row["probe"], "pad_shuffle", replicate)
            )
            permutation = rng.permutation(len(centered))
            vector, _ = pad.temporal_features(centered[permutation])
            shuffle_vectors.append(vector)
        shuffled_temporal = np.mean(np.stack(shuffle_vectors), axis=0)
        shuffled[index] = np.r_[unordered[index], shuffled_temporal]
        print(
            f"PAD shuffle features {index + 1:02d}/{len(frame)}: {row['source_id']} {row['probe']}",
            flush=True,
        )
    if max_ordered_temporal_error > 1e-10:
        raise AssertionError(
            "Fresh ordered temporal features did not reproduce the PHYSRES2 cache: "
            f"max error={max_ordered_temporal_error}"
        )
    details = {
        "n_frames_per_clip": 16,
        "frame_grid": "128x128 aspect-preserving letterbox",
        "center_crop_fraction": 0.72,
        "shuffle_replicates": shuffles,
        "same_frames_verified": True,
        "max_abs_fresh_vs_cached_ordered_temporal": max_ordered_temporal_error,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        single=single,
        unordered=unordered,
        ordered=ordered,
        shuffled=shuffled,
        signature=np.asarray(json.dumps(signature, sort_keys=True)),
        details=np.asarray(json.dumps(details, sort_keys=True)),
    )
    return {
        "pad_single": single,
        "pad_unordered16": unordered,
        "pad_ordered": ordered,
        "pad_shuffled64": shuffled,
    }, details


def load_prnu_results(frame: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    results: dict[str, dict[str, np.ndarray]] = {}
    for source_id in sorted(frame["source_id"].unique()):
        digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:16]
        path = PRNU_ARTIFACTS / "cache" / f"{digest}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as stored:
            signature = json.loads(str(stored["signature"].item()))
            if signature.get("source_id") != source_id:
                raise AssertionError(f"PRNU cache source mismatch in {path}")
            results[source_id] = {
                key: stored[key].copy() for key in stored.files if key != "signature"
            }
    if len(results) != 29:
        raise AssertionError("Expected 29 PHYSRES3 PRNU source caches")
    return results


def early_prnu_features(
    frame: pd.DataFrame, results: dict[str, dict[str, np.ndarray]]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    aggregate = []
    direct: dict[str, list[float]] = {
        "aligned": [],
        "shifted": [],
        "aligned_minus_shifted": [],
    }
    for row in frame.itertuples(index=False):
        result = results[row.source_id]
        prefix = row.probe
        aggregate.append(
            [
                _signed_log(float(result[f"{prefix}_pce"])),
                float(result[f"{prefix}_ncc"]),
                math.hypot(
                    float(result[f"{prefix}_peak_dy"]),
                    float(result[f"{prefix}_peak_dx"]),
                ),
            ]
        )
        aligned = float(result[f"{prefix}_aligned_ncc"])
        shifted = float(result[f"{prefix}_shifted_aligned_ncc"])
        # NCC is continuity evidence, so negate it to orient higher toward attack.
        direct["aligned"].append(-aligned)
        direct["shifted"].append(-shifted)
        direct["aligned_minus_shifted"].append(-(aligned - shifted))
    return np.asarray(aggregate, dtype=np.float64), {
        key: np.asarray(values, dtype=np.float64) for key, values in direct.items()
    }


def _selfie_cache_signature(
    source_id: str, selfie_path: Path, video_cache_path: Path
) -> dict[str, Any]:
    selfie_stat = selfie_path.stat()
    video_stat = video_cache_path.stat()
    return {
        "schema": 1,
        "feature_protocol": "physres7_native_center_crop_single_selfie_prnu_v1",
        "video_continuity_sha256": sha256_file(PRNU_ROOT / "video_continuity.py"),
        "source_id": source_id,
        "crop_size": 320,
        "null_shift": [73, 101],
        "selfie": {
            "path": str(selfie_path),
            "bytes": selfie_stat.st_size,
            "mtime_ns": selfie_stat.st_mtime_ns,
        },
        "video_cache": {
            "path": str(video_cache_path),
            "bytes": video_stat.st_size,
            "mtime_ns": video_stat.st_mtime_ns,
        },
    }


def _native_center_crop(path: Path, size: int = 320) -> tuple[np.ndarray, tuple[int, int]]:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        if min(width, height) < size:
            raise ValueError(f"Selfie below {size} pixels: {path}")
        left = (width - size) // 2
        top = (height - size) // 2
        crop = image.crop((left, top, left + size, top + size))
        return np.asarray(crop, dtype=np.uint8), (width, height)


def load_or_build_selfie_scores(
    frame: pd.DataFrame,
    results: dict[str, dict[str, np.ndarray]],
    *,
    force: bool,
) -> pd.DataFrame:
    cache_root = OUTPUT_ROOT / "selfie_prnu_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    source_rows = frame.drop_duplicates("source_id").sort_values("source_id")
    for count, source in enumerate(source_rows.itertuples(index=False), start=1):
        selfie_path = PAD_ROOT / "data" / "live" / source.source_key / "live_selfie.jpg"
        digest = hashlib.sha256(source.source_id.encode("utf-8")).hexdigest()[:16]
        video_cache_path = PRNU_ARTIFACTS / "cache" / f"{digest}.npz"
        cache_path = cache_root / f"{digest}.npz"
        signature = _selfie_cache_signature(source.source_id, selfie_path, video_cache_path)
        payload: dict[str, np.ndarray] | None = None
        if cache_path.exists() and not force:
            with np.load(cache_path, allow_pickle=False) as stored:
                actual = json.loads(str(stored["signature"].item()))
                if actual == signature:
                    payload = {
                        key: stored[key].copy()
                        for key in stored.files
                        if key != "signature"
                    }
        if payload is None:
            crop, original_size = _native_center_crop(selfie_path, 320)
            fingerprint, _ = vc.extract_standard_prnu(
                crop[None, ...], levels=4, sigma=5.0, keep_residuals=False
            )
            payload = {
                "fingerprint": fingerprint,
                "original_width": np.asarray(original_size[0]),
                "original_height": np.asarray(original_size[1]),
            }
            for probe in ["live", "replay"]:
                video_probe = results[source.source_id][f"{probe}_probe"]
                pce, ncc, dy, dx = vc.constrained_pce(
                    fingerprint, video_probe, max_shift=16
                )
                aligned = vc._zero_lag_ncc(fingerprint, video_probe)
                shifted = vc._zero_lag_ncc(
                    fingerprint, np.roll(video_probe, shift=(73, 101), axis=(0, 1))
                )
                payload[f"{probe}_pce"] = np.asarray(pce)
                payload[f"{probe}_ncc"] = np.asarray(ncc)
                payload[f"{probe}_peak_dy"] = np.asarray(dy)
                payload[f"{probe}_peak_dx"] = np.asarray(dx)
                payload[f"{probe}_aligned_ncc"] = np.asarray(aligned)
                payload[f"{probe}_shifted_ncc"] = np.asarray(shifted)
            np.savez_compressed(
                cache_path,
                **payload,
                signature=np.asarray(json.dumps(signature, sort_keys=True)),
            )
        for probe, label in [("live", 0), ("replay", 1)]:
            aligned = float(payload[f"{probe}_aligned_ncc"])
            shifted = float(payload[f"{probe}_shifted_ncc"])
            rows.append(
                {
                    "source_id": source.source_id,
                    "probe": probe,
                    "label": label,
                    "pce": float(payload[f"{probe}_pce"]),
                    "local_peak_ncc": float(payload[f"{probe}_ncc"]),
                    "peak_dy": int(payload[f"{probe}_peak_dy"]),
                    "peak_dx": int(payload[f"{probe}_peak_dx"]),
                    "aligned_zero_lag_ncc": aligned,
                    "shifted_zero_lag_ncc": shifted,
                    "aligned_minus_shifted_ncc": aligned - shifted,
                    "selfie_width": int(payload["original_width"]),
                    "selfie_height": int(payload["original_height"]),
                    "declared_device_mismatch_flag": (
                        source.source_id == SELFIE_DECLARED_DEVICE_MISMATCH
                    ),
                }
            )
        print(
            f"Selfie PRNU {count:02d}/{len(source_rows)}: {source.source_id}",
            flush=True,
        )
    return pd.DataFrame(rows).sort_values(["source_id", "label"]).reset_index(drop=True)


def selfie_feature_arrays(
    frame: pd.DataFrame, selfie_scores: pd.DataFrame
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    merged = frame[["source_id", "probe", "label"]].merge(
        selfie_scores,
        on=["source_id", "probe", "label"],
        validate="one_to_one",
        sort=False,
    )
    aggregate = np.c_[
        _signed_log(merged["pce"].to_numpy()),
        merged["local_peak_ncc"].to_numpy(),
        np.hypot(merged["peak_dy"].to_numpy(), merged["peak_dx"].to_numpy()),
    ]
    direct = {
        "aligned": -merged["aligned_zero_lag_ncc"].to_numpy(dtype=float),
        "shifted": -merged["shifted_zero_lag_ncc"].to_numpy(dtype=float),
        "aligned_minus_shifted": -merged["aligned_minus_shifted_ncc"].to_numpy(dtype=float),
    }
    return np.asarray(aggregate, dtype=float), direct


def component_balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("recorder_component")["recorder_component"].transform("size")
    weights = 1.0 / counts.to_numpy(dtype=float)
    return weights / weights.mean()


def weighted_mean_sd(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mean = float(np.average(values, weights=weights))
    variance = float(np.average((values - mean) ** 2, weights=weights))
    return mean, max(math.sqrt(variance), 1e-8)


def make_base_model() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (
                "logit",
                LogisticRegression(
                    C=PAD_C,
                    solver="liblinear",
                    max_iter=5000,
                    random_state=SEED,
                ),
            ),
        ]
    )


@dataclass
class NormalizedFit:
    model: Pipeline
    mean: float
    sd: float


def fit_normalized_model(
    X: np.ndarray, y: np.ndarray, metadata: pd.DataFrame
) -> NormalizedFit:
    model = make_base_model()
    weights = component_balanced_weights(metadata)
    model.fit(X, y, logit__sample_weight=weights)
    raw = model.decision_function(X)
    mean, sd = weighted_mean_sd(raw, weights)
    return NormalizedFit(model=model, mean=mean, sd=sd)


def predict_normalized(fitted: NormalizedFit, X: np.ndarray) -> np.ndarray:
    return (fitted.model.decision_function(X) - fitted.mean) / fitted.sd


def oof_static_model(
    frame: pd.DataFrame, X: np.ndarray, model_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = np.full(len(frame), np.nan, dtype=float)
    diagnostics = []
    labels = frame["label"].to_numpy(dtype=int)
    for fold in sorted(frame["fold"].unique()):
        train = frame["fold"].ne(fold).to_numpy()
        test = ~train
        fitted = fit_normalized_model(X[train], labels[train], frame.loc[train])
        scores[test] = predict_normalized(fitted, X[test])
        diagnostics.append(
            {
                "model": model_name,
                "outer_fold": int(fold),
                "n_train_sources": int(frame.loc[train, "source_id"].nunique()),
                "n_test_sources": int(frame.loc[test, "source_id"].nunique()),
                "n_train_components": int(
                    frame.loc[train, "recorder_component"].nunique()
                ),
                "n_test_components": int(
                    frame.loc[test, "recorder_component"].nunique()
                ),
                "training_score_mean": fitted.mean,
                "training_score_sd": fitted.sd,
            }
        )
    if not np.all(np.isfinite(scores)):
        raise AssertionError(f"Non-finite OOF scores for {model_name}")
    predictions = frame.copy()
    predictions["model"] = model_name
    predictions["attack_score"] = scores
    return predictions, pd.DataFrame(diagnostics)


def weighted_quantile(
    values: np.ndarray, weights: np.ndarray, probability: float
) -> float:
    order = np.argsort(values)
    ordered_values = np.asarray(values, dtype=float)[order]
    ordered_weights = np.asarray(weights, dtype=float)[order]
    cumulative = np.cumsum(ordered_weights)
    target = probability * cumulative[-1]
    index = min(int(np.searchsorted(cumulative, target, side="left")), len(values) - 1)
    return float(ordered_values[index])


def prnu_temporal_matrix(
    frame: pd.DataFrame,
    results: dict[str, dict[str, np.ndarray]],
    *,
    training_source_ids: set[str],
    shuffled: bool,
    shuffles: int,
) -> tuple[np.ndarray, dict[str, float]]:
    source_component = (
        frame.drop_duplicates("source_id").set_index("source_id")["recorder_component"]
    )
    component_source_count = source_component.value_counts().to_dict()
    calibration_values: list[float] = []
    calibration_labels: list[int] = []
    calibration_weights: list[float] = []
    for source_id in sorted(training_source_ids):
        result = results[source_id]
        component = source_component.loc[source_id]
        source_weight = 1.0 / component_source_count[component]
        for probe, genuine_label in [("live", 1), ("replay", 0)]:
            sequence = np.asarray(_signed_log(result[f"{probe}_frame_pce"]), dtype=float)
            calibration_values.extend(sequence.tolist())
            calibration_labels.extend([genuine_label] * len(sequence))
            calibration_weights.extend([source_weight / (2 * len(sequence))] * len(sequence))
    calibrator = LogisticRegression(
        C=0.1, solver="liblinear", max_iter=3000, random_state=SEED
    )
    calibrator.fit(
        np.asarray(calibration_values)[:, None],
        np.asarray(calibration_labels),
        sample_weight=np.asarray(calibration_weights),
    )

    training_evidence: list[float] = []
    training_evidence_weights: list[float] = []
    for source_id in sorted(training_source_ids):
        component = source_component.loc[source_id]
        source_weight = 1.0 / component_source_count[component]
        for probe in ["live", "replay"]:
            raw = np.asarray(_signed_log(results[source_id][f"{probe}_frame_pce"]), dtype=float)
            evidence = calibrator.predict_proba(raw[:, None])[:, 1]
            training_evidence.extend(evidence.tolist())
            training_evidence_weights.extend([source_weight / (2 * len(evidence))] * len(evidence))
    evidence_array = np.asarray(training_evidence)
    evidence_weights = np.asarray(training_evidence_weights)
    low = weighted_quantile(evidence_array, evidence_weights, 0.25)
    high = weighted_quantile(evidence_array, evidence_weights, 0.75)
    if not low < high:
        raise RuntimeError("Degenerate training-only temporal PRNU thresholds")

    rows: list[np.ndarray] = []
    for row in frame.itertuples(index=False):
        result = results[row.source_id]
        aggregate = np.asarray(
            [
                _signed_log(float(result[f"{row.probe}_pce"])),
                float(result[f"{row.probe}_ncc"]),
                math.hypot(
                    float(result[f"{row.probe}_peak_dy"]),
                    float(result[f"{row.probe}_peak_dx"]),
                ),
            ],
            dtype=float,
        )
        raw = np.asarray(_signed_log(result[f"{row.probe}_frame_pce"]), dtype=float)
        evidence = calibrator.predict_proba(raw[:, None])[:, 1]
        motion = np.asarray(result[f"{row.probe}_motion"], dtype=float)
        if shuffled:
            vectors = []
            for replicate in range(shuffles):
                rng = np.random.default_rng(
                    stable_seed(
                        SEED,
                        row.source_id,
                        row.probe,
                        "prnu_shuffle",
                        replicate,
                    )
                )
                permutation = rng.permutation(len(evidence))
                vector, _ = temporal_prnu_vector(
                    evidence[permutation],
                    motion,
                    high_threshold=high,
                    low_threshold=low,
                    max_gap=5,
                    minimum_circular_shift=2,
                )
                vectors.append(vector)
            temporal = np.mean(np.stack(vectors), axis=0)
        else:
            temporal, _ = temporal_prnu_vector(
                evidence,
                motion,
                high_threshold=high,
                low_threshold=low,
                max_gap=5,
                minimum_circular_shift=2,
            )
        rows.append(np.r_[aggregate, temporal])
    details = {
        "frame_calibrator_coefficient": float(calibrator.coef_[0, 0]),
        "frame_calibrator_intercept": float(calibrator.intercept_[0]),
        "training_evidence_q25": low,
        "training_evidence_q75": high,
    }
    return np.stack(rows), details


def oof_temporal_prnu(
    frame: pd.DataFrame,
    results: dict[str, dict[str, np.ndarray]],
    *,
    model_name: str,
    shuffled: bool,
    shuffles: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = np.full(len(frame), np.nan, dtype=float)
    diagnostics: list[dict[str, Any]] = []
    labels = frame["label"].to_numpy(dtype=int)
    for fold in sorted(frame["fold"].unique()):
        train = frame["fold"].ne(fold).to_numpy()
        test = ~train
        training_sources = set(frame.loc[train, "source_id"])
        X, details = prnu_temporal_matrix(
            frame,
            results,
            training_source_ids=training_sources,
            shuffled=shuffled,
            shuffles=shuffles,
        )
        fitted = fit_normalized_model(X[train], labels[train], frame.loc[train])
        scores[test] = predict_normalized(fitted, X[test])
        diagnostics.append(
            {
                "model": model_name,
                "outer_fold": int(fold),
                "n_train_sources": len(training_sources),
                "n_test_sources": int(frame.loc[test, "source_id"].nunique()),
                "n_train_components": int(
                    frame.loc[train, "recorder_component"].nunique()
                ),
                "n_test_components": int(
                    frame.loc[test, "recorder_component"].nunique()
                ),
                "training_score_mean": fitted.mean,
                "training_score_sd": fitted.sd,
                **details,
                "shuffle_replicates": shuffles if shuffled else 0,
            }
        )
    predictions = frame.copy()
    predictions["model"] = model_name
    predictions["attack_score"] = scores
    return predictions, pd.DataFrame(diagnostics)


@dataclass(frozen=True)
class BaseSpec:
    name: str
    values: np.ndarray
    mode: str = "model"  # model or direct


def fit_predict_base(
    spec: BaseSpec,
    frame: pd.DataFrame,
    train: np.ndarray,
    evaluate: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    if spec.mode == "model":
        X = np.asarray(spec.values)
        fitted = fit_normalized_model(
            X[train], frame.loc[train, "label"].to_numpy(dtype=int), frame.loc[train]
        )
        return predict_normalized(fitted, X[evaluate]), {
            "mean": fitted.mean,
            "sd": fitted.sd,
        }
    if spec.mode == "direct":
        values = np.asarray(spec.values, dtype=float).reshape(-1)
        weights = component_balanced_weights(frame.loc[train])
        mean, sd = weighted_mean_sd(values[train], weights)
        return (values[evaluate] - mean) / sd, {"mean": mean, "sd": sd}
    raise ValueError(f"Unknown base mode: {spec.mode}")


def make_fusion_model() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "logit",
                LogisticRegression(
                    C=FUSION_C,
                    solver="liblinear",
                    max_iter=5000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def nested_fusion(
    frame: pd.DataFrame,
    bases: list[BaseSpec],
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested outer OOF fusion using inner-fold cross-fitted base scores."""

    labels = frame["label"].to_numpy(dtype=int)
    final_scores = np.full(len(frame), np.nan, dtype=float)
    diagnostics: list[dict[str, Any]] = []
    all_folds = sorted(frame["fold"].unique())
    for outer_fold in all_folds:
        outer_train = frame["fold"].ne(outer_fold).to_numpy()
        outer_test = ~outer_train
        meta_train = np.full((int(outer_train.sum()), len(bases)), np.nan, dtype=float)
        outer_train_indices = np.flatnonzero(outer_train)
        position = {global_index: local for local, global_index in enumerate(outer_train_indices)}
        for inner_fold in [fold for fold in all_folds if fold != outer_fold]:
            inner_validation = frame["fold"].eq(inner_fold).to_numpy() & outer_train
            inner_training = outer_train & ~inner_validation
            validation_indices = np.flatnonzero(inner_validation)
            for base_index, base in enumerate(bases):
                values, _ = fit_predict_base(
                    base, frame, inner_training, inner_validation
                )
                for global_index, value in zip(validation_indices, values, strict=True):
                    meta_train[position[global_index], base_index] = value
        if not np.all(np.isfinite(meta_train)):
            raise AssertionError(f"Incomplete inner OOF stack for {model_name}")
        outer_meta = frame.loc[outer_train].reset_index(drop=True)
        fusion = make_fusion_model()
        fusion_weights = component_balanced_weights(outer_meta)
        fusion.fit(
            meta_train,
            labels[outer_train],
            logit__sample_weight=fusion_weights,
        )
        meta_test_columns = []
        base_scale_details: dict[str, float] = {}
        for base in bases:
            values, details = fit_predict_base(base, frame, outer_train, outer_test)
            meta_test_columns.append(values)
            base_scale_details[f"{base.name}_outer_train_mean"] = details["mean"]
            base_scale_details[f"{base.name}_outer_train_sd"] = details["sd"]
        meta_test = np.column_stack(meta_test_columns)
        meta_train_raw = fusion.decision_function(meta_train)
        fusion_mean, fusion_sd = weighted_mean_sd(meta_train_raw, fusion_weights)
        final_scores[outer_test] = (
            fusion.decision_function(meta_test) - fusion_mean
        ) / fusion_sd
        diagnostics.append(
            {
                "model": model_name,
                "outer_fold": int(outer_fold),
                "inner_validation_folds": "|".join(
                    map(str, [fold for fold in all_folds if fold != outer_fold])
                ),
                "n_meta_train_clips": int(outer_train.sum()),
                "n_meta_train_sources": int(
                    frame.loc[outer_train, "source_id"].nunique()
                ),
                "n_outer_test_sources": int(
                    frame.loc[outer_test, "source_id"].nunique()
                ),
                "fusion_training_score_mean": fusion_mean,
                "fusion_training_score_sd": fusion_sd,
                "fusion_coefficients": json.dumps(
                    fusion.named_steps["logit"].coef_[0].tolist()
                ),
                **base_scale_details,
            }
        )
    if not np.all(np.isfinite(final_scores)):
        raise AssertionError(f"Non-finite nested fusion scores for {model_name}")
    predictions = frame.copy()
    predictions["model"] = model_name
    predictions["attack_score"] = final_scores
    return predictions, pd.DataFrame(diagnostics)


MODEL_METADATA = {
    "pad_single": ("Single-frame PAD", "pre-specified RGB arm"),
    "pad_unordered16": ("Unordered 16-frame PAD", "pre-specified RGB arm"),
    "pad_ordered": ("Ordered temporal PAD", "pre-specified RGB arm"),
    "pad_shuffled64": (
        "Identical-frame shuffled PAD (64)",
        "pre-specified temporal-order control",
    ),
    "prnu_aggregate_early": (
        "Aggregate PRNU/PCE (early video)",
        "pre-specified optimistic same-clip arm",
    ),
    "prnu_zero_lag_early_posthoc": (
        "Fixed zero-lag NCC (early video)",
        "post-hoc candidate; retested, not confirmatory",
    ),
    "prnu_shift_control_early": (
        "Spatial-shift NCC control",
        "negative control",
    ),
    "prnu_aligned_minus_shifted_posthoc": (
        "Aligned-minus-shifted NCC",
        "post-hoc diagnostic",
    ),
    "prnu_temporal_ordered": (
        "Ordered temporal PRNU", "pre-specified ablation"
    ),
    "prnu_temporal_shuffled64": (
        "Shuffled temporal PRNU (64)", "temporal-order control"
    ),
    "fusion_ordered_pad_aggregate_prnu": (
        "Nested ordered PAD + aggregate PRNU", "primary fusion"
    ),
    "fusion_unordered_pad_aggregate_prnu": (
        "Nested unordered PAD + aggregate PRNU", "secondary fusion"
    ),
    "fusion_ordered_pad_zero_lag_posthoc": (
        "Nested ordered PAD + zero-lag NCC", "post-hoc fusion sensitivity"
    ),
    "prnu_aggregate_selfie": (
        "Aggregate PRNU/PCE (separate selfie)", "cross-file sensitivity"
    ),
    "prnu_zero_lag_selfie": (
        "Fixed zero-lag NCC (separate selfie)", "cross-file sensitivity"
    ),
    "prnu_shift_control_selfie": (
        "Selfie spatial-shift NCC control", "cross-file negative control"
    ),
}


def direct_prediction(
    frame: pd.DataFrame, scores: np.ndarray, model_name: str
) -> pd.DataFrame:
    result = frame.copy()
    result["model"] = model_name
    result["attack_score"] = np.asarray(scores, dtype=float)
    return result


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def point_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    predictions = predictions.sort_values(["source_id", "label"])
    labels = predictions["label"].to_numpy(dtype=int)
    scores = predictions["attack_score"].to_numpy(dtype=float)
    pivot = predictions.pivot(index="source_id", columns="probe", values="attack_score")
    margins = pivot["replay"] - pivot["live"]
    positive = int((margins > 0).sum())
    negative = int((margins < 0).sum())
    non_ties = positive + negative
    sign_p = float(binomtest(positive, non_ties, 0.5).pvalue) if non_ties else 1.0
    return {
        "AUC": safe_auc(labels, scores),
        "mean_paired_replay_minus_live_margin": float(margins.mean()),
        "median_paired_replay_minus_live_margin": float(margins.median()),
        "paired_win_rate": float((margins > 0).mean()),
        "paired_wins": positive,
        "paired_ties": int((margins == 0).sum()),
        "paired_sources": int(len(margins)),
        "exact_two_sided_sign_p": sign_p,
    }


def bootstrap_all_models(
    predictions: dict[str, pd.DataFrame],
    *,
    replicates: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    first = next(iter(predictions.values()))
    source_meta = (
        first.drop_duplicates("source_id")
        .sort_values("source_id")[["source_id", "recorder_component"]]
        .reset_index(drop=True)
    )
    source_ids = source_meta["source_id"].to_numpy()
    components = np.asarray(sorted(source_meta["recorder_component"].unique()))
    component_index = {component: index for index, component in enumerate(components)}
    source_component_index = np.asarray(
        [component_index[value] for value in source_meta["recorder_component"]], dtype=int
    )
    rng = np.random.default_rng(stable_seed(SEED, "component_bootstrap", replicates))
    component_counts = rng.multinomial(
        len(components), np.full(len(components), 1.0 / len(components)), size=replicates
    )
    source_weights = component_counts[:, source_component_index].astype(float)
    source_weight_total = source_weights.sum(axis=1)
    bootstrap_columns: dict[str, np.ndarray] = {
        "replicate": np.arange(replicates, dtype=int)
    }
    arrays: dict[str, dict[str, np.ndarray]] = {}
    metric_rows = []
    for model_name, prediction in predictions.items():
        pivot = prediction.pivot(index="source_id", columns="probe", values="attack_score")
        pivot = pivot.reindex(source_ids)
        live = pivot["live"].to_numpy(dtype=float)
        replay = pivot["replay"].to_numpy(dtype=float)
        comparison = (replay[:, None] > live[None, :]).astype(float)
        comparison += 0.5 * (replay[:, None] == live[None, :])
        numerator = np.einsum(
            "bi,ij,bj->b", source_weights, comparison, source_weights, optimize=True
        )
        auc = numerator / np.square(source_weight_total)
        margin = replay - live
        mean_margin = source_weights @ margin / source_weight_total
        win_value = (margin > 0).astype(float) + 0.5 * (margin == 0)
        win_rate = source_weights @ win_value / source_weight_total
        arrays[model_name] = {
            "AUC": auc,
            "mean_margin": mean_margin,
            "paired_win_rate": win_rate,
        }
        bootstrap_columns[f"AUC__{model_name}"] = auc
        bootstrap_columns[f"mean_margin__{model_name}"] = mean_margin
        bootstrap_columns[f"paired_win_rate__{model_name}"] = win_rate
        point = point_metrics(prediction)
        label, status = MODEL_METADATA[model_name]
        metric_rows.append(
            {
                "model": model_name,
                "display_name": label,
                "analysis_status": status,
                **point,
                "AUC_ci_low": float(np.quantile(auc, 0.025)),
                "AUC_ci_high": float(np.quantile(auc, 0.975)),
                "mean_margin_ci_low": float(np.quantile(mean_margin, 0.025)),
                "mean_margin_ci_high": float(np.quantile(mean_margin, 0.975)),
                "paired_win_rate_ci_low": float(np.quantile(win_rate, 0.025)),
                "paired_win_rate_ci_high": float(np.quantile(win_rate, 0.975)),
                "bootstrap_unit": "recorder_component",
                "bootstrap_components": len(components),
                "bootstrap_replicates": replicates,
            }
        )
    return pd.DataFrame(metric_rows), pd.DataFrame(bootstrap_columns), arrays


COMPARISONS = [
    (
        "delta_order_pad",
        "pad_ordered",
        "pad_shuffled64",
        "Primary Δorder: ordered PAD minus identical-frame shuffled PAD",
    ),
    (
        "delta_fusion_primary",
        "fusion_ordered_pad_aggregate_prnu",
        "pad_ordered",
        "Primary Δfusion: nested ordered PAD+PRNU minus ordered PAD",
    ),
    (
        "delta_fusion_vs_unordered",
        "fusion_ordered_pad_aggregate_prnu",
        "pad_unordered16",
        "Primary fusion minus strongest unordered RGB comparator",
    ),
    (
        "delta_fusion_unordered_secondary",
        "fusion_unordered_pad_aggregate_prnu",
        "pad_unordered16",
        "Secondary nested unordered PAD+PRNU minus unordered PAD",
    ),
    (
        "delta_prnu_order",
        "prnu_temporal_ordered",
        "prnu_temporal_shuffled64",
        "Ordered temporal PRNU minus shuffled temporal PRNU",
    ),
    (
        "delta_zero_lag_vs_shift",
        "prnu_zero_lag_early_posthoc",
        "prnu_shift_control_early",
        "Post-hoc zero-lag NCC minus deterministic spatial-shift control",
    ),
    (
        "delta_selfie_vs_early_aggregate",
        "prnu_aggregate_selfie",
        "prnu_aggregate_early",
        "Separate-selfie aggregate PRNU minus early-video aggregate PRNU",
    ),
    (
        "delta_posthoc_zero_lag_fusion",
        "fusion_ordered_pad_zero_lag_posthoc",
        "pad_ordered",
        "Post-hoc ordered PAD+zero-lag NCC minus ordered PAD",
    ),
]


def comparison_table(
    metrics: pd.DataFrame,
    bootstrap_arrays: dict[str, dict[str, np.ndarray]],
    predictions: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_index = metrics.set_index("model")
    rows = []
    bootstrap_rows: dict[str, np.ndarray] = {}
    for comparison_id, candidate, baseline, description in COMPARISONS:
        auc_delta = bootstrap_arrays[candidate]["AUC"] - bootstrap_arrays[baseline]["AUC"]
        margin_delta = (
            bootstrap_arrays[candidate]["mean_margin"]
            - bootstrap_arrays[baseline]["mean_margin"]
        )
        component_gains = component_margin_gain(
            predictions[candidate], predictions[baseline]
        )
        sign_flip_p = exact_component_sign_flip_p(component_gains.to_numpy())
        rows.append(
            {
                "comparison": comparison_id,
                "description": description,
                "candidate": candidate,
                "baseline": baseline,
                "delta_AUC": float(
                    metric_index.loc[candidate, "AUC"] - metric_index.loc[baseline, "AUC"]
                ),
                "delta_AUC_ci_low": float(np.quantile(auc_delta, 0.025)),
                "delta_AUC_ci_high": float(np.quantile(auc_delta, 0.975)),
                "delta_mean_paired_margin": float(
                    metric_index.loc[candidate, "mean_paired_replay_minus_live_margin"]
                    - metric_index.loc[baseline, "mean_paired_replay_minus_live_margin"]
                ),
                "delta_mean_paired_margin_ci_low": float(
                    np.quantile(margin_delta, 0.025)
                ),
                "delta_mean_paired_margin_ci_high": float(
                    np.quantile(margin_delta, 0.975)
                ),
                "bootstrap_probability_delta_AUC_gt_0": float(np.mean(auc_delta > 0)),
                "supported_positive_AUC_increment": bool(
                    np.quantile(auc_delta, 0.025) > 0
                ),
                "component_margin_gain_mean": float(component_gains.mean()),
                "exact_component_sign_flip_p_mean_margin_gain": sign_flip_p,
                "sign_flip_components": int(len(component_gains)),
            }
        )
        bootstrap_rows[f"delta_AUC__{comparison_id}"] = auc_delta
        bootstrap_rows[f"delta_mean_margin__{comparison_id}"] = margin_delta
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.insert(0, "replicate", np.arange(len(bootstrap)))
    table = pd.DataFrame(rows)
    primary_ids = ["delta_order_pad", "delta_fusion_primary"]
    primary = table[table["comparison"].isin(primary_ids)].copy()
    ordered = primary.sort_values("exact_component_sign_flip_p_mean_margin_gain")
    adjusted: dict[str, float] = {}
    running = 0.0
    number = len(ordered)
    for rank, row in enumerate(ordered.itertuples(index=False)):
        raw = float(row.exact_component_sign_flip_p_mean_margin_gain)
        value = min(1.0, (number - rank) * raw)
        running = max(running, value)
        adjusted[row.comparison] = running
    table["holm_adjusted_sign_flip_p_two_primary"] = table["comparison"].map(adjusted)
    return table, bootstrap


def _signed_sums(values: np.ndarray) -> np.ndarray:
    sums = np.asarray([0.0])
    for value in np.asarray(values, dtype=float):
        sums = np.r_[sums + value, sums - value]
    return sums


def exact_component_sign_flip_p(values: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value via meet-in-the-middle enumeration."""

    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-15]
    if values.size == 0:
        return 1.0
    split = values.size // 2
    first = _signed_sums(values[:split])
    second = np.sort(_signed_sums(values[split:]))
    observed = abs(float(values.sum()))
    if observed <= 1e-15:
        return 1.0
    tolerance = 64 * np.finfo(float).eps * max(1.0, observed, np.abs(values).sum())
    if observed <= tolerance:
        return 1.0
    extreme = 0
    for partial in first:
        low_threshold = -observed - partial + tolerance
        high_threshold = observed - partial - tolerance
        low_count = int(np.searchsorted(second, low_threshold, side="right"))
        high_count = int(
            len(second) - np.searchsorted(second, high_threshold, side="left")
        )
        extreme += low_count + high_count
    total = len(first) * len(second)
    return float(min(1.0, extreme / total))


def component_margin_gain(
    candidate: pd.DataFrame, baseline: pd.DataFrame
) -> pd.Series:
    candidate_pivot = candidate.pivot(
        index=["recorder_component", "source_id"],
        columns="probe",
        values="attack_score",
    )
    baseline_pivot = baseline.pivot(
        index=["recorder_component", "source_id"],
        columns="probe",
        values="attack_score",
    )
    gain = (
        candidate_pivot["replay"]
        - candidate_pivot["live"]
        - baseline_pivot["replay"]
        + baseline_pivot["live"]
    )
    return gain.groupby(level="recorder_component").mean().sort_index()


def leave_one_component_out_comparisons(
    predictions: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    components = sorted(
        next(iter(predictions.values()))["recorder_component"].unique()
    )
    rows = []
    for comparison_id, candidate, baseline, description in COMPARISONS:
        for component in components:
            candidate_subset = predictions[candidate].loc[
                predictions[candidate]["recorder_component"].ne(component)
            ]
            baseline_subset = predictions[baseline].loc[
                predictions[baseline]["recorder_component"].ne(component)
            ]
            candidate_metrics = point_metrics(candidate_subset)
            baseline_metrics = point_metrics(baseline_subset)
            rows.append(
                {
                    "comparison": comparison_id,
                    "description": description,
                    "left_out_component": component,
                    "delta_AUC": candidate_metrics["AUC"] - baseline_metrics["AUC"],
                    "delta_mean_paired_margin": (
                        candidate_metrics["mean_paired_replay_minus_live_margin"]
                        - baseline_metrics["mean_paired_replay_minus_live_margin"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def pair_margin_table(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    base = (
        next(iter(predictions.values()))
        .drop_duplicates("source_id")[["source_id", "recorder_component", "fold"]]
        .sort_values("source_id")
        .reset_index(drop=True)
    )
    for model_name, prediction in predictions.items():
        pivot = prediction.pivot(index="source_id", columns="probe", values="attack_score")
        margins = (pivot["replay"] - pivot["live"]).rename(model_name)
        base = base.merge(margins, left_on="source_id", right_index=True, validate="one_to_one")
    return base


def subset_selfie_sensitivity(
    predictions: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    rows = []
    for model_name in ["prnu_aggregate_selfie", "prnu_zero_lag_selfie"]:
        full = predictions[model_name]
        for subset_name, data in [
            ("all_29", full),
            (
                "exclude_declared_selfie_device_mismatch_28",
                full.loc[full["source_id"].ne(SELFIE_DECLARED_DEVICE_MISMATCH)],
            ),
        ]:
            result = point_metrics(data)
            rows.append(
                {
                    "model": model_name,
                    "subset": subset_name,
                    "excluded_source": (
                        "" if subset_name == "all_29" else SELFIE_DECLARED_DEVICE_MISMATCH
                    ),
                    **result,
                }
            )
    return pd.DataFrame(rows)


def plot_auc(metrics: pd.DataFrame, path: Path) -> None:
    order = [
        "pad_single",
        "pad_unordered16",
        "pad_ordered",
        "pad_shuffled64",
        "prnu_aggregate_early",
        "prnu_temporal_ordered",
        "prnu_zero_lag_early_posthoc",
        "prnu_shift_control_early",
        "fusion_ordered_pad_aggregate_prnu",
        "fusion_unordered_pad_aggregate_prnu",
        "fusion_ordered_pad_zero_lag_posthoc",
        "prnu_aggregate_selfie",
    ]
    table = metrics.set_index("model").loc[order].reset_index()
    colors = [
        "#4472C4" if "pad_" in model and not model.startswith("fusion")
        else "#70AD47" if model.startswith("fusion")
        else "#ED7D31"
        for model in table["model"]
    ]
    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(table))
    errors = np.vstack(
        [
            table["AUC"] - table["AUC_ci_low"],
            table["AUC_ci_high"] - table["AUC"],
        ]
    )
    ax.barh(y, table["AUC"], color=colors, alpha=0.85)
    ax.errorbar(table["AUC"], y, xerr=errors, fmt="none", ecolor="black", capsize=3)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y, table["display_name"])
    ax.invert_yaxis()
    ax.set_xlim(0.35, 1.01)
    ax.set_xlabel("Outer-OOF AUC (95% recorder-component bootstrap CI)")
    ax.set_title("PHYSRES7: common-fold PAD, PRNU, and nested fusion")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_primary_deltas(
    comparisons: pd.DataFrame, path: Path
) -> None:
    ids = [
        "delta_order_pad",
        "delta_fusion_primary",
        "delta_fusion_vs_unordered",
        "delta_prnu_order",
        "delta_zero_lag_vs_shift",
    ]
    table = comparisons.set_index("comparison").loc[ids].reset_index()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(table))
    errors = np.vstack(
        [
            table["delta_AUC"] - table["delta_AUC_ci_low"],
            table["delta_AUC_ci_high"] - table["delta_AUC"],
        ]
    )
    colors = ["#70AD47" if low > 0 else "#A5A5A5" for low in table["delta_AUC_ci_low"]]
    for index, color in enumerate(colors):
        ax.errorbar(
            table.loc[index, "delta_AUC"],
            y[index],
            xerr=errors[:, index : index + 1],
            fmt="o",
            color="black",
            ecolor=color,
            capsize=4,
            markersize=6,
        )
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    labels = [
        "Ordered PAD − shuffled PAD",
        "Primary fusion − ordered PAD",
        "Primary fusion − unordered PAD",
        "Ordered PRNU − shuffled PRNU",
        "Zero-lag NCC − shift control",
    ]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("ΔAUC (95% recorder-component bootstrap CI)")
    ax.set_title("Primary increments and falsification controls")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_pair_margins(pair_margins: pd.DataFrame, path: Path) -> None:
    models = [
        "pad_unordered16",
        "pad_ordered",
        "fusion_ordered_pad_aggregate_prnu",
        "prnu_zero_lag_early_posthoc",
    ]
    labels = [
        "Unordered PAD",
        "Ordered PAD",
        "Primary fusion",
        "Zero-lag NCC (post-hoc)",
    ]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    data = [pair_margins[model].to_numpy() for model in models]
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_ylabel("Replay attack score − linked live attack score")
    ax.set_title("Paired source margins (one point per source pair)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_experiment(
    *,
    shuffles: int = DEFAULT_SHUFFLES,
    bootstraps: int = DEFAULT_BOOTSTRAPS,
    force_pad: bool = False,
    force_selfie: bool = False,
) -> dict[str, Any]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    frame = build_analysis_manifest()
    frame.to_csv(OUTPUT_ROOT / "analysis_manifest.csv", index=False)
    fold_audit = fold_identity_audit()
    fold_audit.to_csv(OUTPUT_ROOT / "fold_identity_audit.csv", index=False)

    pad_features, pad_details = load_or_build_pad_features(
        frame, shuffles=shuffles, force=force_pad
    )
    prnu_results = load_prnu_results(frame)
    early_aggregate, early_direct = early_prnu_features(frame, prnu_results)
    selfie_scores = load_or_build_selfie_scores(
        frame, prnu_results, force=force_selfie
    )
    selfie_scores.to_csv(OUTPUT_ROOT / "selfie_prnu_scores.csv", index=False)
    selfie_aggregate, selfie_direct = selfie_feature_arrays(frame, selfie_scores)

    predictions: dict[str, pd.DataFrame] = {}
    diagnostics: list[pd.DataFrame] = []
    for model_name, X in pad_features.items():
        prediction, diagnostic = oof_static_model(frame, X, model_name)
        predictions[model_name] = prediction
        diagnostics.append(diagnostic)

    prediction, diagnostic = oof_static_model(
        frame, early_aggregate, "prnu_aggregate_early"
    )
    predictions["prnu_aggregate_early"] = prediction
    diagnostics.append(diagnostic)
    predictions["prnu_zero_lag_early_posthoc"] = direct_prediction(
        frame, early_direct["aligned"], "prnu_zero_lag_early_posthoc"
    )
    predictions["prnu_shift_control_early"] = direct_prediction(
        frame, early_direct["shifted"], "prnu_shift_control_early"
    )
    predictions["prnu_aligned_minus_shifted_posthoc"] = direct_prediction(
        frame,
        early_direct["aligned_minus_shifted"],
        "prnu_aligned_minus_shifted_posthoc",
    )

    for model_name, shuffled in [
        ("prnu_temporal_ordered", False),
        ("prnu_temporal_shuffled64", True),
    ]:
        prediction, diagnostic = oof_temporal_prnu(
            frame,
            prnu_results,
            model_name=model_name,
            shuffled=shuffled,
            shuffles=shuffles,
        )
        predictions[model_name] = prediction
        diagnostics.append(diagnostic)

    fusion_specs = [
        (
            "fusion_ordered_pad_aggregate_prnu",
            [
                BaseSpec("ordered_pad", pad_features["pad_ordered"]),
                BaseSpec("aggregate_prnu", early_aggregate),
            ],
        ),
        (
            "fusion_unordered_pad_aggregate_prnu",
            [
                BaseSpec("unordered_pad", pad_features["pad_unordered16"]),
                BaseSpec("aggregate_prnu", early_aggregate),
            ],
        ),
        (
            "fusion_ordered_pad_zero_lag_posthoc",
            [
                BaseSpec("ordered_pad", pad_features["pad_ordered"]),
                BaseSpec("zero_lag_ncc", early_direct["aligned"], mode="direct"),
            ],
        ),
    ]
    for model_name, bases in fusion_specs:
        prediction, diagnostic = nested_fusion(frame, bases, model_name)
        predictions[model_name] = prediction
        diagnostics.append(diagnostic)

    prediction, diagnostic = oof_static_model(
        frame, selfie_aggregate, "prnu_aggregate_selfie"
    )
    predictions["prnu_aggregate_selfie"] = prediction
    diagnostics.append(diagnostic)
    predictions["prnu_zero_lag_selfie"] = direct_prediction(
        frame, selfie_direct["aligned"], "prnu_zero_lag_selfie"
    )
    predictions["prnu_shift_control_selfie"] = direct_prediction(
        frame, selfie_direct["shifted"], "prnu_shift_control_selfie"
    )

    long_predictions = pd.concat(predictions.values(), ignore_index=True)
    long_predictions = long_predictions.merge(
        pd.DataFrame(
            [
                {
                    "model": model,
                    "display_name": values[0],
                    "analysis_status": values[1],
                }
                for model, values in MODEL_METADATA.items()
            ]
        ),
        on="model",
        how="left",
        validate="many_to_one",
    )
    long_predictions.to_csv(OUTPUT_ROOT / "oof_predictions.csv", index=False)
    pd.concat(diagnostics, ignore_index=True, sort=False).to_csv(
        OUTPUT_ROOT / "fold_diagnostics.csv", index=False
    )

    metrics, model_bootstrap, bootstrap_arrays = bootstrap_all_models(
        predictions, replicates=bootstraps
    )
    metrics = metrics.sort_values("AUC", ascending=False).reset_index(drop=True)
    metrics.to_csv(OUTPUT_ROOT / "model_metrics.csv", index=False)
    model_bootstrap.to_csv(OUTPUT_ROOT / "component_bootstrap_models.csv", index=False)
    comparisons, comparison_bootstrap = comparison_table(
        metrics, bootstrap_arrays, predictions
    )
    comparisons.to_csv(OUTPUT_ROOT / "primary_comparisons.csv", index=False)
    comparison_bootstrap.to_csv(
        OUTPUT_ROOT / "component_bootstrap_comparisons.csv", index=False
    )
    leave_one_component_out_comparisons(predictions).to_csv(
        OUTPUT_ROOT / "leave_one_component_out_comparisons.csv", index=False
    )
    pair_margins = pair_margin_table(predictions)
    pair_margins.to_csv(OUTPUT_ROOT / "paired_source_margins.csv", index=False)
    selfie_sensitivity = subset_selfie_sensitivity(predictions)
    selfie_sensitivity.to_csv(OUTPUT_ROOT / "selfie_device_mismatch_sensitivity.csv", index=False)

    plot_auc(metrics, OUTPUT_ROOT / "auc_comparison.png")
    plot_primary_deltas(comparisons, OUTPUT_ROOT / "primary_delta_auc.png")
    plot_pair_margins(pair_margins, OUTPUT_ROOT / "paired_margins.png")

    eligible_best = [
        "pad_single",
        "pad_unordered16",
        "pad_ordered",
        "prnu_aggregate_early",
        "prnu_temporal_ordered",
        "fusion_ordered_pad_aggregate_prnu",
    ]
    metric_index = metrics.set_index("model")
    best_model = max(eligible_best, key=lambda model: metric_index.loc[model, "AUC"])
    comparison_index = comparisons.set_index("comparison")
    summary = {
        "analysis_status": "retrospective_exploratory_after_prior_data_inspection",
        "evaluation_units": {
            "source_pairs": 29,
            "live_clips": 29,
            "physical_replay_clips": 29,
            "total_clips": 58,
            "recorder_components": 25,
            "outer_folds": 5,
        },
        "best_pre_specified_noncontrol_model": best_model,
        "best_pre_specified_noncontrol_display_name": MODEL_METADATA[best_model][0],
        "best_pre_specified_noncontrol_AUC": float(metric_index.loc[best_model, "AUC"]),
        "best_pre_specified_noncontrol_AUC_ci": [
            float(metric_index.loc[best_model, "AUC_ci_low"]),
            float(metric_index.loc[best_model, "AUC_ci_high"]),
        ],
        "primary_delta_order_AUC": float(
            comparison_index.loc["delta_order_pad", "delta_AUC"]
        ),
        "primary_delta_order_AUC_ci": [
            float(comparison_index.loc["delta_order_pad", "delta_AUC_ci_low"]),
            float(comparison_index.loc["delta_order_pad", "delta_AUC_ci_high"]),
        ],
        "primary_delta_order_supported": bool(
            comparison_index.loc[
                "delta_order_pad", "supported_positive_AUC_increment"
            ]
        ),
        "primary_delta_fusion_AUC": float(
            comparison_index.loc["delta_fusion_primary", "delta_AUC"]
        ),
        "primary_delta_fusion_AUC_ci": [
            float(comparison_index.loc["delta_fusion_primary", "delta_AUC_ci_low"]),
            float(comparison_index.loc["delta_fusion_primary", "delta_AUC_ci_high"]),
        ],
        "primary_delta_fusion_supported": bool(
            comparison_index.loc[
                "delta_fusion_primary", "supported_positive_AUC_increment"
            ]
        ),
        "zero_lag_posthoc_AUC": float(
            metric_index.loc["prnu_zero_lag_early_posthoc", "AUC"]
        ),
        "zero_lag_posthoc_pair_wins": int(
            metric_index.loc["prnu_zero_lag_early_posthoc", "paired_wins"]
        ),
        "selfie_declared_device_mismatch_source": SELFIE_DECLARED_DEVICE_MISMATCH,
        "fold_identity_audit_role_crossing_model_labels": int(len(fold_audit)),
        "claim_boundary": (
            "Retrospective same-session paired replay discrimination only; not "
            "cross-session camera authentication, general unseen-attack PAD, or liveness."
        ),
    }
    with (OUTPUT_ROOT / "summary.json").open("w") as handle:
        json.dump(json_ready(summary), handle, indent=2, sort_keys=True)

    provenance = {
        "analysis_script": str(Path(__file__)),
        "analysis_sha256": sha256_file(Path(__file__)),
        "seed": SEED,
        "shuffle_replicates": shuffles,
        "component_bootstrap_replicates": bootstraps,
        "inputs": {
            "pad_manifest": {"path": str(PAD_MANIFEST), "sha256": sha256_file(PAD_MANIFEST)},
            "pad_features": {"path": str(PAD_FEATURES), "sha256": sha256_file(PAD_FEATURES)},
            "pad_feature_meta": {
                "path": str(PAD_FEATURE_META),
                "sha256": sha256_file(PAD_FEATURE_META),
            },
            "prnu_manifest": {
                "path": str(PRNU_MANIFEST),
                "sha256": sha256_file(PRNU_MANIFEST),
            },
            "pad_extractor": {
                "path": str(PAD_ROOT / "src" / "pad_experiment.py"),
                "sha256": sha256_file(PAD_ROOT / "src" / "pad_experiment.py"),
            },
            "prnu_extractor": {
                "path": str(PRNU_ROOT / "video_continuity.py"),
                "sha256": sha256_file(PRNU_ROOT / "video_continuity.py"),
            },
        },
        "pad_shuffle_details": pad_details,
        "model_policy": {
            "base": "median imputation + standardization + fixed L2 logistic C=0.1",
            "training_weight": "each declared recorder component has equal total weight",
            "outer_score_normalization": "outer-training weighted mean and SD only",
            "fusion": (
                "four inner held-fold predictions train a two-input L2 logistic stack; "
                "outer test labels are never used"
            ),
            "metadata_as_predictor": False,
        },
        "uncertainty": {
            "unit": "declared recorder component",
            "components": 25,
            "replicates": bootstraps,
            "paired_sign_test": "exact two-sided binomial sign test over source margins",
        },
        "limitations": [
            "The data were inspected in prior PHYSRES analyses; all inference is exploratory.",
            "Early-video enrollment and late-live probe share one video/session.",
            "The 25 components use role-qualified metadata identities and model labels, not serial device IDs.",
            "One selfie has EXIF device metadata inconsistent with the declared live phone; a 28-source sensitivity is exported.",
            "Selfie and video streams can differ in scale, crop, stabilization, and camera branch.",
            "Only one native video/session per capture device is available.",
        ],
    }
    with (OUTPUT_ROOT / "provenance.json").open("w") as handle:
        json.dump(json_ready(provenance), handle, indent=2, sort_keys=True)
    return summary


def self_test() -> None:
    labels = np.asarray([0, 0, 1, 1])
    scores = np.asarray([0.1, 0.4, 0.3, 0.8])
    replay = scores[labels == 1]
    live = scores[labels == 0]
    matrix = (replay[:, None] > live[None, :]).astype(float)
    matrix += 0.5 * (replay[:, None] == live[None, :])
    assert np.isclose(matrix.mean(), roc_auc_score(labels, scores))
    tiny = pd.DataFrame(
        {
            "recorder_component": ["a", "a", "b", "b"],
            "label": labels,
        }
    )
    assert np.isclose(component_balanced_weights(tiny).sum(), 4.0)
    print("PHYSRES7 self-test: PASS")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shuffles", type=int, default=DEFAULT_SHUFFLES)
    parser.add_argument("--bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--force-pad", action="store_true")
    parser.add_argument("--force-selfie", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.shuffles < 2:
        raise ValueError("--shuffles must be at least 2")
    if args.bootstraps < 100:
        raise ValueError("--bootstraps must be at least 100")
    summary = run_experiment(
        shuffles=args.shuffles,
        bootstraps=args.bootstraps,
        force_pad=args.force_pad,
        force_selfie=args.force_selfie,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
