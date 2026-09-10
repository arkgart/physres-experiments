#!/usr/bin/env python3
"""Independent, fail-closed audit of the PHYSRES4 Arm-A result bundle.

The verifier does not import ``run_replication.py`` and does not trust derived
tables in ``summary.json``.  It recomputes ranks, metrics, stress aggregation,
bootstrap replicates, confidence bounds, gates, and decisions from the saved
pair scores and spatial-control rows.

The default invocation refuses to inspect partial output: if ``summary.json``
does not yet exist it exits with code 3.  ``result_audit.json`` is written
atomically *only* after every check passes.  A failed audit leaves no audit
JSON behind.

Usage::

    python3 verify_results.py --self-test
    python3 verify_results.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "prnu_bench_20"
ARTIFACT_ROOT = ROOT / "artifacts" / "prnu_bench_20"
CONFIG_PATH = ROOT / "locked_replication_config.json"
MANIFEST_PATH = DATA_ROOT / "manifest.json"
WEIGHTS_PATH = ROOT / "frozen_weights.json"
RUNNER_PATH = ROOT / "run_replication.py"
SUMMARY_PATH = ARTIFACT_ROOT / "summary.json"
AUDIT_PATH = ARTIFACT_ROOT / "result_audit.json"
FEATURE_CACHE_PATH = ARTIFACT_ROOT / "feature_cache.npz"
PREREGISTRATION_PATH = ROOT / "preregistration_draft.md"
AMENDMENT_PATH = ROOT / "outcome_blind_amendment.md"
FFMPEG_PATH = Path(
    "/Users/rick/Downloads/physres2_real_pad/vendor/imageio_ffmpeg/binaries/"
    "ffmpeg-macos-aarch64-v7.1"
)
CHI_MANIFEST_PATH = Path(
    "/Users/rick/Downloads/physres1_pilot/data/chi_iso_subset_manifest.csv"
)
CHI_CACHE_PATH = Path("/Users/rick/Downloads/physres1_pilot/results/feature_cache.npz")
PHYSRES3_SOURCE_PATH = Path(
    "/Users/rick/Downloads/physres3_prnu_heat_transfer/prnu_heat_experiment.py"
)
PRNU_VENDOR_PATH = Path(
    "/Users/rick/Downloads/physres1_pilot/vendor/prnu-python/prnu/functions.py"
)
FREEZE_SCRIPT_PATH = ROOT / "freeze_weights.py"

PROTOCOL_ID = "PHYSRES4-PRNUBENCH-R1"
APPROVED_RUNNER_SHA256 = "cc15b02ce212b2504de028b65810c6e72de476b3cfba8aec2f2cbaaa6d376777"
LOCKED_CONFIG_SHA256 = "66a68aaa6761e6b0837d3b657a1ca9f4dedd1def6f0fc5e113e5561314f3cfcc"
LOCKED_MANIFEST_SHA256 = "9f264387655e9f895195e703e2bba1ce9a06dfa1fae4a4fc9e492a5a7c66f84e"
FROZEN_WEIGHTS_SHA256 = "f86e0d592445bc1151bdaba2628c15861b76ed25b7fc6651e70ee2c3bdd45199"

SENSORS = (
    "camera_2",
    "camera_3",
    "camera_4",
    "camera_5",
    "camera_6",
    "camera_8",
    "camera_9",
    "camera_11",
    "camera_13",
    "camera_15",
    "camera_16",
    "camera_22",
    "camera_23",
    "camera_25",
    "camera_26",
    "camera_27",
    "camera_30",
    "camera_32",
    "camera_33",
    "camera_35",
)
TRUST_SENSORS = set(SENSORS[:7])
HAMA_SENSORS = set(SENSORS[7:])
METHODS = ("classic_ncc", "empirical_cutoff", "gaussian_weighting")
ADAPTIVE_METHODS = ("gaussian_weighting", "empirical_cutoff")
CONDITIONS = (
    "clean",
    "jpeg70",
    "jpeg30",
    "h264_crf23",
    "h264_crf35",
    "crop80",
    "scale50",
)
STRESS_CONDITIONS = CONDITIONS[1:]
FAMILIES = {
    "jpeg": ("jpeg70", "jpeg30"),
    "h264": ("h264_crf23", "h264_crf35"),
    "crop": ("crop80",),
    "scale": ("scale50",),
}
SHIFT_NULLS = {
    (37, 53),
    (37, -53),
    (-37, 53),
    (-37, -53),
    (73, 29),
    (73, -29),
    (-73, 29),
    (-73, -29),
}
SEED = 20260814
BOOTSTRAPS = 20_000
EXPECTED_QUERY_COUNT = 80
EXPECTED_PAIR_SCORE_ROWS = 33_600
EXPECTED_QUERY_METRIC_ROWS = 1_680
EXPECTED_BOOTSTRAP_ROWS = 40_000
EXPECTED_SPATIAL_ROWS = 1_920
EXPECTED_PROVENANCE_ROWS = 560
ABS_TOL = 2e-12
REL_TOL = 2e-12

CSV_SCHEMAS: dict[str, set[str]] = {
    "pair_scores.csv": {
        "query",
        "query_index",
        "query_sensor",
        "condition",
        "method",
        "target_sensor",
        "is_true",
        "same_model",
        "score",
    },
    "query_metrics.csv": {
        "query",
        "query_sensor",
        "query_index",
        "condition",
        "method",
        "rank",
        "rank1",
        "reciprocal_rank",
    },
    "method_metrics.csv": {
        "condition",
        "method",
        "device_macro_rank1",
        "device_macro_mrr",
        "same_model_device_macro_rank1",
        "same_model_device_macro_mrr",
        "same_model_pair_auc",
        "n_sensors",
        "n_queries",
    },
    "sensor_stress_metrics.csv": {
        "query_sensor",
        "method",
        "stress_macro_rank1",
    },
    "family_metrics.csv": {"family", "method", "rank1"},
    "spatial_falsification.csv": {
        "query",
        "query_sensor",
        "method",
        "dy",
        "dx",
        "support_fraction",
        "aligned",
        "shifted",
        "aligned_minus_shifted",
    },
    "transform_provenance.csv": {
        "query",
        "query_sensor",
        "condition",
        "decoded_pixel_sha256",
        "derivative_file_sha256",
    },
    "paired_device_bootstrap_summary.csv": {
        "method",
        "stress_delta",
        "stress_delta_lo95",
        "stress_delta_hi95",
        "stress_delta_one_sided_lo97p5",
        "clean_delta",
        "clean_delta_lo95",
        "clean_delta_hi95",
        "aligned_minus_shifted",
        "aligned_minus_shifted_lo95",
        "aligned_minus_shifted_hi95",
    },
    "paired_device_bootstrap_replicates.csv": {
        "replicate",
        "method",
        "stress_delta",
        "clean_delta",
        "aligned_minus_shifted",
    },
}


class AuditFailure(RuntimeError):
    """Raised when a confirmatory result-bundle invariant is violated."""


class Auditor:
    def __init__(self) -> None:
        self.checks: list[str] = []

    def require(self, condition: bool, message: str) -> None:
        if not bool(condition):
            raise AuditFailure(message)
        self.checks.append(message)

    def equal(self, actual: Any, expected: Any, label: str) -> None:
        if actual != expected:
            raise AuditFailure(f"{label}: expected {expected!r}, got {actual!r}")
        self.checks.append(label)

    def close(self, actual: float, expected: float, label: str) -> None:
        if not math.isfinite(float(actual)) or not math.isfinite(float(expected)):
            raise AuditFailure(f"{label}: nonfinite value {actual!r}/{expected!r}")
        if not math.isclose(
            float(actual), float(expected), rel_tol=REL_TOL, abs_tol=ABS_TOL
        ):
            raise AuditFailure(f"{label}: expected {expected:.17g}, got {actual:.17g}")
        self.checks.append(label)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AuditFailure(f"{path} must contain one JSON object")
    return value


def require_exact_columns(audit: Auditor, frame: pd.DataFrame, name: str) -> None:
    audit.equal(set(frame.columns), CSV_SCHEMAS[name], f"{name} exact columns")
    forbidden_fragments = ("exclu", "drop", "omit", "outlier", "posthoc")
    suspicious = [
        column
        for column in frame.columns
        if any(fragment in column.lower() for fragment in forbidden_fragments)
    ]
    audit.equal(suspicious, [], f"{name} has no exclusion/post-hoc columns")


def require_finite(audit: Auditor, frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        audit.require(np.isfinite(values).all(), f"{label}.{column} finite")


def compare_frames(
    audit: Auditor,
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: list[str],
    numeric: list[str],
    exact: list[str],
    label: str,
) -> None:
    audit.equal(len(actual), len(expected), f"{label} row count")
    actual_sorted = actual.sort_values(keys, kind="mergesort").reset_index(drop=True)
    expected_sorted = expected.sort_values(keys, kind="mergesort").reset_index(drop=True)
    for column in keys + exact:
        left = actual_sorted[column].astype(str).to_numpy()
        right = expected_sorted[column].astype(str).to_numpy()
        if not np.array_equal(left, right):
            mismatch = int(np.flatnonzero(left != right)[0])
            raise AuditFailure(
                f"{label}.{column}: mismatch at sorted row {mismatch}: "
                f"{left[mismatch]!r} != {right[mismatch]!r}"
            )
        audit.checks.append(f"{label}.{column} exact")
    for column in numeric:
        left = pd.to_numeric(actual_sorted[column], errors="raise").to_numpy(dtype=float)
        right = pd.to_numeric(expected_sorted[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise AuditFailure(f"{label}.{column}: nonfinite value")
        if not np.allclose(left, right, rtol=REL_TOL, atol=ABS_TOL):
            differences = np.abs(left - right)
            mismatch = int(np.argmax(differences))
            raise AuditFailure(
                f"{label}.{column}: max mismatch {differences[mismatch]:.17g} at "
                f"sorted row {mismatch}; {left[mismatch]:.17g} != {right[mismatch]:.17g}"
            )
        audit.checks.append(f"{label}.{column} within strict tolerance")


def conservative_rank(group: pd.DataFrame) -> tuple[int, float]:
    labels = group["is_true"].to_numpy(dtype=int)
    scores = group["score"].to_numpy(dtype=float)
    if len(scores) == 0 or not np.isfinite(scores).all():
        raise AuditFailure("rank input is empty or nonfinite")
    true = scores[labels == 1]
    if len(true) != 1:
        raise AuditFailure("rank input must contain exactly one true target")
    true_score = float(true[0])
    rank = int(np.sum(scores > true_score) + np.sum(scores == true_score))
    if rank < 1 or rank > len(scores):
        raise AuditFailure(f"invalid conservative rank {rank}")
    return rank, 1.0 / rank


def count_strict_top_ties(pair_scores: pd.DataFrame) -> int:
    """Count query-condition-method groups whose maximum score is non-unique."""
    required = {"query", "condition", "method", "score"}
    missing = required.difference(pair_scores.columns)
    if missing:
        raise AuditFailure(f"top-tie input missing columns: {sorted(missing)}")
    scores = pd.to_numeric(pair_scores["score"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise AuditFailure("top-tie input contains nonfinite scores")
    grouped = pair_scores.groupby(["query", "condition", "method"], sort=False)["score"]
    return int(
        grouped.apply(
            lambda values: int(np.sum(values.to_numpy(dtype=float) == float(values.max())) > 1)
        ).sum()
    )


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all() or not set(np.unique(labels)).issubset({0, 1}):
        raise AuditFailure("invalid AUC input")
    positives = labels == 1
    n_positive = int(positives.sum())
    n_negative = int((~positives).sum())
    if n_positive == 0 or n_negative == 0:
        raise AuditFailure("AUC requires both classes")
    ranks = pd.Series(scores).rank(method="average").to_numpy(dtype=float)
    return float(
        (ranks[positives].sum() - n_positive * (n_positive + 1) / 2.0)
        / (n_positive * n_negative)
    )


def query_manifest_maps(manifest: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], set[str]]:
    query_sensor: dict[str, str] = {}
    query_hash: dict[str, str] = {}
    references: set[str] = set()
    for entry in manifest["files"]:
        path = str(entry["repo_path"])
        if entry["role"] == "query":
            if path in query_sensor:
                raise AuditFailure(f"duplicate query manifest path {path}")
            query_sensor[path] = str(entry["sensor"])
            query_hash[path] = str(entry["sha256"])
        elif entry["role"] == "reference":
            references.add(path)
        else:
            raise AuditFailure(f"unexpected manifest role {entry['role']!r}")
    return query_sensor, query_hash, references


def verify_recorded_hashes(
    audit: Auditor,
    config: dict[str, Any],
    manifest: dict[str, Any],
    frozen: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    audit.equal(sha256_file(CONFIG_PATH), LOCKED_CONFIG_SHA256, "locked config immutable hash")
    audit.equal(sha256_file(MANIFEST_PATH), LOCKED_MANIFEST_SHA256, "locked manifest immutable hash")
    audit.equal(sha256_file(WEIGHTS_PATH), FROZEN_WEIGHTS_SHA256, "frozen weights immutable hash")
    audit.equal(sha256_file(RUNNER_PATH), APPROVED_RUNNER_SHA256, "approved runner immutable hash")
    audit.equal(manifest["locked_config_sha256"], LOCKED_CONFIG_SHA256, "manifest config hash")

    summary_hashes = summary.get("hashes")
    if not isinstance(summary_hashes, dict):
        raise AuditFailure("summary.hashes must be an object")
    direct_summary_hashes = {
        "locked_config_sha256": CONFIG_PATH,
        "input_manifest_sha256": MANIFEST_PATH,
        "frozen_weights_sha256": WEIGHTS_PATH,
        "analysis_script_sha256": RUNNER_PATH,
        "feature_cache_sha256": FEATURE_CACHE_PATH,
        "ffmpeg_binary_sha256": FFMPEG_PATH,
        "prnu_vendor_functions_sha256": PRNU_VENDOR_PATH,
        "preregistration_current_sha256": PREREGISTRATION_PATH,
        "outcome_blind_amendment_sha256": AMENDMENT_PATH,
    }
    audit.equal(
        set(summary_hashes) - {"result_artifacts"},
        set(direct_summary_hashes),
        "summary direct hash keys",
    )
    for key, path in direct_summary_hashes.items():
        audit.require(path.is_file(), f"hash target exists: {key}")
        audit.equal(summary_hashes[key], sha256_file(path), f"summary hash {key}")

    artifact_hashes = summary_hashes.get("result_artifacts")
    if not isinstance(artifact_hashes, dict):
        raise AuditFailure("summary.hashes.result_artifacts must be an object")
    audit.equal(set(artifact_hashes), set(CSV_SCHEMAS), "result artifact hash keys")
    for name in sorted(CSV_SCHEMAS):
        audit.equal(artifact_hashes[name], sha256_file(ARTIFACT_ROOT / name), f"result hash {name}")

    frozen_hashes = frozen.get("hashes")
    if not isinstance(frozen_hashes, dict):
        raise AuditFailure("frozen_weights.hashes must be an object")
    frozen_targets = {
        "locked_config_sha256": CONFIG_PATH,
        "input_manifest_sha256": MANIFEST_PATH,
        "chi_manifest_sha256": CHI_MANIFEST_PATH,
        "chi_cache_sha256": CHI_CACHE_PATH,
        "physres3_definition_source_sha256": PHYSRES3_SOURCE_PATH,
        "prnu_vendor_functions_sha256": PRNU_VENDOR_PATH,
        "freeze_script_sha256_before_output": FREEZE_SCRIPT_PATH,
    }
    audit.equal(set(frozen_hashes), set(frozen_targets), "frozen-weight recorded hash keys")
    for key, path in frozen_targets.items():
        audit.require(path.is_file(), f"frozen-weight hash target exists: {key}")
        audit.equal(frozen_hashes[key], sha256_file(path), f"frozen-weight hash {key}")

    audit.equal(config["protocol_id"], PROTOCOL_ID, "config protocol ID")
    audit.equal(manifest["protocol_id"], PROTOCOL_ID, "manifest protocol ID")
    audit.equal(frozen["protocol_id"], PROTOCOL_ID, "weights protocol ID")
    audit.equal(summary["protocol_id"], PROTOCOL_ID, "summary protocol ID")


def verify_payload_manifest(audit: Auditor, config: dict[str, Any], manifest: dict[str, Any]) -> None:
    audit.equal(tuple(config["dataset"]["confirmatory_sensors"]), SENSORS, "locked sensor order")
    audit.equal(int(manifest["file_count"]), 180, "manifest file count header")
    files = manifest["files"]
    audit.equal(len(files), 180, "manifest payload count")
    audit.equal(sum(int(entry["bytes"]) for entry in files), int(manifest["total_bytes"]), "manifest byte sum")
    seen: set[str] = set()
    by_sensor_role: dict[tuple[str, str], int] = {}
    for entry in files:
        path_text = str(entry["repo_path"])
        audit.require(path_text not in seen, f"unique manifest path {path_text}")
        seen.add(path_text)
        sensor = str(entry["sensor"])
        role = str(entry["role"])
        audit.require(sensor in SENSORS, f"manifest sensor allowed: {sensor}")
        expected_view = "view_1" if role == "reference" else "view_2"
        audit.equal(entry["view"], expected_view, f"manifest view {path_text}")
        audit.equal(entry["local_path"], path_text, f"manifest local/repo path {path_text}")
        by_sensor_role[(sensor, role)] = by_sensor_role.get((sensor, role), 0) + 1
        payload = DATA_ROOT / path_text
        audit.require(payload.is_file(), f"payload exists {path_text}")
        audit.equal(payload.stat().st_size, int(entry["bytes"]), f"payload bytes {path_text}")
        audit.equal(sha256_file(payload), entry["sha256"], f"payload SHA-256 {path_text}")
    for sensor in SENSORS:
        audit.equal(by_sensor_role.get((sensor, "reference"), 0), 5, f"{sensor} reference count")
        audit.equal(by_sensor_role.get((sensor, "query"), 0), 4, f"{sensor} query count")


def verify_config_weights_summary_labels(
    audit: Auditor,
    config: dict[str, Any],
    frozen: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    audit.equal(tuple(config["conditions"]), CONDITIONS, "config condition order")
    audit.equal(tuple(config["endpoint"]["stress_conditions"]), STRESS_CONDITIONS, "six stress conditions")
    audit.equal(int(config["bootstrap"]["replicates"]), BOOTSTRAPS, "locked bootstrap count")
    audit.equal(int(config["bootstrap"]["seed"]), SEED, "locked bootstrap seed")
    audit.equal(int(config["seed"]), SEED, "locked analysis seed")
    audit.equal(config["bootstrap"]["cluster"], "physical sensor", "bootstrap cluster label")
    audit.equal(bool(config["bootstrap"]["paired_across_methods"]), True, "paired method bootstrap")
    audit.equal(config["methods"]["baseline"], "classic_ncc", "baseline method label")
    audit.equal(config["methods"]["primary"], "gaussian_weighting", "primary method label")
    audit.equal(config["methods"]["secondary_confirmatory"], "empirical_cutoff", "secondary method label")

    audit.equal(frozen["status"], "FROZEN_BEFORE_PHYSRES4_QUERY_SCORING", "frozen status")
    audit.equal(frozen["future_test_payloads_opened"], False, "weights frozen before payload access")
    audit.equal(tuple(frozen["conditions"]), CONDITIONS, "weights condition order")
    audit.equal(set(frozen["weights"]), set(CONDITIONS), "weight condition set")
    for condition in CONDITIONS:
        block = frozen["weights"][condition]
        for method in METHODS:
            vector = np.asarray(block[method], dtype=float)
            audit.equal(vector.shape, (20,), f"{condition}/{method} weight shape")
            audit.require(np.isfinite(vector).all(), f"{condition}/{method} weights finite")

    audit.equal(summary["status"], "COMPLETE_DISTINCT_VIEW_UNSEEN_DEVICE_REPLICATION", "summary claim status")
    audit.equal(summary["primary_method"], "gaussian_weighting", "summary primary label")
    audit.equal(summary["secondary_confirmatory_method"], "empirical_cutoff", "summary secondary label")
    audit.equal(summary["baseline_method"], "classic_ncc", "summary baseline label")
    audit.equal(tuple(summary["conditions"]), CONDITIONS, "summary condition set/order")
    audit.equal(int(summary["bootstrap_replicates"]), BOOTSTRAPS, "summary bootstrap count")
    audit.equal(int(summary["bootstrap_seed"]), SEED, "summary bootstrap seed")
    audit.equal(summary["claim_boundary"], config["dataset"]["claim_boundary"], "summary claim boundary")
    audit.equal(summary["unavailable_conditions"], config["unavailable_confirmatory_conditions"], "unavailable-condition boundary")
    audit.require("not native moving-video" in summary["h264_boundary"], "H.264 claim is limited")
    audit.equal(
        summary["stress_aggregation"],
        "Equal weight to each sensor and each of six stress conditions.",
        "stress aggregation label",
    )
    semantics = summary["method_semantics"]
    audit.equal(set(semantics), set(METHODS), "method semantics set")
    audit.require("Direct globally centered spatial NCC" in semantics["classic_ncc"], "classic semantics label")
    for method in ("empirical_cutoff", "gaussian_weighting"):
        audit.require("individually normalized radial-band NCC" in semantics[method], f"{method} semantics label")


def load_result_csvs(audit: Auditor) -> dict[str, pd.DataFrame]:
    actual_csvs = {path.name for path in ARTIFACT_ROOT.glob("*.csv")}
    audit.equal(actual_csvs, set(CSV_SCHEMAS), "exact result CSV set")
    frames: dict[str, pd.DataFrame] = {}
    for name in sorted(CSV_SCHEMAS):
        frame = pd.read_csv(ARTIFACT_ROOT / name)
        require_exact_columns(audit, frame, name)
        frames[name] = frame
    return frames


def verify_pair_tensor(
    audit: Auditor,
    pair: pd.DataFrame,
    query_sensor_map: dict[str, str],
) -> None:
    audit.equal(len(pair), EXPECTED_PAIR_SCORE_ROWS, "pair-score tensor rows")
    audit.equal(set(pair["method"]), set(METHODS), "pair-score method set")
    audit.equal(set(pair["condition"]), set(CONDITIONS), "pair-score condition set")
    audit.equal(set(pair["query_sensor"]), set(SENSORS), "pair-score query sensors")
    audit.equal(set(pair["target_sensor"]), set(SENSORS), "pair-score gallery sensors")
    audit.equal(set(pair["query"]), set(query_sensor_map), "pair-score query paths")
    audit.equal(pair["query"].nunique(), EXPECTED_QUERY_COUNT, "pair-score unique queries")
    require_finite(audit, pair, ["score", "query_index", "is_true", "same_model"], "pair_scores")
    audit.require(pair["is_true"].isin([0, 1]).all(), "pair-score truth values binary")
    audit.require(pair["same_model"].isin([0, 1]).all(), "pair-score model values binary")

    mapped_sensor = pair["query"].map(query_sensor_map)
    audit.require(mapped_sensor.notna().all(), "all score queries resolve in manifest")
    audit.require((mapped_sensor == pair["query_sensor"]).all(), "score query sensor matches manifest")
    expected_true = (pair["query_sensor"] == pair["target_sensor"]).astype(int)
    audit.require((expected_true == pair["is_true"].astype(int)).all(), "is_true recomputed exactly")
    expected_same_model = np.asarray(
        [
            int((query in TRUST_SENSORS) == (target in TRUST_SENSORS))
            for query, target in zip(pair["query_sensor"], pair["target_sensor"], strict=True)
        ]
    )
    audit.require(np.array_equal(expected_same_model, pair["same_model"].to_numpy(dtype=int)), "same_model recomputed exactly")

    keys = ["query", "condition", "method"]
    grouped = pair.groupby(keys, sort=False)
    audit.equal(grouped.ngroups, EXPECTED_QUERY_METRIC_ROWS, "pair-score query/condition/method groups")
    audit.require((grouped.size() == 20).all(), "every score group has full 20-device gallery")
    audit.require((grouped["target_sensor"].nunique() == 20).all(), "every gallery has 20 unique targets")
    audit.require((grouped["is_true"].sum() == 1).all(), "every gallery has exactly one true target")
    per_sensor_queries = pair[["query_sensor", "query"]].drop_duplicates().groupby("query_sensor").size()
    audit.require((per_sensor_queries.reindex(SENSORS) == 4).all(), "every sensor contributes four queries")


def recompute_query_metrics(pair: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["query", "query_sensor", "query_index", "condition", "method"]
    for values, group in pair.groupby(keys, sort=False):
        rank, reciprocal_rank = conservative_rank(group)
        rows.append(
            {
                "query": values[0],
                "query_sensor": values[1],
                "query_index": values[2],
                "condition": values[3],
                "method": values[4],
                "rank": rank,
                "rank1": int(rank == 1),
                "reciprocal_rank": reciprocal_rank,
            }
        )
    return pd.DataFrame(rows)


def recompute_method_metrics(pair: pd.DataFrame, query_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (condition, method), group in query_metrics.groupby(["condition", "method"], sort=False):
        sensor = group.groupby("query_sensor").agg(
            rank1=("rank1", "mean"), mrr=("reciprocal_rank", "mean")
        )
        same_pairs = pair[
            (pair["condition"] == condition)
            & (pair["method"] == method)
            & (pair["same_model"] == 1)
        ]
        same_query_rows: list[dict[str, Any]] = []
        for (query, query_sensor), candidates in same_pairs.groupby(
            ["query", "query_sensor"], sort=False
        ):
            rank, rr = conservative_rank(candidates)
            same_query_rows.append(
                {"query": query, "query_sensor": query_sensor, "rank1": int(rank == 1), "mrr": rr}
            )
        same_query = pd.DataFrame(same_query_rows)
        same_sensor = same_query.groupby("query_sensor").agg(
            rank1=("rank1", "mean"), mrr=("mrr", "mean")
        )
        rows.append(
            {
                "condition": condition,
                "method": method,
                "device_macro_rank1": float(sensor["rank1"].mean()),
                "device_macro_mrr": float(sensor["mrr"].mean()),
                "same_model_device_macro_rank1": float(same_sensor["rank1"].mean()),
                "same_model_device_macro_mrr": float(same_sensor["mrr"].mean()),
                "same_model_pair_auc": binary_auc(
                    same_pairs["is_true"].to_numpy(dtype=int),
                    same_pairs["score"].to_numpy(dtype=float),
                ),
                "n_sensors": int(sensor.shape[0]),
                "n_queries": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def recompute_sensor_stress(query_metrics: pd.DataFrame) -> pd.DataFrame:
    stress = query_metrics[query_metrics["condition"].isin(STRESS_CONDITIONS)].copy()
    by_condition = (
        stress.groupby(["query_sensor", "method", "condition"], as_index=False)["rank1"].mean()
    )
    return (
        by_condition.groupby(["query_sensor", "method"], as_index=False)["rank1"]
        .mean()
        .rename(columns={"rank1": "stress_macro_rank1"})
    )


def recompute_family_metrics(query_metrics: pd.DataFrame) -> pd.DataFrame:
    condition_family = {
        condition: family for family, levels in FAMILIES.items() for condition in levels
    }
    frame = query_metrics[query_metrics["condition"].isin(condition_family)].copy()
    frame["family"] = frame["condition"].map(condition_family)
    by_sensor = (
        frame.groupby(["family", "method", "query_sensor"], as_index=False)["rank1"].mean()
    )
    return by_sensor.groupby(["family", "method"], as_index=False)["rank1"].mean()


def verify_spatial(
    audit: Auditor,
    spatial: pd.DataFrame,
    query_sensor_map: dict[str, str],
    summary: dict[str, Any],
) -> None:
    audit.equal(len(spatial), EXPECTED_SPATIAL_ROWS, "spatial-control row count")
    audit.equal(set(spatial["query"]), set(query_sensor_map), "spatial query set")
    audit.equal(set(spatial["method"]), set(METHODS), "spatial method set")
    shifts = set(zip(spatial["dy"].astype(int), spatial["dx"].astype(int), strict=True))
    audit.equal(shifts, SHIFT_NULLS, "eight fixed spatial shifts")
    require_finite(
        audit,
        spatial,
        ["dy", "dx", "support_fraction", "aligned", "shifted", "aligned_minus_shifted"],
        "spatial",
    )
    mapped = spatial["query"].map(query_sensor_map)
    audit.require((mapped == spatial["query_sensor"]).all(), "spatial query sensor matches manifest")
    groups = spatial.groupby(["query", "method"], sort=False)
    audit.equal(groups.ngroups, EXPECTED_QUERY_COUNT * len(METHODS), "spatial query/method groups")
    audit.require((groups.size() == len(SHIFT_NULLS)).all(), "each query/method has eight shifts")
    unique_shifts = groups.apply(
        lambda group: len(set(zip(group["dy"].astype(int), group["dx"].astype(int), strict=True))),
        include_groups=False,
    )
    audit.require((unique_shifts == 8).all(), "each spatial group has the complete unique shift set")
    expected_delta = spatial["aligned"].to_numpy(float) - spatial["shifted"].to_numpy(float)
    audit.require(
        np.allclose(
            spatial["aligned_minus_shifted"].to_numpy(float),
            expected_delta,
            rtol=REL_TOL,
            atol=ABS_TOL,
        ),
        "spatial deltas equal aligned minus shifted",
    )
    height = 1080
    width = 1920
    expected_support = np.asarray(
        [
            ((height - abs(int(dy))) * (width - abs(int(dx)))) / (height * width)
            for dy, dx in zip(spatial["dy"], spatial["dx"], strict=True)
        ]
    )
    audit.require(
        np.allclose(spatial["support_fraction"], expected_support, rtol=REL_TOL, atol=ABS_TOL),
        "spatial support fractions prove common non-wrapping crop sizes",
    )
    audit.equal(
        summary["spatial_control"],
        "Eight fixed displacements, each compared with its aligned control on identical non-wrapping common support.",
        "summary spatial-control claim",
    )


def verify_transform_provenance(
    audit: Auditor,
    provenance: pd.DataFrame,
    query_sensor_map: dict[str, str],
    query_hash_map: dict[str, str],
) -> None:
    audit.equal(len(provenance), EXPECTED_PROVENANCE_ROWS, "transform provenance row count")
    audit.equal(set(provenance["query"]), set(query_sensor_map), "provenance query set")
    audit.equal(set(provenance["condition"]), set(CONDITIONS), "provenance condition set")
    audit.equal(
        provenance.groupby(["query", "condition"]).size().eq(1).all(),
        True,
        "one provenance row per query/condition",
    )
    mapped = provenance["query"].map(query_sensor_map)
    audit.require((mapped == provenance["query_sensor"]).all(), "provenance query sensor matches manifest")
    for column in ("decoded_pixel_sha256", "derivative_file_sha256"):
        audit.require(provenance[column].map(is_sha256).all(), f"{column} contains nonempty SHA-256 values")
    clean = provenance[provenance["condition"] == "clean"]
    expected_clean_hash = clean["query"].map(query_hash_map)
    audit.require(
        (clean["derivative_file_sha256"] == expected_clean_hash).all(),
        "clean derivative hashes equal original manifest payload hashes",
    )


def recompute_bootstrap(
    sensor_stress: pd.DataFrame,
    query_metrics: pd.DataFrame,
    spatial: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stress_pivot = sensor_stress.pivot(
        index="query_sensor", columns="method", values="stress_macro_rank1"
    )
    clean = (
        query_metrics[query_metrics["condition"] == "clean"]
        .groupby(["query_sensor", "method"])["rank1"]
        .mean()
        .unstack()
        .reindex(stress_pivot.index)
    )
    shift = (
        spatial.groupby(["query_sensor", "method"])["aligned_minus_shifted"]
        .mean()
        .unstack()
        .reindex(stress_pivot.index)
    )
    if stress_pivot.shape != (20, 3) or clean.shape != (20, 3) or shift.shape != (20, 3):
        raise AuditFailure("bootstrap pivot cardinality mismatch")
    if stress_pivot.isna().any().any() or clean.isna().any().any() or shift.isna().any().any():
        raise AuditFailure("bootstrap pivot contains missing values")

    rng = np.random.default_rng(SEED)
    selected = rng.integers(0, len(stress_pivot), size=(BOOTSTRAPS, len(stress_pivot)))
    replicate_values: dict[str, dict[str, np.ndarray]] = {}
    for method in ADAPTIVE_METHODS:
        stress_difference = (
            stress_pivot[method] - stress_pivot["classic_ncc"]
        ).to_numpy(dtype=float)
        clean_difference = (clean[method] - clean["classic_ncc"]).to_numpy(dtype=float)
        shift_value = shift[method].to_numpy(dtype=float)
        replicate_values[method] = {
            "stress_delta": stress_difference[selected].mean(axis=1),
            "clean_delta": clean_difference[selected].mean(axis=1),
            "aligned_minus_shifted": shift_value[selected].mean(axis=1),
        }

    replicate_rows: list[dict[str, Any]] = []
    for replicate in range(BOOTSTRAPS):
        for method in ADAPTIVE_METHODS:
            replicate_rows.append(
                {
                    "replicate": replicate,
                    "method": method,
                    "stress_delta": float(replicate_values[method]["stress_delta"][replicate]),
                    "clean_delta": float(replicate_values[method]["clean_delta"][replicate]),
                    "aligned_minus_shifted": float(
                        replicate_values[method]["aligned_minus_shifted"][replicate]
                    ),
                }
            )
    replicates = pd.DataFrame(replicate_rows)

    summary_rows: list[dict[str, Any]] = []
    for method in ADAPTIVE_METHODS:
        stress_difference = (
            stress_pivot[method] - stress_pivot["classic_ncc"]
        ).to_numpy(dtype=float)
        clean_difference = (clean[method] - clean["classic_ncc"]).to_numpy(dtype=float)
        shift_value = shift[method].to_numpy(dtype=float)
        stress_draws = replicate_values[method]["stress_delta"]
        clean_draws = replicate_values[method]["clean_delta"]
        shift_draws = replicate_values[method]["aligned_minus_shifted"]
        summary_rows.append(
            {
                "method": method,
                "stress_delta": float(stress_difference.mean()),
                "stress_delta_lo95": float(np.quantile(stress_draws, 0.025)),
                "stress_delta_hi95": float(np.quantile(stress_draws, 0.975)),
                "stress_delta_one_sided_lo97p5": float(np.quantile(stress_draws, 0.025)),
                "clean_delta": float(clean_difference.mean()),
                "clean_delta_lo95": float(np.quantile(clean_draws, 0.025)),
                "clean_delta_hi95": float(np.quantile(clean_draws, 0.975)),
                "aligned_minus_shifted": float(shift_value.mean()),
                "aligned_minus_shifted_lo95": float(np.quantile(shift_draws, 0.025)),
                "aligned_minus_shifted_hi95": float(np.quantile(shift_draws, 0.975)),
            }
        )
    return pd.DataFrame(summary_rows), replicates


def recompute_gates_decisions(
    config: dict[str, Any],
    method_metrics: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    query_metrics: pd.DataFrame,
) -> tuple[dict[str, dict[str, bool]], dict[str, str]]:
    condition = method_metrics[
        method_metrics["condition"].isin(STRESS_CONDITIONS)
    ].pivot(index="condition", columns="method", values="device_macro_rank1")
    gates: dict[str, dict[str, bool]] = {}
    for method in ADAPTIVE_METHODS:
        row = bootstrap_summary[bootstrap_summary["method"] == method].iloc[0]
        condition_delta = condition[method] - condition["classic_ncc"]
        gates[method] = {
            "stress_delta_ge_0p05": bool(
                row["stress_delta"] >= float(config["decision_gates"]["primary_delta_at_least"])
            ),
            "stress_delta_ci_low_gt_zero": bool(
                row["stress_delta_one_sided_lo97p5"]
                > float(config["decision_gates"]["primary_ci_low_greater_than"])
            ),
            "clean_delta_ge_minus_0p01": bool(
                row["clean_delta"] >= float(config["decision_gates"]["clean_delta_at_least"])
            ),
            "no_stress_condition_delta_below_minus_0p05": bool(
                condition_delta.min()
                >= float(config["decision_gates"]["no_stress_condition_delta_below"])
            ),
            "aligned_shift_ci_low_gt_zero": bool(
                row["aligned_minus_shifted_lo95"]
                > float(config["decision_gates"]["aligned_shift_control_ci_low_greater_than"])
            ),
            "minimum_20_sensors": bool(
                query_metrics["query_sensor"].nunique()
                >= int(config["decision_gates"]["minimum_valid_sensors"])
            ),
        }
    decisions = {
        method: "GO-ARM-A" if all(values.values()) else "NO-GO-ARM-A"
        for method, values in gates.items()
    }
    return gates, decisions


def recursive_keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from recursive_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from recursive_keys(item)


def audit_results() -> dict[str, Any]:
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(SUMMARY_PATH)
    # Remove an older audit only after a complete result has appeared. A failed
    # re-audit must never leave a stale PASS artifact in place.
    AUDIT_PATH.unlink(missing_ok=True)
    audit = Auditor()
    config = load_json(CONFIG_PATH)
    manifest = load_json(MANIFEST_PATH)
    frozen = load_json(WEIGHTS_PATH)
    summary = load_json(SUMMARY_PATH)

    verify_recorded_hashes(audit, config, manifest, frozen, summary)
    verify_payload_manifest(audit, config, manifest)
    verify_config_weights_summary_labels(audit, config, frozen, summary)
    frames = load_result_csvs(audit)
    query_sensor_map, query_hash_map, _ = query_manifest_maps(manifest)
    pair = frames["pair_scores.csv"]
    verify_pair_tensor(audit, pair, query_sensor_map)

    expected_query_metrics = recompute_query_metrics(pair)
    compare_frames(
        audit,
        frames["query_metrics.csv"],
        expected_query_metrics,
        keys=["query", "condition", "method"],
        numeric=["query_index", "rank", "rank1", "reciprocal_rank"],
        exact=["query_sensor"],
        label="query metrics",
    )
    audit.equal(len(expected_query_metrics), EXPECTED_QUERY_METRIC_ROWS, "query-metric row count")

    expected_method_metrics = recompute_method_metrics(pair, expected_query_metrics)
    compare_frames(
        audit,
        frames["method_metrics.csv"],
        expected_method_metrics,
        keys=["condition", "method"],
        numeric=[
            "device_macro_rank1",
            "device_macro_mrr",
            "same_model_device_macro_rank1",
            "same_model_device_macro_mrr",
            "same_model_pair_auc",
            "n_sensors",
            "n_queries",
        ],
        exact=[],
        label="method metrics",
    )
    compare_frames(
        audit,
        pd.DataFrame(summary["method_metrics"]),
        expected_method_metrics,
        keys=["condition", "method"],
        numeric=[
            "device_macro_rank1",
            "device_macro_mrr",
            "same_model_device_macro_rank1",
            "same_model_device_macro_mrr",
            "same_model_pair_auc",
            "n_sensors",
            "n_queries",
        ],
        exact=[],
        label="summary method metrics",
    )

    expected_stress = recompute_sensor_stress(expected_query_metrics)
    compare_frames(
        audit,
        frames["sensor_stress_metrics.csv"],
        expected_stress,
        keys=["query_sensor", "method"],
        numeric=["stress_macro_rank1"],
        exact=[],
        label="equal-six-condition sensor stress",
    )
    audit.equal(len(expected_stress), 60, "sensor-stress row count")

    expected_family = recompute_family_metrics(expected_query_metrics)
    compare_frames(
        audit,
        frames["family_metrics.csv"],
        expected_family,
        keys=["family", "method"],
        numeric=["rank1"],
        exact=[],
        label="descriptive family metrics",
    )
    audit.equal(set(expected_family["family"]), set(FAMILIES), "family metric set")

    spatial = frames["spatial_falsification.csv"]
    verify_spatial(audit, spatial, query_sensor_map, summary)
    verify_transform_provenance(
        audit,
        frames["transform_provenance.csv"],
        query_sensor_map,
        query_hash_map,
    )

    expected_boot_summary, expected_boot_replicates = recompute_bootstrap(
        expected_stress, expected_query_metrics, spatial
    )
    actual_replicates = frames["paired_device_bootstrap_replicates.csv"]
    audit.equal(len(actual_replicates), EXPECTED_BOOTSTRAP_ROWS, "bootstrap replicate row count")
    audit.equal(set(actual_replicates["method"]), set(ADAPTIVE_METHODS), "bootstrap method set")
    audit.equal(actual_replicates["replicate"].nunique(), BOOTSTRAPS, "bootstrap replicate IDs")
    audit.require(
        actual_replicates.groupby("replicate").size().eq(2).all(),
        "each bootstrap replicate contains both paired methods",
    )
    compare_frames(
        audit,
        actual_replicates,
        expected_boot_replicates,
        keys=["replicate", "method"],
        numeric=["stress_delta", "clean_delta", "aligned_minus_shifted"],
        exact=[],
        label="paired device bootstrap replicates",
    )
    compare_frames(
        audit,
        frames["paired_device_bootstrap_summary.csv"],
        expected_boot_summary,
        keys=["method"],
        numeric=[
            "stress_delta",
            "stress_delta_lo95",
            "stress_delta_hi95",
            "stress_delta_one_sided_lo97p5",
            "clean_delta",
            "clean_delta_lo95",
            "clean_delta_hi95",
            "aligned_minus_shifted",
            "aligned_minus_shifted_lo95",
            "aligned_minus_shifted_hi95",
        ],
        exact=[],
        label="paired device bootstrap summary",
    )
    compare_frames(
        audit,
        pd.DataFrame(summary["paired_device_deltas"]),
        expected_boot_summary,
        keys=["method"],
        numeric=[
            "stress_delta",
            "stress_delta_lo95",
            "stress_delta_hi95",
            "stress_delta_one_sided_lo97p5",
            "clean_delta",
            "clean_delta_lo95",
            "clean_delta_hi95",
            "aligned_minus_shifted",
            "aligned_minus_shifted_lo95",
            "aligned_minus_shifted_hi95",
        ],
        exact=[],
        label="summary paired device deltas",
    )

    expected_gates, expected_decisions = recompute_gates_decisions(
        config, expected_method_metrics, expected_boot_summary, expected_query_metrics
    )
    audit.equal(summary["gates"], expected_gates, "six recomputed gates per adaptive method")
    audit.equal(summary["decision"], expected_decisions, "recomputed GO/NO-GO decisions")
    audit.equal(int(summary["n_sensors"]), 20, "summary sensor count")
    audit.equal(int(summary["n_queries"]), 80, "summary query count")
    audit.equal(int(summary["n_gallery_targets"]), 20, "summary gallery count")
    strict_top_ties = count_strict_top_ties(pair)
    expected_completeness = {
        "score_rows": EXPECTED_PAIR_SCORE_ROWS,
        "query_condition_method_groups": EXPECTED_QUERY_METRIC_ROWS,
        "nonfinite_scores": 0,
        "incomplete_gallery_groups": 0,
        "strict_top_ties": strict_top_ties,
    }
    audit.equal(summary["completeness"], expected_completeness, "summary completeness assertions")

    forbidden_key_fragments = ("exclusion", "excluded", "posthoc", "dropped", "omitted")
    suspicious_keys = [
        key
        for key in recursive_keys(summary)
        if any(fragment in key.lower() for fragment in forbidden_key_fragments)
    ]
    audit.equal(suspicious_keys, [], "summary has no exclusion/post-hoc result fields")

    output = {
        "protocol_id": PROTOCOL_ID,
        "status": "PASS",
        "audit_scope": "independent post-run recomputation from pair scores and spatial rows",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_passed": len(audit.checks),
        "audited_counts": {
            "sensors": 20,
            "queries": 80,
            "conditions": 7,
            "methods": 3,
            "gallery_targets": 20,
            "pair_scores": EXPECTED_PAIR_SCORE_ROWS,
            "query_metrics": EXPECTED_QUERY_METRIC_ROWS,
            "spatial_rows": EXPECTED_SPATIAL_ROWS,
            "provenance_rows": EXPECTED_PROVENANCE_ROWS,
            "bootstrap_rows": EXPECTED_BOOTSTRAP_ROWS,
        },
        "verified_decisions": expected_decisions,
        "verified_gates": expected_gates,
        "hashes": {
            "audit_script_sha256": sha256_file(Path(__file__)),
            "summary_sha256": sha256_file(SUMMARY_PATH),
            "runner_sha256": sha256_file(RUNNER_PATH),
            "locked_config_sha256": sha256_file(CONFIG_PATH),
            "manifest_sha256": sha256_file(MANIFEST_PATH),
            "frozen_weights_sha256": sha256_file(WEIGHTS_PATH),
        },
    }
    temporary = AUDIT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, AUDIT_PATH)
    return output


def self_test() -> None:
    audit = Auditor()
    frame = pd.DataFrame(
        {
            "score": [0.8, 0.8, 0.1],
            "is_true": [1, 0, 0],
            "target_sensor": ["a", "b", "c"],
        }
    )
    rank, reciprocal = conservative_rank(frame)
    audit.equal(rank, 2, "self-test conservative exact top tie")
    audit.close(reciprocal, 0.5, "self-test reciprocal rank")
    tie_groups = pd.DataFrame(
        {
            "query": ["q1", "q1", "q1", "q2", "q2"],
            "condition": ["clean"] * 5,
            "method": ["classic_ncc"] * 5,
            "score": [0.8, 0.8, 0.1, 0.9, 0.2],
        }
    )
    audit.equal(count_strict_top_ties(tie_groups), 1, "self-test strict top-tie group count")
    audit.close(binary_auc(np.asarray([1, 0]), np.asarray([0.9, 0.1])), 1.0, "self-test AUC")
    audit.require(is_sha256("a" * 64), "self-test SHA-256 syntax")
    audit.require(not is_sha256("g" * 64), "self-test invalid SHA-256 rejection")

    # Verify the paired resampling convention on a tiny deterministic example.
    rng_a = np.random.default_rng(11)
    draws_a = np.asarray([rng_a.integers(0, 3, 3) for _ in range(5)])
    rng_b = np.random.default_rng(11)
    draws_b = rng_b.integers(0, 3, size=(5, 3))
    audit.require(np.array_equal(draws_a, draws_b), "self-test vectorized bootstrap stream")
    print(f"verify_results.py self-test: PASS ({len(audit.checks)} checks)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not SUMMARY_PATH.is_file():
        print(
            f"WAITING: complete summary does not exist yet: {SUMMARY_PATH}",
            file=sys.stderr,
        )
        return 3
    try:
        result = audit_results()
    except Exception as exc:
        AUDIT_PATH.unlink(missing_ok=True)
        print(f"RESULT AUDIT FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
