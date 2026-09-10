#!/usr/bin/env python3
"""Independent, fail-closed verification of the PHYSRES5 result artifacts.

This verifier deliberately does not import ``experiment.py``.  It reconstructs
ranks, device-macro endpoints, development selections, paired device bootstrap
intervals, gap closure, and decision gates directly from immutable JSON/CSV/NPZ
artifacts.  It also verifies the complete declared hash chain and every
manifested input payload.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
DEV_ARTIFACTS = ARTIFACTS / "development"
TEST_ARTIFACTS = ARTIFACTS / "sealed_test"
OUTPUT_PATH = ARTIFACTS / "independent_verification.json"
CONFIG_PATH = ROOT / "locked_config.json"
FROZEN_PATH = ARTIFACTS / "frozen_dev_choices.json"
SUMMARY_PATH = TEST_ARTIFACTS / "test_summary.json"
OPEN_RECEIPT_PATH = ARTIFACTS / "sealed_test_open_receipt.json"
LEGACY_WEIGHTS_PATH = Path(
    "/Users/rick/Downloads/physres4_prnu_replication/frozen_weights.json"
)
VENDOR_PRNU_PATH = Path(
    "/Users/rick/Downloads/physres1_pilot/vendor/prnu-python/prnu/functions.py"
)
FFMPEG_PATH = Path(
    "/Users/rick/Downloads/physres2_real_pad/vendor/imageio_ffmpeg/binaries/"
    "ffmpeg-macos-aarch64-v7.1"
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")
FLOAT_RTOL = 2e-12
FLOAT_ATOL = 2e-14


class VerificationError(RuntimeError):
    """Raised for any independent verification failure."""


def require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise VerificationError(message)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    require(path.is_file(), f"Missing file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"Missing JSON: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"JSON root is not an object: {path}")
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def close(a: Any, b: Any) -> bool:
    return bool(
        np.isclose(float(a), float(b), rtol=FLOAT_RTOL, atol=FLOAT_ATOL, equal_nan=False)
    )


def compare_nested(actual: Any, expected: Any, label: str) -> None:
    """Recursively compare JSON-like values with tight float tolerance."""

    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"{label}: expected object")
        require(set(actual) == set(expected), f"{label}: key mismatch")
        for key in expected:
            compare_nested(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list), f"{label}: expected list")
        require(len(actual) == len(expected), f"{label}: list length mismatch")
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            compare_nested(left, right, f"{label}[{index}]")
    elif isinstance(expected, float):
        require(close(actual, expected), f"{label}: {actual!r} != {expected!r}")
    else:
        require(actual == expected, f"{label}: {actual!r} != {expected!r}")


def read_csv(path: Path) -> pd.DataFrame:
    require(path.is_file(), f"Missing CSV: {path}")
    frame = pd.read_csv(path)
    require(len(frame) > 0, f"Empty CSV: {path}")
    for column in frame.select_dtypes(include=[np.number]).columns:
        values = frame[column].to_numpy(dtype=np.float64)
        require(np.isfinite(values).all(), f"Nonfinite numeric value in {path.name}/{column}")
    return frame


def compare_frames(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    keys: list[str],
    label: str,
) -> None:
    """Compare two tables by unique keys, exactly except for tight float tolerance."""

    require(set(actual.columns) == set(expected.columns), f"{label}: column mismatch")
    require(len(actual) == len(expected), f"{label}: row-count mismatch")
    require(not actual.duplicated(keys).any(), f"{label}: duplicate actual key")
    require(not expected.duplicated(keys).any(), f"{label}: duplicate expected key")
    left = actual.sort_values(keys, kind="stable").reset_index(drop=True)
    right = expected.sort_values(keys, kind="stable").reset_index(drop=True)
    for column in expected.columns:
        a = left[column]
        b = right[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            if pd.api.types.is_integer_dtype(a) and pd.api.types.is_integer_dtype(b):
                require(np.array_equal(a.to_numpy(), b.to_numpy()), f"{label}/{column}: mismatch")
            else:
                require(
                    np.allclose(
                        a.to_numpy(dtype=np.float64),
                        b.to_numpy(dtype=np.float64),
                        rtol=FLOAT_RTOL,
                        atol=FLOAT_ATOL,
                        equal_nan=False,
                    ),
                    f"{label}/{column}: mismatch",
                )
        else:
            require(
                np.array_equal(a.astype(str).to_numpy(), b.astype(str).to_numpy()),
                f"{label}/{column}: mismatch",
            )


def verify_declared_hashes(
    declarations: dict[str, str], mapping: dict[str, Path], label: str
) -> dict[str, str]:
    require(set(declarations) == set(mapping), f"{label}: declared hash-key mismatch")
    observed: dict[str, str] = {}
    for name, path in mapping.items():
        digest = sha256_file(path)
        require(digest == declarations[name], f"{label}: SHA-256 mismatch for {name}")
        observed[name] = digest
    return observed


def verify_manifest(
    split: str,
    config: dict[str, Any],
    config_hash: str,
) -> tuple[dict[str, Any], set[str], set[str]]:
    manifest_path = ROOT / "data" / split / "manifest.json"
    manifest = read_json(manifest_path)
    expected_devices = list(
        config["dataset"]["development_devices" if split == "development" else "sealed_test_devices"]
    )
    require(manifest["protocol_id"] == config["protocol_id"], f"{split}: protocol mismatch")
    require(manifest["split"] == split, f"{split}: split mismatch")
    require(manifest["dataset_id"] == config["dataset"]["id"], f"{split}: dataset mismatch")
    require(
        manifest["dataset_revision"] == config["dataset"]["revision"],
        f"{split}: revision mismatch",
    )
    require(manifest["locked_config_sha256"] == config_hash, f"{split}: config hash mismatch")
    files = manifest.get("files")
    require(isinstance(files, list), f"{split}: manifest files missing")
    require(len(files) == 180 == int(manifest["file_count"]), f"{split}: manifest count")
    require(
        sum(int(row["bytes"]) for row in files) == int(manifest["total_bytes"]),
        f"{split}: manifest byte total",
    )
    require(len({row["local_path"] for row in files}) == 180, f"{split}: duplicate path")
    require(set(row["sensor"] for row in files) == set(expected_devices), f"{split}: devices")

    query_paths: set[str] = set()
    all_repo_paths: set[str] = set()
    for device in expected_devices:
        rows = [row for row in files if row["sensor"] == device]
        refs = [row for row in rows if row["role"] == "reference"]
        queries = [row for row in rows if row["role"] == "query"]
        require(len(rows) == 9 and len(refs) == 5 and len(queries) == 4, f"{split}/{device}: role counts")
        require(
            sorted(int(row["position"]) for row in refs) == list(range(5)),
            f"{split}/{device}: reference positions",
        )
        require(
            sorted(int(row["position"]) for row in queries) == list(range(4)),
            f"{split}/{device}: query positions",
        )
        require(all(row["view"] == "view_1" for row in refs), f"{split}/{device}: ref view")
        require(all(row["view"] == "view_2" for row in queries), f"{split}/{device}: query view")
        query_paths.update(str(row["repo_path"]) for row in queries)

    # Independently authenticate every downloaded payload against its manifest.
    data_root = ROOT / "data" / split
    for row in files:
        require(row["split"] == split, f"{split}: row split")
        require(row["device_model"] == config["dataset"]["device_model"], f"{split}: model")
        require(str(row["repo_path"]) == str(row["local_path"]), f"{split}: path mapping")
        require(bool(HEX64.fullmatch(str(row["sha256"]))), f"{split}: malformed SHA")
        payload = data_root / str(row["local_path"])
        require(payload.stat().st_size == int(row["bytes"]), f"{split}: payload size {payload}")
        require(sha256_file(payload) == row["sha256"], f"{split}: payload SHA {payload}")
        all_repo_paths.add(str(row["repo_path"]))
    return manifest, query_paths, all_repo_paths


def validate_query_catalog(
    scores: pd.DataFrame,
    queries: set[str],
    sensors: list[str],
    conditions: list[str],
    methods: list[str],
    label: str,
) -> None:
    expected_rows = len(queries) * len(conditions) * len(methods) * len(sensors)
    require(len(scores) == expected_rows, f"{label}: pair row count")
    require(set(scores["query"]) == queries, f"{label}: query set")
    require(set(scores["query_sensor"]) == set(sensors), f"{label}: query devices")
    require(set(scores["target_sensor"]) == set(sensors), f"{label}: gallery devices")
    require(set(scores["condition"]) == set(conditions), f"{label}: conditions")
    require(set(scores["method"]) == set(methods), f"{label}: methods")
    require(
        np.array_equal(
            scores["is_true"].to_numpy(dtype=int),
            (scores["query_sensor"] == scores["target_sensor"]).astype(int).to_numpy(),
        ),
        f"{label}: truth labels",
    )
    query_map = scores[["query", "query_order", "query_sensor"]].drop_duplicates()
    require(len(query_map) == len(queries), f"{label}: inconsistent query metadata")
    require(set(query_map["query_order"].astype(int)) == set(range(len(queries))), f"{label}: query order")
    require((query_map.groupby("query_sensor").size() == 4).all(), f"{label}: four queries/device")
    counts = scores.groupby(["query", "condition", "method"], sort=False).size()
    require((counts == len(sensors)).all(), f"{label}: incomplete galleries")


def strict_rank(scores: np.ndarray, true_index: int) -> tuple[int, float, int, int]:
    values = np.asarray(scores, dtype=np.float64)
    require(np.isfinite(values).all(), "Nonfinite gallery score")
    true_score = values[int(true_index)]
    rank = int(np.sum(values > true_score) + np.sum(values == true_score))
    true_tie = int(np.sum(values == true_score))
    top_tie = int(np.sum(values == values.max()))
    return rank, 1.0 / rank, true_tie, top_tie


def recompute_method_queries(scores: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    rows: list[dict[str, Any]] = []
    top_tie_groups = 0
    keys = ["query", "query_order", "query_sensor", "condition", "method"]
    for values, group in scores.groupby(keys, sort=False):
        require(len(group) == 20, "Method gallery is not 20-wide")
        require(set(group["target_sensor"]) == set(scores["target_sensor"]), "Gallery set mismatch")
        true_rows = np.flatnonzero(group["is_true"].to_numpy(dtype=int) == 1)
        require(len(true_rows) == 1, "Method gallery does not have one true target")
        rank, rr, true_tie, top_tie = strict_rank(group["score"].to_numpy(), int(true_rows[0]))
        top_tie_groups += int(top_tie > 1)
        rows.append(
            {
                "query": values[0],
                "query_order": int(values[1]),
                "query_sensor": values[2],
                "condition": values[3],
                "method": values[4],
                "rank": rank,
                "rank1": int(rank == 1),
                "reciprocal_rank": rr,
                "true_score_tie_size": true_tie,
                "top_score_tie_size": top_tie,
            }
        )
    return pd.DataFrame(rows), top_tie_groups


def method_metrics(queries: pd.DataFrame) -> pd.DataFrame:
    by_device = (
        queries.groupby(["condition", "method", "query_sensor"], as_index=False)
        .agg(rank1=("rank1", "mean"), mrr=("reciprocal_rank", "mean"))
    )
    result = (
        by_device.groupby(["condition", "method"], as_index=False)
        .agg(
            device_macro_rank1=("rank1", "mean"),
            device_macro_mrr=("mrr", "mean"),
            n_devices=("query_sensor", "nunique"),
        )
    )
    counts = queries.groupby(["condition", "method"], as_index=False).size().rename(columns={"size": "n_queries"})
    return result.merge(counts, on=["condition", "method"], validate="one_to_one")


def aggregate_metrics(queries: pd.DataFrame, stress_conditions: list[str]) -> pd.DataFrame:
    stress = queries[queries["condition"].isin(stress_conditions)]
    stress_device = (
        stress.groupby(["query_sensor", "method", "condition"], as_index=False)
        .agg(rank1=("rank1", "mean"), mrr=("reciprocal_rank", "mean"))
        .groupby(["query_sensor", "method"], as_index=False)
        .agg(stress_rank1=("rank1", "mean"), stress_mrr=("mrr", "mean"))
    )
    clean_device = (
        queries[queries["condition"] == "clean"]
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


def validate_method_artifacts(
    split: str,
    queries_manifest: set[str],
    sensors: list[str],
    conditions: list[str],
    methods: list[str],
    stress_conditions: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    root = DEV_ARTIFACTS if split == "development" else TEST_ARTIFACTS
    prefix = "oof_" if split == "development" else ""
    pairs = read_csv(root / f"{prefix}pair_scores.csv")
    stored_queries = read_csv(root / f"{prefix}query_metrics.csv")
    stored_methods = read_csv(root / f"{prefix}method_metrics.csv")
    stored_aggregate = read_csv(root / f"{prefix}aggregate_metrics.csv")
    validate_query_catalog(pairs, queries_manifest, sensors, conditions, methods, f"{split}/method")
    recomputed_queries, top_ties = recompute_method_queries(pairs)
    compare_frames(
        recomputed_queries,
        stored_queries,
        ["query", "condition", "method"],
        f"{split}/query_metrics",
    )
    recomputed_methods = method_metrics(recomputed_queries)
    recomputed_aggregate = aggregate_metrics(recomputed_queries, stress_conditions)
    compare_frames(
        recomputed_methods,
        stored_methods,
        ["condition", "method"],
        f"{split}/method_metrics",
    )
    compare_frames(
        recomputed_aggregate,
        stored_aggregate,
        ["method"],
        f"{split}/aggregate_metrics",
    )
    require((recomputed_queries["true_score_tie_size"] == 1).all(), f"{split}: true-score tie")
    require((recomputed_queries["top_score_tie_size"] == 1).all(), f"{split}: top-score tie")
    require(top_ties == 0, f"{split}: top-tie group")
    return recomputed_queries, recomputed_methods, recomputed_aggregate, top_ties


def recompute_registration_queries(pairs: pd.DataFrame, sensors: list[str]) -> tuple[pd.DataFrame, int]:
    rows: list[dict[str, Any]] = []
    top_tie_groups = 0
    keys = ["kind", "query", "query_order", "query_sensor", "factor"]
    for values, group in pairs.groupby(keys, sort=False):
        require(len(group) == 20, "Registration gallery is not 20-wide")
        require(set(group["target_sensor"]) == set(sensors), "Registration gallery set")
        true_rows = np.flatnonzero(group["is_true"].to_numpy(dtype=int) == 1)
        require(len(true_rows) == 1, "Registration gallery truth count")
        rank, rr, true_tie, top_tie = strict_rank(group["score"].to_numpy(), int(true_rows[0]))
        top_tie_groups += int(top_tie > 1)
        rows.append(
            {
                "kind": values[0],
                "query": values[1],
                "query_order": int(values[2]),
                "query_sensor": values[3],
                "factor": float(values[4]),
                "rank": rank,
                "rank1": int(rank == 1),
                "reciprocal_rank": rr,
                "top_tie": int(top_tie > 1),
                "true_score_tie_size": true_tie,
                "top_score_tie_size": top_tie,
            }
        )
    return pd.DataFrame(rows), top_tie_groups


def registration_metrics(queries: pd.DataFrame) -> pd.DataFrame:
    by_device = (
        queries.groupby(["kind", "factor", "query_sensor"], as_index=False)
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


def validate_registration_artifacts(
    split: str,
    queries_manifest: set[str],
    sensors: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    root = DEV_ARTIFACTS if split == "development" else TEST_ARTIFACTS
    pairs = read_csv(root / "registration_pair_scores.csv")
    stored_queries = read_csv(root / "registration_query_metrics.csv")
    stored_metrics = read_csv(root / "registration_factor_metrics.csv")
    crop = [float(x) for x in config["shared_registration"]["crop80_candidate_retained_fractions"]]
    scale = [float(x) for x in config["shared_registration"]["scale50_candidate_matched_downsample_fractions"]]
    require(len(pairs) == 80 * 20 * (len(crop) + len(scale)), f"{split}: registration rows")
    require(set(pairs["query"]) == queries_manifest, f"{split}: registration queries")
    require(set(pairs["query_sensor"]) == set(sensors), f"{split}: registration devices")
    require(set(pairs["target_sensor"]) == set(sensors), f"{split}: registration gallery")
    require(
        np.array_equal(
            pairs["is_true"].to_numpy(dtype=int),
            (pairs["query_sensor"] == pairs["target_sensor"]).astype(int).to_numpy(),
        ),
        f"{split}: registration truth labels",
    )
    for kind, factors in (("crop80", crop), ("scale50", scale)):
        observed = sorted(pairs.loc[pairs["kind"] == kind, "factor"].unique().astype(float))
        require(np.allclose(observed, sorted(factors), atol=1e-15, rtol=0), f"{split}: {kind} factors")
    recomputed_queries, top_ties = recompute_registration_queries(pairs, sensors)
    recomputed_metrics = registration_metrics(recomputed_queries)
    compare_frames(
        recomputed_queries,
        stored_queries,
        ["kind", "query", "factor"],
        f"{split}/registration_query_metrics",
    )
    compare_frames(
        recomputed_metrics,
        stored_metrics,
        ["kind", "factor"],
        f"{split}/registration_factor_metrics",
    )
    require((recomputed_queries["true_score_tie_size"] == 1).all(), f"{split}: registration true tie")
    require((recomputed_queries["top_score_tie_size"] == 1).all(), f"{split}: registration top tie")
    require((recomputed_queries["top_tie"] == 0).all(), f"{split}: registration tie flag")
    require(top_ties == 0, f"{split}: registration top-tie groups")
    return recomputed_queries, recomputed_metrics, top_ties


def choose_adaptive(aggregate: pd.DataFrame, config: dict[str, Any]) -> str:
    selection = config["weight_transfer"]["candidate_selection"]
    candidates = list(config["weight_transfer"]["development_candidates"])
    tie_order = list(selection["fixed_tie_order"])
    require(set(candidates) == set(tie_order), "Adaptive candidate/tie sets differ")
    indexed = aggregate[aggregate["method"].isin(candidates)].set_index("method")
    require(set(indexed.index) == set(candidates), "Adaptive candidate metric missing")
    keys = {
        method: (
            float(indexed.loc[method, "device_macro_stress_rank1"]),
            float(indexed.loc[method, "device_macro_clean_rank1"]),
            float(indexed.loc[method, "device_macro_stress_mrr"]),
            -tie_order.index(method),
        )
        for method in candidates
    }
    return max(keys, key=keys.get)


def choose_registration(metrics: pd.DataFrame, kind: str) -> float:
    subset = metrics[metrics["kind"] == kind]
    require(len(subset) > 0, f"No development registration metrics: {kind}")
    winner = max(
        subset.to_dict("records"),
        key=lambda row: (
            float(row["device_macro_rank1"]),
            float(row["device_macro_mrr"]),
            -abs(float(row["factor"]) - 1.0),
            -float(row["factor"]),
        ),
    )
    return float(winner["factor"])


def device_rank1_vector(
    queries: pd.DataFrame,
    sensors: list[str],
    method: str,
    conditions: Iterable[str],
) -> np.ndarray:
    condition_list = list(conditions)
    subset = queries[(queries["method"] == method) & queries["condition"].isin(condition_list)]
    counts = subset.groupby(["query_sensor", "condition"]).size()
    expected = pd.MultiIndex.from_product([sensors, condition_list])
    require(set(counts.index) == set(expected), f"Endpoint coverage: {method}/{condition_list}")
    require((counts == 4).all(), f"Endpoint query count: {method}/{condition_list}")
    by_device = (
        subset.groupby(["query_sensor", "condition"], as_index=False)["rank1"]
        .mean()
        .groupby("query_sensor")["rank1"]
        .mean()
    )
    return by_device.reindex(sensors).to_numpy(dtype=np.float64)


def factor_rank1_vector(
    queries: pd.DataFrame,
    sensors: list[str],
    kind: str,
    factor: float,
) -> np.ndarray:
    mask = (queries["kind"] == kind) & np.isclose(
        queries["factor"].to_numpy(dtype=float), float(factor), atol=1e-12, rtol=0
    )
    subset = queries[mask]
    counts = subset.groupby("query_sensor").size()
    require(set(counts.index) == set(sensors) and (counts == 4).all(), f"Factor coverage: {kind}/{factor}")
    return subset.groupby("query_sensor")["rank1"].mean().reindex(sensors).to_numpy(dtype=float)


def bootstrap_row(
    endpoint: str,
    treatment: np.ndarray,
    baseline: np.ndarray,
    indices: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    treatment = np.asarray(treatment, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    require(treatment.shape == baseline.shape == (20,), f"Bootstrap vector: {endpoint}")
    delta = treatment - baseline
    replicates = delta[indices].mean(axis=1)
    return (
        {
            "endpoint": endpoint,
            "estimate": float(delta.mean()),
            "lo95": float(np.quantile(replicates, 0.025)),
            "hi95": float(np.quantile(replicates, 0.975)),
            "n_devices": 20,
        },
        replicates,
    )


def validate_clean_support(sensors: list[str], queries_manifest: set[str]) -> pd.DataFrame:
    frame = read_csv(TEST_ARTIFACTS / "clean_support_query_metrics.csv")
    require(len(frame) == 80, "clean_support: row count")
    require(set(frame["query"]) == queries_manifest, "clean_support: query set")
    require(set(frame["query_sensor"]) == set(sensors), "clean_support: devices")
    require((frame["kind"] == "clean_support").all(), "clean_support: kind")
    require(np.allclose(frame["factor"], 1.0, atol=0, rtol=0), "clean_support: factor")
    require((frame.groupby("query_sensor").size() == 4).all(), "clean_support: four queries/device")
    require(np.array_equal(frame["rank1"].astype(int), (frame["rank"].astype(int) == 1).astype(int)), "clean_support: rank1")
    require(np.allclose(frame["reciprocal_rank"], 1.0 / frame["rank"], rtol=FLOAT_RTOL, atol=FLOAT_ATOL), "clean_support: reciprocal rank")
    require((frame["top_tie"] == 0).all(), "clean_support: top tie")
    require((frame["true_score_tie_size"] == 1).all(), "clean_support: true tie")
    require((frame["top_score_tie_size"] == 1).all(), "clean_support: top-score tie")
    return frame


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    av = np.asarray(a, dtype=float).ravel().copy()
    bv = np.asarray(b, dtype=float).ravel().copy()
    av -= av.mean()
    bv -= bv.mean()
    denominator = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / denominator) if denominator > 0 else 0.0


def validate_weight_diagnostics(
    frozen: dict[str, Any], aggregate: pd.DataFrame, conditions: list[str]
) -> None:
    stored = read_csv(TEST_ARTIFACTS / "weight_transfer_diagnostics.csv")
    legacy = read_json(LEGACY_WEIGHTS_PATH)
    performance = aggregate.set_index("method")
    selected = frozen["selected_adaptive_candidate"]
    rows: list[dict[str, Any]] = []
    for condition in conditions:
        for old_method, new_method, old_key in (
            ("legacy_chi_empirical_cutoff", "webcam_empirical_cutoff", "empirical_cutoff"),
            ("legacy_chi_gaussian", "webcam_gaussian", "gaussian_weighting"),
        ):
            old = np.asarray(legacy["weights"][condition][old_key], dtype=float)
            new = np.asarray(frozen["weights"][condition][new_method], dtype=float)
            require(old.shape == new.shape == (20,), f"Diagnostic weight shape: {condition}")
            old_unit = old / (np.sum(np.abs(old)) + 1e-20)
            new_unit = new / (np.sum(np.abs(new)) + 1e-20)
            denom = float(np.linalg.norm(old) * np.linalg.norm(new))
            rows.append(
                {
                    "condition": condition,
                    "legacy_method": old_method,
                    "matched_webcam_method": new_method,
                    "selected_webcam_candidate": int(new_method == selected),
                    "weight_cosine": float(np.dot(old, new) / denom),
                    "weight_pearson": correlation(old, new),
                    "unit_l1_distance": float(np.sum(np.abs(old_unit - new_unit))),
                    "legacy_nonzero_bands": int(np.count_nonzero(old)),
                    "webcam_nonzero_bands": int(np.count_nonzero(new)),
                    "legacy_stress_rank1": float(performance.loc[old_method, "device_macro_stress_rank1"]),
                    "webcam_stress_rank1": float(performance.loc[new_method, "device_macro_stress_rank1"]),
                }
            )
    compare_frames(
        pd.DataFrame(rows),
        stored,
        ["condition", "legacy_method"],
        "sealed_test/weight_transfer_diagnostics",
    )


def validate_auxiliary_csvs(
    config: dict[str, Any], test_queries: set[str], test_aggregate: pd.DataFrame, frozen: dict[str, Any]
) -> None:
    folds = read_csv(DEV_ARTIFACTS / "fold_weight_fits.csv")
    conditions = list(config["conditions"])
    require(len(folds) == 5 * len(conditions), "fold_weight_fits: row count")
    require(set(folds["fold"]) == set(config["development_outer_folds"]), "fold_weight_fits: folds")
    require(set(folds["condition"]) == set(conditions), "fold_weight_fits: conditions")
    require(not folds.duplicated(["fold", "condition"]).any(), "fold_weight_fits: duplicate")
    require((folds["train_devices"] == 16).all(), "fold_weight_fits: train devices")
    require((folds["held_devices"] == 4).all(), "fold_weight_fits: held devices")
    require((folds["n_positive"] == 64).all(), "fold_weight_fits: positives")
    require((folds["n_negative"] == 960).all(), "fold_weight_fits: negatives")
    require(folds["empirical_cutoff_bands"].between(1, 20).all(), "fold_weight_fits: cutoff")
    require(folds["empirical_fit_auc"].between(0, 1).all(), "fold_weight_fits: AUC")
    require((folds["gaussian_tau"] > 0).all(), "fold_weight_fits: tau")
    require((folds["gaussian_fit_mse"] >= 0).all(), "fold_weight_fits: MSE")

    provenance = read_csv(TEST_ARTIFACTS / "transform_provenance.csv")
    require(len(provenance) == 80 * len(conditions), "transform_provenance: row count")
    require(set(provenance["query"]) == test_queries, "transform_provenance: queries")
    require(set(provenance["condition"]) == set(conditions), "transform_provenance: conditions")
    require(not provenance.duplicated(["query", "condition"]).any(), "transform_provenance: duplicate")
    require(
        provenance["decoded_pixel_sha256"].astype(str).map(lambda x: bool(HEX64.fullmatch(x))).all(),
        "transform_provenance: pixel hashes",
    )
    require(
        provenance["derivative_file_sha256"].astype(str).map(lambda x: bool(HEX64.fullmatch(x))).all(),
        "transform_provenance: derivative hashes",
    )
    validate_weight_diagnostics(frozen, test_aggregate, conditions)


def validate_frozen_weight_shapes(frozen: dict[str, Any], conditions: list[str]) -> None:
    require(set(frozen["weights"]) == set(conditions), "Frozen weight conditions")
    for condition in conditions:
        bundle = frozen["weights"][condition]
        for key in (
            "uniform_band_sum",
            "webcam_empirical_cutoff",
            "webcam_gaussian",
            "effect",
            "pooled_variance",
        ):
            vector = np.asarray(bundle[key], dtype=float)
            require(vector.shape == (20,) and np.isfinite(vector).all(), f"Frozen weight {condition}/{key}")
        require(int(bundle["n_positive"]) == 80, f"Frozen positive count: {condition}")
        require(int(bundle["n_negative"]) == 1520, f"Frozen negative count: {condition}")


def verify() -> dict[str, Any]:
    config = read_json(CONFIG_PATH)
    frozen = read_json(FROZEN_PATH)
    summary = read_json(SUMMARY_PATH)
    open_receipt = read_json(OPEN_RECEIPT_PATH)
    dev_receipt = read_json(ROOT / "data" / "development" / "download_receipt.json")
    test_receipt = read_json(ROOT / "data" / "sealed_test" / "download_receipt.json")

    protocol_id = config["protocol_id"]
    config_hash = sha256_file(CONFIG_PATH)
    require(config["protocol_status"] == "LOCKED_BEFORE_DEVELOPMENT_PIXEL_DOWNLOAD_AND_BEFORE_SEALED_TEST_SCORING", "Config is not locked")
    require(frozen["protocol_id"] == summary["protocol_id"] == protocol_id, "Protocol ID chain")
    require(frozen["status"] == "FROZEN_BEFORE_SEALED_TEST_PIXEL_DOWNLOAD", "Frozen status")
    require(summary["status"] == "SEALED_TEST_SCORED_ONCE_WITH_FROZEN_DEVELOPMENT_CHOICES", "Summary status")
    require(summary["primary_method"] == "classic_ncc", "Primary method changed")

    # Declared dependency and result hashes, including external frozen controls.
    frozen_hash_paths = {
        "locked_config_sha256": CONFIG_PATH,
        "protocol_sha256": ROOT / "protocol.md",
        "pre_payload_amendment_sha256": ROOT / "pre_payload_amendment.md",
        "pre_score_implementation_log_sha256": ROOT / "pre_score_implementation_log.md",
        "development_manifest_sha256": ROOT / "data" / "development" / "manifest.json",
        "sealed_test_manifest_sha256": ROOT / "data" / "sealed_test" / "manifest.json",
        "development_feature_cache_sha256": DEV_ARTIFACTS / "feature_cache.npz",
        "experiment_script_sha256": ROOT / "experiment.py",
        "legacy_weights_sha256": LEGACY_WEIGHTS_PATH,
        "vendor_prnu_sha256": VENDOR_PRNU_PATH,
        "ffmpeg_sha256": FFMPEG_PATH,
    }
    frozen_scalar_hashes = {k: v for k, v in frozen["hashes"].items() if k != "development_result_artifacts"}
    verify_declared_hashes(frozen_scalar_hashes, frozen_hash_paths, "frozen dependency hashes")
    verify_declared_hashes(
        frozen["hashes"]["development_result_artifacts"],
        {name: DEV_ARTIFACTS / name for name in frozen["hashes"]["development_result_artifacts"]},
        "development artifact hashes",
    )
    summary_hash_paths = {
        "locked_config_sha256": CONFIG_PATH,
        "protocol_sha256": ROOT / "protocol.md",
        "pre_payload_amendment_sha256": ROOT / "pre_payload_amendment.md",
        "frozen_dev_choices_sha256": FROZEN_PATH,
        "sealed_test_open_receipt_sha256": OPEN_RECEIPT_PATH,
        "sealed_test_manifest_sha256": ROOT / "data" / "sealed_test" / "manifest.json",
        "sealed_test_feature_cache_sha256": TEST_ARTIFACTS / "feature_cache.npz",
        "experiment_script_sha256": ROOT / "experiment.py",
        "legacy_weights_sha256": LEGACY_WEIGHTS_PATH,
        "vendor_prnu_sha256": VENDOR_PRNU_PATH,
        "ffmpeg_sha256": FFMPEG_PATH,
    }
    summary_scalar_hashes = {k: v for k, v in summary["hashes"].items() if k != "result_artifacts"}
    verify_declared_hashes(summary_scalar_hashes, summary_hash_paths, "summary dependency hashes")
    verify_declared_hashes(
        summary["hashes"]["result_artifacts"],
        {name: TEST_ARTIFACTS / name for name in summary["hashes"]["result_artifacts"]},
        "sealed-test artifact hashes",
    )

    # Freeze/open/download chronology is anchored by a content hash in the open receipt.
    frozen_hash = sha256_file(FROZEN_PATH)
    manifest_hash = sha256_file(ROOT / "data" / "sealed_test" / "manifest.json")
    open_hash = sha256_file(OPEN_RECEIPT_PATH)
    require(open_receipt["status"] == "SEALED_TEST_OPENED_WITH_FROZEN_CHOICES", "Open receipt status")
    require(open_receipt["protocol_id"] == protocol_id, "Open receipt protocol")
    require(open_receipt["frozen_dev_choices_sha256"] == frozen_hash, "Open receipt frozen hash")
    require(open_receipt["sealed_test_manifest_sha256"] == manifest_hash, "Open receipt manifest hash")
    require(open_receipt["locked_config_sha256"] == config_hash, "Open receipt config hash")
    require(test_receipt["frozen_dev_choices_sha256"] == frozen_hash, "Test receipt frozen hash")
    require(test_receipt["sealed_test_open_receipt_sha256"] == open_hash, "Test receipt open hash")
    require(test_receipt["manifest_sha256"] == manifest_hash, "Test receipt manifest hash")
    require(test_receipt["locked_config_sha256"] == config_hash, "Test receipt config hash")
    require(dev_receipt["locked_config_sha256"] == config_hash, "Development receipt config hash")
    opened = datetime.fromisoformat(open_receipt["opened_at_utc"])
    dev_verified = datetime.fromisoformat(dev_receipt["verified_at_utc"])
    test_verified = datetime.fromisoformat(test_receipt["verified_at_utc"])
    require(opened.tzinfo and dev_verified.tzinfo and test_verified.tzinfo, "Receipt timestamp timezone")
    require(dev_verified < opened < test_verified, "Receipt chronology")
    require(FROZEN_PATH.stat().st_mtime <= opened.timestamp() + 1.0, "Frozen file postdates open anchor")
    require(OPEN_RECEIPT_PATH.stat().st_mtime <= test_verified.timestamp() + 1.0, "Open anchor postdates payload verification")

    dev_manifest, dev_queries, dev_paths = verify_manifest("development", config, config_hash)
    test_manifest, test_queries, test_paths = verify_manifest("sealed_test", config, config_hash)
    dev_sensors = list(config["dataset"]["development_devices"])
    test_sensors = list(config["dataset"]["sealed_test_devices"])
    require(len(dev_sensors) == len(set(dev_sensors)) == 20, "DEV20 uniqueness")
    require(len(test_sensors) == len(set(test_sensors)) == 20, "TEST20 uniqueness")
    require(not (set(dev_sensors) & set(test_sensors)), "Development/test device overlap")
    require(not (dev_paths & test_paths), "Development/test payload-path overlap")
    require(int(dev_receipt["file_count"]) == int(dev_manifest["file_count"]), "Development receipt count")
    require(int(test_receipt["file_count"]) == int(test_manifest["file_count"]), "Test receipt count")
    require(int(dev_receipt["total_bytes"]) == int(dev_manifest["total_bytes"]), "Development receipt bytes")
    require(int(test_receipt["total_bytes"]) == int(test_manifest["total_bytes"]), "Test receipt bytes")

    conditions = list(config["conditions"])
    stress = list(config["weight_transfer"]["candidate_selection"]["stress_conditions"])
    methods = list(summary["methods"])
    require(summary["conditions"] == conditions, "Summary condition order")
    require(set(stress) == set(conditions) - {"clean"}, "Stress condition set")
    require(
        set(methods)
        == {"classic_ncc", *config["weight_transfer"]["legacy_controls"], *config["weight_transfer"]["development_candidates"]},
        "Method set",
    )
    require(summary["n_devices"] == 20 and summary["n_queries"] == 80, "Summary cohort size")

    dev_q, dev_m, dev_a, dev_ties = validate_method_artifacts(
        "development", dev_queries, dev_sensors, conditions, methods, stress
    )
    test_q, test_m, test_a, test_ties = validate_method_artifacts(
        "sealed_test", test_queries, test_sensors, conditions, methods, stress
    )
    dev_reg_q, dev_reg_m, dev_reg_ties = validate_registration_artifacts(
        "development", dev_queries, dev_sensors, config
    )
    test_reg_q, test_reg_m, test_reg_ties = validate_registration_artifacts(
        "sealed_test", test_queries, test_sensors, config
    )
    del dev_q, dev_m, test_m, test_reg_m

    compare_frames(
        dev_a,
        pd.DataFrame(frozen["development_oof_aggregate"]),
        ["method"],
        "frozen/development_oof_aggregate",
    )
    compare_frames(
        dev_reg_m,
        pd.DataFrame(frozen["development_registration_metrics"]),
        ["kind", "factor"],
        "frozen/development_registration_metrics",
    )
    require(int(frozen["development_top_ties"]) == dev_ties == 0, "Development top ties")
    require(test_ties == 0 and dev_reg_ties == 0 and test_reg_ties == 0, "Any score tie")
    selected_adaptive = choose_adaptive(dev_a, config)
    selected_crop = choose_registration(dev_reg_m, "crop80")
    selected_scale = choose_registration(dev_reg_m, "scale50")
    require(frozen["selected_adaptive_candidate"] == selected_adaptive, "Frozen adaptive selection")
    require(close(frozen["selected_registration"]["crop80"], selected_crop), "Frozen crop factor")
    require(close(frozen["selected_registration"]["scale50"], selected_scale), "Frozen scale factor")
    require(summary["selected_adaptive_candidate"] == selected_adaptive, "Summary adaptive selection")
    require(close(summary["selected_registration"]["crop80"], selected_crop), "Summary crop factor")
    require(close(summary["selected_registration"]["scale50"], selected_scale), "Summary scale factor")
    validate_frozen_weight_shapes(frozen, conditions)

    clean_support = validate_clean_support(test_sensors, test_queries)
    validate_auxiliary_csvs(config, test_queries, test_a, frozen)

    # Paired, physical-device bootstrap reconstructed from the stored index tensor.
    npz_path = TEST_ARTIFACTS / "bootstrap_replicates.npz"
    with np.load(npz_path, allow_pickle=False) as archive:
        expected_npz_names = {
            "device_indices",
            "device_order",
            "adaptive_stress",
            "adaptive_clean",
            *(f"adaptive_{condition}" for condition in stress),
            "registration_crop80",
            "registration_scale50",
        }
        require(set(archive.files) == expected_npz_names, "Bootstrap NPZ keys")
        indices = archive["device_indices"]
        device_order = archive["device_order"].astype(str).tolist()
        require(indices.shape == (int(config["bootstrap"]["replicates"]), 20), "Bootstrap index shape")
        require(np.issubdtype(indices.dtype, np.integer), "Bootstrap index dtype")
        require(int(indices.min()) >= 0 and int(indices.max()) < 20, "Bootstrap index bounds")
        require(device_order == test_sensors, "Bootstrap device order")
        expected_indices = np.random.default_rng(int(config["bootstrap"]["seed"])).integers(
            0, 20, size=indices.shape, dtype=np.int16
        )
        require(np.array_equal(indices, expected_indices), "Bootstrap indices do not reproduce locked seed")

        bootstrap_rows: list[dict[str, Any]] = []
        replicate_map: dict[str, np.ndarray] = {}
        endpoints = [("adaptive_stress", stress), ("adaptive_clean", ["clean"])] + [
            (f"adaptive_{condition}", [condition]) for condition in stress
        ]
        for endpoint, endpoint_conditions in endpoints:
            treatment = device_rank1_vector(test_q, test_sensors, selected_adaptive, endpoint_conditions)
            baseline = device_rank1_vector(test_q, test_sensors, "classic_ncc", endpoint_conditions)
            row, replicates = bootstrap_row(endpoint, treatment, baseline, indices)
            row.update({"treatment": selected_adaptive, "baseline": "classic_ncc"})
            bootstrap_rows.append(row)
            replicate_map[endpoint] = replicates
        registration_vectors: dict[str, dict[str, np.ndarray]] = {}
        for kind, factor in (("crop80", selected_crop), ("scale50", selected_scale)):
            treatment = factor_rank1_vector(test_reg_q, test_sensors, kind, factor)
            baseline = factor_rank1_vector(test_reg_q, test_sensors, kind, 1.0)
            endpoint = f"registration_{kind}"
            row, replicates = bootstrap_row(endpoint, treatment, baseline, indices)
            row.update({"treatment": f"factor_{factor:g}", "baseline": "factor_1_raw_same_support"})
            bootstrap_rows.append(row)
            replicate_map[endpoint] = replicates
            registration_vectors[kind] = {"selected": treatment, "identity": baseline}
        for endpoint, replicates in replicate_map.items():
            stored = archive[endpoint]
            require(stored.shape == (int(config["bootstrap"]["replicates"]),), f"Stored replicate shape: {endpoint}")
            require(np.array_equal(stored, replicates), f"Stored bootstrap replicates differ: {endpoint}")

    bootstrap = pd.DataFrame(bootstrap_rows)
    stored_bootstrap = read_csv(TEST_ARTIFACTS / "bootstrap_summary.csv")
    compare_frames(bootstrap, stored_bootstrap, ["endpoint"], "sealed_test/bootstrap_summary")

    adaptive_stress = bootstrap.set_index("endpoint").loc["adaptive_stress"]
    adaptive_clean = bootstrap.set_index("endpoint").loc["adaptive_clean"]
    crop_row = bootstrap.set_index("endpoint").loc["registration_crop80"]
    scale_row = bootstrap.set_index("endpoint").loc["registration_scale50"]
    condition_rows = bootstrap[bootstrap["endpoint"].isin([f"adaptive_{x}" for x in stress])]

    clean_vector = clean_support.groupby("query_sensor")["rank1"].mean().reindex(test_sensors).to_numpy(dtype=float)
    crop_raw = registration_vectors["crop80"]["identity"]
    crop_registered = registration_vectors["crop80"]["selected"]
    clean_accuracy = float(clean_vector.mean())
    crop_raw_accuracy = float(crop_raw.mean())
    crop_registered_accuracy = float(crop_registered.mean())
    gap = clean_accuracy - crop_raw_accuracy
    gap_fraction = float((crop_registered_accuracy - crop_raw_accuracy) / gap) if gap > 0 else float("nan")
    gap_result = {
        "clean_same_support_rank1": clean_accuracy,
        "raw_crop_same_support_rank1": crop_raw_accuracy,
        "registered_crop_same_support_rank1": crop_registered_accuracy,
        "gap_closure_defined": bool(np.isfinite(gap_fraction)),
        "fraction_clean_to_raw_crop_gap_closed": float(gap_fraction) if np.isfinite(gap_fraction) else None,
    }

    adaptive_cfg = config["decision_gates"]["adaptive_promotion"]
    crop_cfg = config["decision_gates"]["crop_registration"]
    scale_cfg = config["decision_gates"]["scale_matched_operator"]
    minimum_ok = len(test_sensors) >= int(config["decision_gates"]["minimum_valid_devices"])
    gates: dict[str, dict[str, Any]] = {
        "adaptive_promotion": {
            "selected_method": selected_adaptive,
            "stress_delta_ge_0p05": bool(adaptive_stress["estimate"] >= float(adaptive_cfg["stress_rank1_delta_at_least"])),
            "stress_delta_ci_low_gt_zero": bool(adaptive_stress["lo95"] > float(adaptive_cfg["stress_rank1_delta_ci_low_greater_than"])),
            "clean_delta_ge_minus_0p01": bool(adaptive_clean["estimate"] >= float(adaptive_cfg["clean_rank1_delta_at_least"])),
            "no_stress_condition_delta_below_minus_0p05": bool(condition_rows["estimate"].min() >= float(adaptive_cfg["no_single_stress_condition_delta_below"])),
            "minimum_20_devices": minimum_ok,
        },
        "crop_registration": {
            "selected_factor": selected_crop,
            "rank1_delta_ge_0p20": bool(crop_row["estimate"] >= float(crop_cfg["rank1_delta_at_least"])),
            "rank1_delta_ci_low_gt_zero": bool(crop_row["lo95"] > float(crop_cfg["rank1_delta_ci_low_greater_than"])),
            "fraction_clean_to_raw_gap_closed_ge_0p50": bool(np.isfinite(gap_fraction) and gap_fraction >= float(crop_cfg["fraction_clean_to_raw_crop_gap_closed_at_least"])),
            "minimum_20_devices": minimum_ok,
        },
        "scale_matched_operator": {
            "selected_factor": selected_scale,
            "noninferiority_ci_low_ge_minus_0p025": bool(scale_row["lo95"] >= float(scale_cfg["rank1_delta_ci_low_at_least"])),
            "improvement_ci_low_gt_zero": bool(scale_row["lo95"] > 0.0),
            "minimum_20_devices": minimum_ok,
        },
    }
    for family in ("adaptive_promotion", "crop_registration"):
        gates[family]["all_required_gates_pass"] = bool(
            all(value for value in gates[family].values() if isinstance(value, bool))
        )
    gates["scale_matched_operator"]["noninferiority_pass"] = bool(
        gates["scale_matched_operator"]["noninferiority_ci_low_ge_minus_0p025"] and minimum_ok
    )
    gates["scale_matched_operator"]["improvement_supported"] = bool(
        gates["scale_matched_operator"]["improvement_ci_low_gt_zero"] and minimum_ok
    )

    compare_nested(gap_result, summary["crop_gap_diagnostic"], "summary.crop_gap_diagnostic")
    compare_nested(gates, summary["decision_gates"], "summary.decision_gates")
    compare_nested(
        {
            "method_query_condition_groups": test_ties,
            "registration_query_factor_groups": test_reg_ties,
        },
        summary["strict_top_ties"],
        "summary.strict_top_ties",
    )

    key_bootstrap = {
        row["endpoint"]: {
            "estimate": float(row["estimate"]),
            "lo95": float(row["lo95"]),
            "hi95": float(row["hi95"]),
        }
        for row in bootstrap.to_dict("records")
    }
    primary = test_a.set_index("method").loc["classic_ncc"]
    adaptive = test_a.set_index("method").loc[selected_adaptive]
    return {
        "schema_version": 1,
        "status": "PASS",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "verifier_independence": {
            "experiment_module_imported": False,
            "ranks_metrics_selections_bootstrap_and_gates_recomputed": True,
        },
        "protocol_id": protocol_id,
        "authenticated_inputs": {
            "development_devices": 20,
            "sealed_test_devices": 20,
            "device_overlap": 0,
            "development_payload_files_sha256_verified": 180,
            "sealed_test_payload_files_sha256_verified": 180,
            "development_manifest_sha256": sha256_file(ROOT / "data" / "development" / "manifest.json"),
            "sealed_test_manifest_sha256": manifest_hash,
            "frozen_dev_choices_sha256": frozen_hash,
            "sealed_test_open_receipt_sha256": open_hash,
        },
        "chronology": {
            "development_payload_verified_at_utc": dev_receipt["verified_at_utc"],
            "sealed_test_opened_at_utc": open_receipt["opened_at_utc"],
            "sealed_test_payload_verified_at_utc": test_receipt["verified_at_utc"],
            "hash_anchored_order_valid": True,
        },
        "completeness": {
            "queries_per_cohort": 80,
            "gallery_devices": 20,
            "method_pair_scores_per_cohort": 67200,
            "registration_pair_scores_per_cohort": 17600,
            "nonfinite_numeric_values": 0,
            "exact_score_tie_groups": 0,
        },
        "development_selection": {
            "adaptive_candidate": selected_adaptive,
            "crop80_factor": selected_crop,
            "scale50_factor": selected_scale,
        },
        "sealed_test_key_outcomes": {
            "classic_ncc_clean_rank1": float(primary["device_macro_clean_rank1"]),
            "classic_ncc_stress_rank1": float(primary["device_macro_stress_rank1"]),
            "selected_adaptive_clean_rank1": float(adaptive["device_macro_clean_rank1"]),
            "selected_adaptive_stress_rank1": float(adaptive["device_macro_stress_rank1"]),
            "bootstrap": key_bootstrap,
            "crop_gap_diagnostic": gap_result,
            "decision_gates": gates,
        },
        "test_summary_sha256": sha256_file(SUMMARY_PATH),
        "verifier_script_sha256": sha256_file(Path(__file__)),
    }


def main() -> int:
    try:
        report = verify()
    except Exception as exc:  # Fail closed while leaving a machine-readable audit trail.
        report = {
            "schema_version": 1,
            "status": "FAIL",
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "verifier_script_sha256": sha256_file(Path(__file__)),
        }
        atomic_json(OUTPUT_PATH, report)
        print(json.dumps(report, indent=2), file=sys.stderr)
        return 1
    atomic_json(OUTPUT_PATH, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
