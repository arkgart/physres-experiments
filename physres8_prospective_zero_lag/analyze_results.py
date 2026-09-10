#!/usr/bin/env python3
"""Frozen pair-level PHYSRES8 confirmatory analysis for completed score files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import yaml

from generate_package import SCORE_FIELDS


ROOT = Path(__file__).resolve().parent
SCORE_COLUMNS = {
    "registered": "registered_zero_lag_ncc",
    "unregistered": "unregistered_zero_lag_ncc",
    "shift": "fixed_nonwrapping_shift_ncc",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def auc_ties(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int8)
    score = np.asarray(score, dtype=np.float64)
    positive = score[y == 1]
    negative = score[y == 0]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    comparisons = positive[:, None] - negative[None, :]
    return float((np.sum(comparisons > 0) + 0.5 * np.sum(comparisons == 0)) / comparisons.size)


def percentile_interval(values: list[float]) -> list[float]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if len(finite) == 0:
        return [float("nan"), float("nan")]
    return [float(np.quantile(finite, 0.025, method="linear")), float(np.quantile(finite, 0.975, method="linear"))]


def exact_sign_flip(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.abs(values) > 1e-15]
    observed = abs(float(values.mean())) if len(values) else 0.0
    if len(values) > 20:
        raise ValueError("Exact enumeration is limited to 20 nonzero units")
    extreme = 0
    total = 2 ** len(values)
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(float(np.mean(values * np.asarray(signs)))) if len(values) else 0.0
        extreme += statistic >= observed - 1e-15
    return {"units_nonzero": int(len(values)), "assignments": int(total), "two_sided_p": float(extreme / total)}


def build_join(root: Path, scores_path: Path, split: str) -> list[dict[str, Any]]:
    trials = {row["trial_id"]: row for row in read_rows(root / "templates" / "trials.csv")}
    keys = {row["trial_id"]: row for row in read_rows(root / "templates" / "trial_key.private.csv")}
    plan = {row["plan_id"]: row for row in read_rows(root / "templates" / "capture_plan.csv")}
    score_fields: list[str]
    with scores_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        score_fields = list(reader.fieldnames or [])
        score_rows = list(reader)
    if score_fields != SCORE_FIELDS:
        raise ValueError(f"scores schema mismatch; expected {SCORE_FIELDS}, received {score_fields}")
    expected = {trial_id for trial_id, row in trials.items() if row["split"] == split}
    received = [row["trial_id"] for row in score_rows if row["trial_id"] in expected]
    if len(received) != len(set(received)) or set(received) != expected:
        raise ValueError(
            f"Expected exactly {len(expected)} {split} trial scores; got {len(received)} rows, "
            f"missing={len(expected - set(received))}, duplicate={len(received) - len(set(received))}"
        )
    joined: list[dict[str, Any]] = []
    for score in score_rows:
        trial_id = score["trial_id"]
        if trial_id not in expected:
            continue
        trial = trials[trial_id]
        key = keys[trial_id]
        probe = plan[trial["probe_plan_id"]]
        values = {name: float(score[column]) for name, column in SCORE_COLUMNS.items()}
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError(f"Non-finite primary/control score for {trial_id}")
        if score["registration_status"] != "PASS" and score["used_failure_floor"].lower() != "true":
            raise ValueError(f"Registration failure lacks frozen floor score: {trial_id}")
        joined.append({
            **trial, **key, **values,
            "content_instance_id": probe["content_instance_id"],
            "media_role": probe["media_role"],
            "primary": trial["is_primary"].lower() == "true",
        })
    return joined


def labels_and_scores(rows: list[dict[str, Any]], method: str) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray([row["ground_truth_class"] == "same_device" for row in rows], dtype=np.int8)
    score = np.asarray([row[method] for row in rows], dtype=np.float64)
    return y, score


def pair_margins(rows: list[dict[str, Any]], method: str) -> dict[str, float]:
    grouped: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["pair_id"], row["reference_device_id"], row["content_instance_id"])
        group = "live" if row["ground_truth_class"] == "same_device" else "replay"
        grouped[key][group].append(float(row[method]))
    device_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (pair_id, device_id, content_id), values in grouped.items():
        if len(values["live"]) != 1 or len(values["replay"]) != 2:
            raise ValueError(
                f"Primary group {pair_id}/{device_id}/{content_id} requires one live and two displays; "
                f"got {len(values['live'])}/{len(values['replay'])}"
            )
        device_values[(pair_id, device_id)].append(values["live"][0] - float(np.mean(values["replay"])))
    pair_values: dict[str, list[float]] = defaultdict(list)
    for (pair_id, _device_id), values in device_values.items():
        if len(values) != 3:
            raise ValueError(f"Each device requires three primary subjects; {pair_id} has {len(values)}")
        pair_values[pair_id].append(float(np.mean(values)))
    result: dict[str, float] = {}
    for pair_id, values in pair_values.items():
        if len(values) != 2:
            raise ValueError(f"Each pair requires two cameras; {pair_id} has {len(values)}")
        result[pair_id] = float(np.mean(values))
    return result


def analyze(root: Path, scores_path: Path, split: str, bootstrap_replicates: int, seed: int) -> dict[str, Any]:
    all_rows = build_join(root, scores_path, split)
    rows = [row for row in all_rows if row["primary"]]
    pair_ids = sorted({row["pair_id"] for row in rows})
    expected_pairs = 10 if split == "sealed_test" else 5
    if len(pair_ids) != expected_pairs:
        raise ValueError(f"Expected {expected_pairs} analysis pairs, found {len(pair_ids)}")
    per_pair_rows = {pair: [row for row in rows if row["pair_id"] == pair] for pair in pair_ids}
    aucs: dict[str, float] = {}
    margins: dict[str, dict[str, float]] = {}
    for method in SCORE_COLUMNS:
        y, score = labels_and_scores(rows, method)
        aucs[method] = auc_ties(y, score)
        margins[method] = pair_margins(rows, method)
    pair_registered = np.asarray([margins["registered"][pair] for pair in pair_ids])
    pair_reg_minus_shift = np.asarray([
        margins["registered"][pair] - margins["shift"][pair] for pair in pair_ids
    ])
    rng = np.random.default_rng(seed)
    bootstrap: dict[str, list[float]] = defaultdict(list)
    for _ in range(bootstrap_replicates):
        sampled = rng.integers(0, len(pair_ids), size=len(pair_ids))
        sampled_rows = [row for index in sampled for row in per_pair_rows[pair_ids[int(index)]]]
        iteration_aucs: dict[str, float] = {}
        iteration_margins: dict[str, float] = {}
        for method in SCORE_COLUMNS:
            y, score = labels_and_scores(sampled_rows, method)
            iteration_aucs[method] = auc_ties(y, score)
            sampled_pair_margin = [margins[method][pair_ids[int(index)]] for index in sampled]
            iteration_margins[method] = float(np.mean(sampled_pair_margin))
            bootstrap[f"auc_{method}"].append(iteration_aucs[method])
            bootstrap[f"margin_{method}"].append(iteration_margins[method])
        bootstrap["delta_auc_registered_unregistered"].append(iteration_aucs["registered"] - iteration_aucs["unregistered"])
        bootstrap["delta_auc_registered_shift"].append(iteration_aucs["registered"] - iteration_aucs["shift"])
        bootstrap["delta_margin_registered_shift"].append(iteration_margins["registered"] - iteration_margins["shift"])

    estimates = {
        "auc_registered": aucs["registered"],
        "auc_unregistered": aucs["unregistered"],
        "auc_shift": aucs["shift"],
        "delta_auc_registered_unregistered": aucs["registered"] - aucs["unregistered"],
        "delta_auc_registered_shift": aucs["registered"] - aucs["shift"],
        "margin_registered": float(pair_registered.mean()),
        "margin_unregistered": float(np.mean(list(margins["unregistered"].values()))),
        "margin_shift": float(np.mean(list(margins["shift"].values()))),
        "delta_margin_registered_shift": float(pair_reg_minus_shift.mean()),
    }
    intervals = {name: percentile_interval(values) for name, values in bootstrap.items()}
    return {
        "status": "ANALYSIS_COMPLETE",
        "split": split,
        "analysis_unit": "same_model_physical_pair",
        "pairs": len(pair_ids),
        "primary_trials": len(rows),
        "bootstrap_replicates": bootstrap_replicates,
        "estimates": estimates,
        "percentile_95_intervals": intervals,
        "pair_registered_margins": margins["registered"],
        "exact_sign_flip_registered_margin": exact_sign_flip(pair_registered),
        "exact_sign_flip_registered_minus_shift_margin": exact_sign_flip(pair_reg_minus_shift),
    }


def promotion(result: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    threshold = config["inference"]["promotion"]
    estimates = result["estimates"]
    intervals = result["percentile_95_intervals"]
    criteria = {
        "registered_auc_at_least_0_80": estimates["auc_registered"] >= threshold["registered_auc_minimum"],
        "registered_auc_lower_above_chance": intervals["auc_registered"][0] > threshold["auc_lower_95_must_exceed"],
        "registered_margin_lower_above_zero": intervals["margin_registered"][0] > threshold["paired_margin_lower_95_must_exceed"],
        "registered_minus_shift_auc_lower_above_zero": intervals["delta_auc_registered_shift"][0] > threshold["registered_minus_shift_lower_95_must_exceed"],
        "registered_minus_shift_margin_lower_above_zero": intervals["delta_margin_registered_shift"][0] > threshold["registered_minus_shift_lower_95_must_exceed"],
    }
    registration_claim = {
        "delta_auc_at_least_0_03": estimates["delta_auc_registered_unregistered"] >= threshold["registration_delta_auc_minimum"],
        "delta_auc_lower_above_zero": intervals["delta_auc_registered_unregistered"][0] > threshold["registration_delta_auc_lower_95_must_exceed"],
    }
    return {
        "prnu_scorer_promoted": all(criteria.values()),
        "registration_improvement_supported": all(registration_claim.values()),
        "criteria": criteria,
        "registration_claim_criteria": registration_claim,
    }


def write_synthetic_scores(root: Path, destination: Path, seed: int) -> None:
    """Create deterministic nonphysical scores solely to exercise the analysis code."""

    keys = {row["trial_id"]: row for row in read_rows(root / "templates" / "trial_key.private.csv")}
    trials = read_rows(root / "templates" / "trials.csv")
    rows: list[dict[str, object]] = []
    for trial in trials:
        trial_id = trial["trial_id"]
        digest = hashlib.sha256(f"{seed}|{trial_id}".encode()).digest()
        integers = np.frombuffer(digest[:24], dtype=np.uint64).astype(np.float64)
        noise = integers / np.float64(np.iinfo(np.uint64).max) - 0.5
        same = keys[trial_id]["ground_truth_class"] == "same_device"
        registered = (0.070 if same else -0.010) + 0.024 * noise[0]
        unregistered = (0.018 if same else 0.002) + 0.036 * noise[1]
        shifted = 0.020 * noise[2]
        rows.append({
            "trial_id": trial_id,
            "registered_zero_lag_ncc": f"{registered:.12g}",
            "unregistered_zero_lag_ncc": f"{unregistered:.12g}",
            "fixed_nonwrapping_shift_ncc": f"{shifted:.12g}",
            "classic_pce_secondary": "",
            "registration_status": "PASS", "used_failure_floor": "false",
            "gallery_template_sha256": "0" * 64, "probe_fingerprint_sha256": "1" * 64,
            "registration_record_id": "SYNTHETIC", "scorer_code_sha256": "2" * 64,
            "scored_utc": "SYNTHETIC",
        })
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scores", type=Path, default=ROOT / "templates" / "scores.csv")
    parser.add_argument("--split", choices=("dev", "sealed_test"), default="sealed_test")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load((args.root / "study_config.yaml").read_text())
    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="physres8-analysis-") as temporary:
            synthetic_path = Path(temporary) / "synthetic_scores.csv"
            write_synthetic_scores(args.root, synthetic_path, int(config["random_seed"]))
            result = analyze(
                args.root, synthetic_path, args.split,
                int(config["inference"]["bootstrap_replicates"]), int(config["random_seed"]),
            )
        result["data_origin"] = "SYNTHETIC_SOFTWARE_TEST_ONLY"
    else:
        result = analyze(
            args.root, args.scores, args.split,
            int(config["inference"]["bootstrap_replicates"]), int(config["random_seed"]),
        )
    result["promotion"] = promotion(result, config)
    if args.self_test:
        if result["estimates"]["auc_registered"] < 0.95:
            raise AssertionError("Synthetic registered AUC is unexpectedly weak")
        if result["estimates"]["delta_auc_registered_unregistered"] <= 0:
            raise AssertionError("Synthetic registration delta is not positive")
        result["status"] = "PASS_SYNTHETIC_ANALYSIS_SELF_TEST"
    encoded = json.dumps(result, indent=2, sort_keys=True)
    print(encoded)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
