#!/usr/bin/env python3
"""Run the complete score-fusion software path on synthetic, nonstudy data."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from design import (
    DESIGN_STATUS,
    generate_fold_maps,
    generate_schedule,
    schedule_sha256,
    validate_design,
)
from fusion import compute_pad_prediction_digest, run_confirmatory_analysis
from integrity import sha256_file


ROOT = Path(__file__).resolve().parent
STATUS = "SYNTHETIC_SOFTWARE_ACCEPTANCE_ONLY__NO_PHYSICAL_EVIDENCE"


def fold_maps_for_fusion() -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    design_maps = generate_fold_maps()
    outer: dict[str, list[str]] = {}
    inner: dict[str, dict[str, list[str]]] = {}
    for outer_entry in design_maps["outer_folds"]:
        fold = outer_entry["outer_fold_id"]
        outer[fold] = list(outer_entry["test_islands"])
        inner[fold] = {
            item["inner_fold_id"]: list(item["validation_islands"])
            for item in outer_entry["inner_folds"]
        }
    return outer, inner


def make_synthetic_long_scores(seed: int = 20260821) -> tuple[pd.DataFrame, dict, dict, dict]:
    """Generate exact 2,400-cell schedule and five fold-specific PAD slices."""

    schedule = generate_schedule(seed, 1)
    design_audit = validate_design(schedule, generate_fold_maps(), takes_per_cell=1)
    outer, inner = fold_maps_for_fusion()
    outer_by_island = {
        island: fold for fold, islands in outer.items() for island in islands
    }
    rng = np.random.default_rng(seed)

    island_pad = {island: rng.normal(0.0, 0.14) for island in outer_by_island}
    island_ncc = {island: rng.normal(0.0, 0.08) for island in outer_by_island}
    base_rows: list[dict[str, Any]] = []
    for row in schedule:
        island = row["island_id"]
        attack = int(row["scheduled_class"] != "BONA_FIDE")
        low = int(row["scheduled_light"] == "LOW")
        eis_on = int(row["scheduled_eis"] == "EIS_ON")
        p2 = int(row["session_id"] == "P2")
        dp02 = int(row["scheduled_class"] == "REPLAY_DP02")
        pad_base = (
            -0.38
            + 1.08 * attack
            - 0.25 * attack * low
            - 0.10 * attack * eis_on
            + 0.04 * attack * p2
            - 0.06 * attack * dp02
            + island_pad[island]
            + rng.normal(0.0, 0.86)
        )
        # A recorder-NCC attenuation pattern is injected solely to make a strong
        # positive acceptance fixture. It is not an empirical assumption.
        ncc = (
            0.52
            - 0.58 * attack
            - 0.10 * low
            - 0.04 * eis_on
            + island_ncc[island]
            + rng.normal(0.0, 0.30)
        )
        if rng.random() < (0.012 + 0.010 * low):
            ncc = np.nan
        display = (
            "NONE"
            if row["scheduled_class"] == "BONA_FIDE"
            else row["scheduled_class"].removeprefix("REPLAY_")
        )
        base_rows.append(
            {
                "artifact_status": STATUS,
                "scheduled_cell_id": row["scheduled_cell_id"],
                "island": island,
                "outer_fold": outer_by_island[island],
                "label_attack": attack,
                "session": row["session_id"],
                "light": row["scheduled_light"],
                "eis": row["scheduled_eis"],
                "unit_position": row["capture_unit_id"].split("-")[-1],
                "display_condition": display,
                "ncc_fisher_z": ncc,
                "_pad_base": pad_base,
            }
        )

    long_rows: list[dict[str, Any]] = []
    for fold_index, fold in enumerate(sorted(outer)):
        fold_rng = np.random.default_rng(seed + 1000 + fold_index)
        fold_offset = fold_rng.normal(0.0, 0.015)
        held_islands = set(outer[fold])
        for row in base_rows:
            copy = {key: value for key, value in row.items() if key != "_pad_base"}
            copy["analysis_outer_fold"] = fold
            if row["island"] in held_islands:
                copy["pad_model_id"] = f"{fold}__OUTER_HELDOUT"
            else:
                inner_group = next(
                    group
                    for group, prediction_islands in inner[fold].items()
                    if row["island"] in prediction_islands
                )
                copy["pad_model_id"] = f"{fold}__INNER__{inner_group}"
            copy["pad_logit"] = float(row["_pad_base"] + fold_offset + fold_rng.normal(0.0, 0.035))
            long_rows.append(copy)
    long_frame = pd.DataFrame(long_rows)
    return long_frame, outer, inner, {
        "status": STATUS,
        "design_audit": design_audit,
        "schedule_sha256": schedule_sha256(schedule),
        "score_rows": int(len(long_frame)),
        "scheduled_cells": int(long_frame["scheduled_cell_id"].nunique()),
        "analysis_fold_copies_per_cell": 5,
        "split_specific_pad_models": int(long_frame["pad_model_id"].nunique()),
        "generator_note": (
            "Scores are artificial Gaussian fixtures. Fold-specific PAD perturbations test table "
            "routing but do not represent trained neural-network checkpoints."
        ),
    }


def make_pad_provenance_contract(
    scores: pd.DataFrame,
    outer: dict[str, list[str]],
    inner: dict[str, dict[str, list[str]]],
) -> dict[str, dict[str, Any]]:
    """Create deterministic synthetic split receipts for structural acceptance."""

    all_islands = set(scores["island"].astype(str).unique())
    receipts: dict[str, dict[str, Any]] = {}
    for fold, held_values in outer.items():
        held = set(held_values)
        outer_training = all_islands - held
        definitions: list[tuple[str, str, set[str], set[str]]] = [
            (f"{fold}__OUTER_HELDOUT", "OUTER_HELDOUT", outer_training, held)
        ]
        for inner_group, prediction_values in inner[fold].items():
            prediction = set(prediction_values)
            definitions.append(
                (
                    f"{fold}__INNER__{inner_group}",
                    "INNER_CROSSFIT",
                    outer_training - prediction,
                    prediction,
                )
            )
        for model_id, role, training, prediction in definitions:
            model_rows = scores.loc[scores["pad_model_id"].eq(model_id)]
            receipts[model_id] = {
                "role": role,
                "training_islands": sorted(training),
                "prediction_islands": sorted(prediction),
                "analysis_outer_fold": fold,
                # Synthetic hashes are deterministic receipt fixtures, not claims
                # that a neural checkpoint was trained or physically captured.
                "checkpoint_sha256": hashlib.sha256(
                    f"synthetic-checkpoint::{model_id}".encode("utf-8")
                ).hexdigest(),
                "prediction_digest": compute_pad_prediction_digest(model_rows),
            }
    if len(receipts) != 25:
        raise RuntimeError(f"expected 25 synthetic PAD receipts, found {len(receipts)}")
    return receipts


def _write_schedule_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run(output_dir: Path, seed: int, bootstraps: int) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scores, outer, inner, generator = make_synthetic_long_scores(seed)
    schedule = generate_schedule(seed, 1)
    schedule_path = output_dir / "synthetic_draft_schedule.jsonl"
    _write_schedule_jsonl(schedule_path, schedule)
    schedule_contract = {
        "mode": "SYNTHETIC_ACCEPTANCE",
        "status": DESIGN_STATUS,
        "schedule_path": str(schedule_path.resolve()),
        "schedule_sha256": sha256_file(schedule_path),
        "takes_per_cell": 1,
        "expected_cell_count": len(schedule),
        "expected_scheduled_cell_ids": sorted(
            row["scheduled_cell_id"] for row in schedule
        ),
    }
    provenance_contract = make_pad_provenance_contract(scores, outer, inner)
    analysis = run_confirmatory_analysis(
        scores,
        inner,
        schedule_contract=schedule_contract,
        pad_provenance_contract=provenance_contract,
        outer_fold_map=outer,
        n_bootstrap=bootstraps,
        bootstrap_seed=seed + 77,
        model_seed=seed + 88,
    )
    scores_path = output_dir / "synthetic_fold_specific_scores.csv"
    oof_path = output_dir / "synthetic_outer_oof_predictions.csv"
    analysis_path = output_dir / "synthetic_analysis.json"
    scores.to_csv(scores_path, index=False)
    analysis["oof_predictions"].to_csv(oof_path, index=False)
    serializable = {key: value for key, value in analysis.items() if key != "oof_predictions"}
    report = {
        "status": STATUS,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "generator": generator,
        "analysis": _jsonable(serializable),
    }
    analysis_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        "status": STATUS,
        "artifacts": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in (schedule_path, scores_path, oof_path, analysis_path)
        },
        "code": {
            name: sha256_file(ROOT / name)
            for name in ("design.py", "fusion.py", "synthetic_dry_run.py")
        },
    }
    manifest_path = output_dir / "synthetic_artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "status": STATUS,
        "verdict": analysis["verdict"],
        "metrics": analysis["metrics"],
        "bootstrap": analysis["bootstrap"],
        "gates": analysis["gates"],
        "paths": {
            "schedule": str(schedule_path),
            "scores": str(scores_path),
            "oof": str(oof_path),
            "analysis": str(analysis_path),
            "manifest": str(manifest_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--bootstraps", type=int, default=20_000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "synthetic_dry_run")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, args.seed, args.bootstraps), indent=2))


if __name__ == "__main__":
    main()
