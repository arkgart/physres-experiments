from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score


PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from fusion import (  # noqa: E402
    AnalysisInvariantError,
    _finalize_verdict,
    compute_pad_prediction_digest,
    paired_island_bootstrap,
    run_confirmatory_analysis,
    select_apcer_threshold,
    validate_schedule,
)


def test_confirmatory_numerical_pass_cannot_bypass_missing_attribution_gate() -> None:
    verdict, attribution = _finalize_verdict("CONFIRMATORY", True)
    assert verdict == "NO_PROMOTION"
    assert attribution["passed"] is False
    assert attribution["positive_verdict_available"] is False
    assert "AUTHENTICATED_EXTERNAL_GATE_REQUIRED" in attribution["status"]


def _synthetic_scores(seed: int = 751) -> tuple[pd.DataFrame, dict, dict]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    outer: dict[str, list[str]] = {}
    for island_number in range(1, 11):
        island = f"I{island_number:02d}"
        fold = f"F{(island_number - 1) // 2 + 1}"
        outer.setdefault(fold, []).append(island)
        island_pad = rng.normal(0.0, 0.25)
        island_ncc = rng.normal(0.0, 0.18)
        for session in ("P1", "P2"):
            for light in ("NORMAL", "LOW"):
                for eis in ("EIS_OFF", "EIS_ON"):
                    for unit in ("C01", "C02"):
                        stem = f"{island}-P01-{unit}-{session}-{light}-{eis}"
                        # PAD is moderately informative; NCC supplies independent
                        # signal.  Both retain island and condition variability.
                        pad_bf = rng.normal(-0.10 + island_pad, 1.05)
                        ncc_bf = rng.normal(-0.55 + island_ncc, 0.75)
                        rows.append(
                            {
                                "scheduled_cell_id": f"{stem}-BONA_FIDE-R1",
                                "island": island,
                                "outer_fold": fold,
                                "label_attack": 0,
                                "session": session,
                                "light": light,
                                "eis": eis,
                                "unit_position": unit,
                                "display_condition": "NONE",
                                "pad_logit": pad_bf,
                                "ncc_fisher_z": ncc_bf,
                                "operator": f"{island}-O01",
                            }
                        )
                        for display, offset in (("DP01", 0.0), ("DP02", -0.08)):
                            rows.append(
                                {
                                    "scheduled_cell_id": f"{stem}-{display}-R1",
                                    "island": island,
                                    "outer_fold": fold,
                                    "label_attack": 1,
                                    "session": session,
                                    "light": light,
                                    "eis": eis,
                                    "unit_position": unit,
                                    "display_condition": display,
                                    "pad_logit": rng.normal(
                                        0.38 + island_pad + offset, 1.05
                                    ),
                                    "ncc_fisher_z": rng.normal(
                                        0.72 + island_ncc + offset, 0.75
                                    ),
                                    "operator": f"{island}-O02",
                                }
                            )

    base = pd.DataFrame(rows)
    # NCC is a cell property and is copied exactly into all five fold slices.
    base.loc[base.index[103], "ncc_fisher_z"] = np.nan
    base.loc[base.index[311], "ncc_fisher_z"] = np.nan

    long_slices: list[pd.DataFrame] = []
    for fold_index, fold in enumerate(sorted(outer)):
        fold_slice = base.copy()
        fold_slice["analysis_outer_fold"] = fold
        # Stand in for genuinely fold-specific inner-OOF/eight-island PAD fits.
        # The deterministic offsets make accidental cross-slice reuse visible.
        fold_slice["pad_logit"] = fold_slice["pad_logit"] + 0.035 * fold_index
        long_slices.append(fold_slice)
    frame = pd.concat(long_slices, ignore_index=True)
    # Exercise fold-specific training-only median imputation.
    missing_cell = base.loc[base.index[17], "scheduled_cell_id"]
    frame.loc[
        frame["analysis_outer_fold"].eq("F3")
        & frame["scheduled_cell_id"].eq(missing_cell),
        "pad_logit",
    ] = np.nan

    inner: dict[str, dict[str, list[str]]] = {}
    all_islands = sorted(frame["island"].unique())
    for fold, held in outer.items():
        training = [island for island in all_islands if island not in held]
        inner[fold] = {
            f"V{pair_index + 1}": training[2 * pair_index : 2 * pair_index + 2]
            for pair_index in range(4)
        }
    frame["pad_model_id"] = ""
    for fold, held in outer.items():
        fold_mask = frame["analysis_outer_fold"].eq(fold)
        frame.loc[
            fold_mask & frame["island"].isin(held), "pad_model_id"
        ] = f"{fold}__OUTER_HELDOUT"
        for inner_group, prediction_islands in inner[fold].items():
            frame.loc[
                fold_mask & frame["island"].isin(prediction_islands),
                "pad_model_id",
            ] = f"{fold}__INNER__{inner_group}"
    assert frame["pad_model_id"].ne("").all()
    return frame, outer, inner


def _schedule_contract(
    frame: pd.DataFrame,
    *,
    mode: str = "UNIT_TEST",
    status: str | None = None,
) -> dict:
    ids = sorted(frame["scheduled_cell_id"].astype(str).unique())
    if status is None:
        status = {
            "UNIT_TEST": "UNIT_TEST_ONLY",
            "SYNTHETIC_ACCEPTANCE": "DRAFT_NOT_FROZEN",
            "CONFIRMATORY": "FROZEN_BEFORE_E",
        }[mode]
    return {
        "mode": mode,
        "status": status,
        "schedule_sha256": "a" * 64,
        "takes_per_cell": 1,
        "expected_cell_count": len(ids),
        "expected_scheduled_cell_ids": ids,
    }


def _bind_schedule_artifact(
    contract: dict, frame: pd.DataFrame, directory: pathlib.Path
) -> dict:
    status = contract["status"]
    unique = frame.drop_duplicates("scheduled_cell_id", keep="first")
    rows = [
        {
            "scheduled_cell_id": str(row.scheduled_cell_id),
            "design_status": status,
            "scheduled_take_id": str(row.scheduled_cell_id).rsplit("-", 1)[-1],
        }
        for row in unique.itertuples(index=False)
    ]
    path = directory / "schedule.jsonl"
    path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    bound = copy.deepcopy(contract)
    bound["schedule_path"] = str(path)
    bound["schedule_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return bound


def _pad_provenance_contract(frame: pd.DataFrame, outer: dict, inner: dict) -> dict:
    contract: dict[str, dict] = {}
    all_islands = set(frame["island"].astype(str).unique())
    for fold, held_list in outer.items():
        held = set(held_list)
        training = all_islands - held
        definitions = [
            (f"{fold}__OUTER_HELDOUT", "OUTER_HELDOUT", training, held)
        ]
        for inner_group, prediction_list in inner[fold].items():
            prediction = set(prediction_list)
            definitions.append(
                (
                    f"{fold}__INNER__{inner_group}",
                    "INNER_CROSSFIT",
                    training - prediction,
                    prediction,
                )
            )
        for model_id, role, fitting, prediction in definitions:
            model_rows = frame.loc[frame["pad_model_id"].eq(model_id)]
            contract[model_id] = {
                "role": role,
                "training_islands": sorted(fitting),
                "prediction_islands": sorted(prediction),
                "analysis_outer_fold": fold,
                "checkpoint_sha256": hashlib.sha256(
                    f"checkpoint::{model_id}".encode()
                ).hexdigest(),
                "prediction_digest": compute_pad_prediction_digest(model_rows),
            }
    return contract


def _small_run(
    frame: pd.DataFrame,
    outer: dict,
    inner: dict,
    *,
    schedule_contract: dict | None = None,
    pad_provenance_contract: dict | None = None,
) -> dict:
    if schedule_contract is None:
        schedule_contract = _schedule_contract(frame)
    if pad_provenance_contract is None:
        pad_provenance_contract = _pad_provenance_contract(frame, outer, inner)
    return run_confirmatory_analysis(
        frame,
        inner,
        schedule_contract=schedule_contract,
        pad_provenance_contract=pad_provenance_contract,
        outer_fold_map=outer,
        c_grid=(0.01, 0.1),
        n_bootstrap=40,
        bootstrap_seed=991,
        model_seed=442,
    )


def _expand_to_protocol_2400(frame: pd.DataFrame) -> pd.DataFrame:
    copies: list[pd.DataFrame] = []
    for subject_number in range(1, 6):
        subject = f"P{subject_number:02d}"
        subject_rows = frame.copy()
        subject_rows["scheduled_cell_id"] = subject_rows["scheduled_cell_id"].str.replace(
            "-P01-", f"-{subject}-", regex=False
        )
        subject_rows["pad_logit"] = subject_rows["pad_logit"] + 0.004 * subject_number
        subject_rows["ncc_fisher_z"] = (
            subject_rows["ncc_fisher_z"] + 0.003 * subject_number
        )
        copies.append(subject_rows)
    expanded = pd.concat(copies, ignore_index=True)
    assert expanded["scheduled_cell_id"].nunique() == 2_400
    return expanded


def test_threshold_is_largest_tie_safe_finite_boundary() -> None:
    assert select_apcer_threshold([0.1, 0.2, 0.3, 0.4], max_apcer=0.25) == 0.2
    assert select_apcer_threshold([0.1, 0.1, 0.2, 0.4], max_apcer=0.25) == 0.1
    assert np.isneginf(select_apcer_threshold([np.nan, np.inf]))
    assert np.isneginf(select_apcer_threshold([0.1, np.nan]))
    with pytest.raises(ValueError):
        select_apcer_threshold([0.1], max_apcer=1.0)


def test_nested_outer_analysis_is_complete_deterministic_and_metadata_free() -> None:
    frame, outer, inner = _synthetic_scores()
    result = _small_run(frame, outer, inner)
    metadata_changed = frame.copy()
    # Deliberately make an extra metadata field a perfect label shortcut.  It
    # still cannot alter either model because the predictor firewall is fixed.
    metadata_changed["operator"] = np.where(
        metadata_changed["label_attack"].eq(1), "ATTACK_OPERATOR", "BF_OPERATOR"
    )
    repeat = _small_run(metadata_changed, outer, inner)

    oof = result["oof_predictions"]
    repeat_oof = repeat["oof_predictions"]
    assert len(oof) * 5 == len(frame)
    assert oof["scheduled_cell_id"].is_unique
    assert set(oof["scheduled_cell_id"]) == set(frame["scheduled_cell_id"])
    np.testing.assert_array_equal(oof["pad_score"], repeat_oof["pad_score"])
    np.testing.assert_array_equal(oof["fusion_score"], repeat_oof["fusion_score"])
    assert result["bootstrap"] == repeat["bootstrap"]
    assert result["configuration"]["metadata_predictors"] == []
    assert result["verdict"] != "PROMOTE"
    assert result["verdict"].startswith("UNIT_TEST_")
    assert result["schedule_contract_audit"]["mode"] == "UNIT_TEST"
    assert result["pad_provenance_audit"]["verified"] is True
    assert result["pad_provenance_audit"]["proves_upstream_training_execution"] is False
    assert result["pad_provenance_audit"]["n_models"] == 25
    assert result["configuration"]["features"] == {
        "PAD": ["pad_logit"],
        "PAD+NCC": ["pad_logit", "ncc_fisher_z"],
    }
    assert not result["failed_folds"]
    assert len(result["folds"]) == 5
    assert len(result["condition_deltas"]) == 10
    assert len(result["leave_one_island_out"]) == 10
    assert result["bootstrap"]["valid_replicates"] == 40
    assert np.isfinite(oof[["pad_score", "fusion_score"]].to_numpy()).all()

    for fold in result["folds"]:
        assert not set(fold["training_islands"]) & set(fold["heldout_islands"])
        assert len(fold["training_islands"]) == 8
        assert len(fold["heldout_islands"]) == 2
        for method in ("PAD", "PAD+NCC"):
            report = fold["methods"][method]
            assert report["selected_C"] in (0.01, 0.1)
            assert report["threshold_source"].startswith("leave-one-inner-pair-out")
            assert len(report["inner_crossfit"]) == 4
            for inner_split in report["inner_crossfit"]:
                assert not set(inner_split["fitting_islands"]) & set(
                    inner_split["validation_islands"]
                )

    display_slices = {
        item["level"]: item
        for item in result["condition_deltas"]
        if item["dimension"] == "display"
    }
    assert set(display_slices) == {"DP01", "DP02"}
    assert all(item["matched_bona_fide"] for item in display_slices.values())
    assert all(item["n_bona_fide"] == item["n_attack"] for item in display_slices.values())


def test_bootstrap_cluster_weights_equal_literal_duplicate_islands() -> None:
    rows = []
    for index in range(10):
        island = f"I{index + 1:02d}"
        rows.extend(
            [
                {
                    "island": island,
                    "label_attack": 0,
                    "pad_score": 0.10 + 0.02 * index,
                    "fusion_score": 0.08 + 0.01 * index,
                },
                {
                    "island": island,
                    "label_attack": 1,
                    "pad_score": 0.42 + 0.015 * index,
                    "fusion_score": 0.53 + 0.012 * index,
                },
            ]
        )
    predictions = pd.DataFrame(rows)
    seed = 6767
    reported = paired_island_bootstrap(predictions, n_bootstrap=1, seed=seed)

    islands = sorted(predictions["island"].unique())
    sampled = np.random.default_rng(seed).choice(islands, size=10, replace=True)
    literal = pd.concat(
        [predictions.loc[predictions["island"].eq(island)] for island in sampled],
        ignore_index=True,
    )
    expected = roc_auc_score(literal["label_attack"], literal["fusion_score"]) - roc_auc_score(
        literal["label_attack"], literal["pad_score"]
    )
    assert reported["valid_replicates"] == 1
    assert reported["mean_delta"] == pytest.approx(expected, abs=1e-15)
    assert reported["lower_95"] == pytest.approx(expected, abs=1e-15)
    assert reported["upper_95"] == pytest.approx(expected, abs=1e-15)


def test_other_analysis_fold_pad_logits_cannot_change_current_fold() -> None:
    frame, outer, inner = _synthetic_scores(812)
    base = _small_run(frame, outer, inner)
    changed = frame.copy()
    other_slice = changed["analysis_outer_fold"].eq("F2")
    changed.loc[other_slice, "pad_logit"] = (
        changed.loc[other_slice, "pad_logit"].fillna(0.0) * -100.0 + 500.0
    )
    perturbed = _small_run(changed, outer, inner)

    base_f1 = next(item for item in base["folds"] if item["outer_fold"] == "F1")
    changed_f1 = next(item for item in perturbed["folds"] if item["outer_fold"] == "F1")
    # F1 consumes only the F1 slice. An extreme mutation of every PAD logit in
    # another analysis slice cannot alter its fits, threshold, or predictions.
    assert base_f1 == changed_f1
    base_f1_oof = base["oof_predictions"].loc[
        base["oof_predictions"]["analysis_outer_fold"].eq("F1"),
        ["scheduled_cell_id", "pad_score", "fusion_score"],
    ].reset_index(drop=True)
    changed_f1_oof = perturbed["oof_predictions"].loc[
        perturbed["oof_predictions"]["analysis_outer_fold"].eq("F1"),
        ["scheduled_cell_id", "pad_score", "fusion_score"],
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_f1_oof, changed_f1_oof, check_exact=True)


def test_long_table_coverage_consistency_and_pad_finiteness_are_enforced() -> None:
    frame, outer, inner = _synthetic_scores(884)
    schedule = _schedule_contract(frame)
    provenance = _pad_provenance_contract(frame, outer, inner)

    missing_copy = frame.drop(index=frame.index[0]).reset_index(drop=True)
    with pytest.raises(AnalysisInvariantError, match="all five analysis folds"):
        validate_schedule(
            missing_copy,
            inner_pair_map=inner,
            schedule_contract=schedule,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
        )


def test_schedule_contract_is_mandatory_exact_and_mode_gated() -> None:
    frame, outer, inner = _synthetic_scores(119)
    provenance = _pad_provenance_contract(frame, outer, inner)

    with pytest.raises(AnalysisInvariantError, match="schedule_contract is required"):
        run_confirmatory_analysis(
            frame,
            inner,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
            c_grid=(0.01,),
            n_bootstrap=1,
        )

    undersized_confirmatory = _schedule_contract(frame, mode="CONFIRMATORY")
    with pytest.raises(AnalysisInvariantError, match="requires exactly 2400"):
        run_confirmatory_analysis(
            frame,
            inner,
            schedule_contract=undersized_confirmatory,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
        )

    frozen_ids = _schedule_contract(frame)
    unknown = frame.copy()
    original_id = unknown.loc[unknown.index[0], "scheduled_cell_id"]
    unknown.loc[
        unknown["scheduled_cell_id"].eq(original_id), "scheduled_cell_id"
    ] = "I99-UNKNOWN-SCHEDULED-CELL"
    with pytest.raises(AnalysisInvariantError, match="does not exactly match"):
        run_confirmatory_analysis(
            unknown,
            inner,
            schedule_contract=frozen_ids,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
            c_grid=(0.01,),
            n_bootstrap=1,
        )

    metadata_tamper = frame.copy()
    target_id = metadata_tamper.loc[metadata_tamper.index[0], "scheduled_cell_id"]
    target = metadata_tamper["scheduled_cell_id"].eq(target_id)
    metadata_tamper.loc[target, "label_attack"] = 1 - metadata_tamper.loc[
        target, "label_attack"
    ]
    with pytest.raises(AnalysisInvariantError, match="lineage disagrees"):
        run_confirmatory_analysis(
            metadata_tamper,
            inner,
            schedule_contract=frozen_ids,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
            c_grid=(0.01,),
            n_bootstrap=1,
        )


def test_synthetic_2400_pipeline_can_never_emit_promote(tmp_path: pathlib.Path) -> None:
    frame, outer, inner = _synthetic_scores(1201)
    expanded = _expand_to_protocol_2400(frame)
    synthetic_contract = _bind_schedule_artifact(
        _schedule_contract(expanded, mode="SYNTHETIC_ACCEPTANCE"),
        expanded,
        tmp_path,
    )
    result = _small_run(
        expanded,
        outer,
        inner,
        schedule_contract=synthetic_contract,
        pad_provenance_contract=_pad_provenance_contract(expanded, outer, inner),
    )
    assert result["schedule_contract_audit"]["expected_cell_count"] == 2_400
    assert result["verdict"] in {
        "SYNTHETIC_PIPELINE_PASS",
        "SYNTHETIC_PIPELINE_FAIL",
    }
    assert result["verdict"] != "PROMOTE"


def test_nonunit_schedule_artifact_hash_and_content_fail_closed(
    tmp_path: pathlib.Path,
) -> None:
    frame, outer, inner = _synthetic_scores(1881)
    expanded = _expand_to_protocol_2400(frame)
    contract = _bind_schedule_artifact(
        _schedule_contract(expanded, mode="SYNTHETIC_ACCEPTANCE"),
        expanded,
        tmp_path,
    )
    provenance = _pad_provenance_contract(expanded, outer, inner)
    schedule_path = pathlib.Path(contract["schedule_path"])
    original = schedule_path.read_text(encoding="utf-8")

    schedule_path.write_text(original + "\n", encoding="utf-8")
    with pytest.raises(AnalysisInvariantError, match="SHA-256 mismatch"):
        validate_schedule(
            expanded,
            inner_pair_map=inner,
            schedule_contract=contract,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
        )

    status_tamper = original.replace(
        '"design_status":"DRAFT_NOT_FROZEN"',
        '"design_status":"FROZEN_BEFORE_E"',
        1,
    )
    schedule_path.write_text(status_tamper, encoding="utf-8")
    content_bound = copy.deepcopy(contract)
    content_bound["schedule_sha256"] = hashlib.sha256(
        schedule_path.read_bytes()
    ).hexdigest()
    with pytest.raises(AnalysisInvariantError, match="row statuses"):
        validate_schedule(
            expanded,
            inner_pair_map=inner,
            schedule_contract=content_bound,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
        )


def test_pad_split_receipts_are_required_and_digest_bound() -> None:
    frame, outer, inner = _synthetic_scores(516)
    schedule = _schedule_contract(frame)
    provenance = _pad_provenance_contract(frame, outer, inner)

    with pytest.raises(AnalysisInvariantError, match="pad_provenance_contract is required"):
        run_confirmatory_analysis(
            frame,
            inner,
            schedule_contract=schedule,
            outer_fold_map=outer,
            c_grid=(0.01,),
            n_bootstrap=1,
        )

    changed = frame.copy()
    changed.loc[changed.index[0], "pad_logit"] += 0.125
    with pytest.raises(AnalysisInvariantError, match="prediction digest mismatch"):
        run_confirmatory_analysis(
            changed,
            inner,
            schedule_contract=schedule,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
            c_grid=(0.01,),
            n_bootstrap=1,
        )

    bad_split = copy.deepcopy(provenance)
    outer_model = "F1__OUTER_HELDOUT"
    bad_split[outer_model]["training_islands"] = bad_split[outer_model][
        "training_islands"
    ][1:]
    with pytest.raises(AnalysisInvariantError, match="incorrect split islands"):
        run_confirmatory_analysis(
            frame,
            inner,
            schedule_contract=schedule,
            pad_provenance_contract=bad_split,
            outer_fold_map=outer,
            c_grid=(0.01,),
            n_bootstrap=1,
        )

    changed_ncc = frame.copy()
    changed_ncc.loc[changed_ncc.index[0], "ncc_fisher_z"] += 1.0
    with pytest.raises(AnalysisInvariantError, match="exactly consistent"):
        validate_schedule(
            changed_ncc,
            inner_pair_map=inner,
            schedule_contract=schedule,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
        )

    infinite_pad = frame.copy()
    infinite_pad.loc[infinite_pad.index[0], "pad_logit"] = np.inf
    with pytest.raises(AnalysisInvariantError, match="finite values or explicit missing"):
        validate_schedule(
            infinite_pad,
            inner_pair_map=inner,
            schedule_contract=schedule,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
        )

    wrong_outer = frame.copy()
    wrong_outer.loc[wrong_outer.index[0], "outer_fold"] = "F5"
    with pytest.raises(AnalysisInvariantError, match="multiple outer folds|disagrees"):
        validate_schedule(
            wrong_outer,
            inner_pair_map=inner,
            schedule_contract=schedule,
            pad_provenance_contract=provenance,
            outer_fold_map=outer,
        )


def test_bad_inner_map_is_rejected_and_constant_feature_fails_closed() -> None:
    frame, outer, inner = _synthetic_scores(943)
    broken = copy.deepcopy(inner)
    broken["F1"]["V1"][1] = broken["F1"]["V2"][0]
    with pytest.raises(AnalysisInvariantError, match="exactly cover|more than one"):
        validate_schedule(
            frame,
            inner_pair_map=broken,
            schedule_contract=_schedule_contract(frame),
            pad_provenance_contract=_pad_provenance_contract(frame, outer, inner),
            outer_fold_map=outer,
        )

    constant = frame.copy()
    constant["ncc_fisher_z"] = 0.5
    result = _small_run(constant, outer, inner)
    assert result["verdict"] == "UNIT_TEST_PIPELINE_FAIL"
    assert len(result["failed_folds"]) == 5
    assert not result["gates"]["no_fold_failure"]
    assert result["bootstrap"]["valid_replicates"] == 0
    assert (result["oof_predictions"]["fusion_decision_attack"] == 1).all()
