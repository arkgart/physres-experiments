#!/usr/bin/env python3
"""Independent verification of draft and synthetic artifacts.

This verifier intentionally does not import design.py, fusion.py, qc.py,
power_simulation.py, or synthetic_dry_run.py. It reads package artifacts and
writes only ``artifacts/independent_package_verification.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
ISLANDS = tuple(f"I{i:02d}" for i in range(1, 11))
SUBJECTS = tuple(f"P{i:02d}" for i in range(1, 6))
UNITS = ("C01", "C02")
SESSIONS = ("P1", "P2")
LIGHTS = ("NORMAL", "LOW")
EIS_STATES = ("EIS_OFF", "EIS_ON")
CLASSES = ("BONA_FIDE", "REPLAY_DP01", "REPLAY_DP02")
CLASS_COMPONENT = {"BONA_FIDE": "BONA_FIDE", "REPLAY_DP01": "DP01", "REPLAY_DP02": "DP02"}
CELL_RE = re.compile(
    r"^(I(?:0[1-9]|10))-(P0[1-5])-(C0[12])-(P[12])-(NORMAL|LOW)-"
    r"(EIS_(?:OFF|ON))-(BONA_FIDE|DP0[12])-(R[12])$"
)
SYNTHETIC_STATUS = "SYNTHETIC_SOFTWARE_ACCEPTANCE_ONLY__NO_PHYSICAL_EVIDENCE"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def balanced_operators(
    rows: list[dict[str, Any]], fields: tuple[str, ...]
) -> bool:
    grouped: dict[tuple[Any, ...], Counter[str]] = defaultdict(Counter)
    for row in rows:
        grouped[tuple(row.get(field) for field in fields)][str(row.get("operator_id"))] += 1
    for key, counts in grouped.items():
        island = str(key[0])
        if set(counts) != {f"{island}-O01", f"{island}-O02"}:
            return False
        if len(set(counts.values())) != 1:
            return False
    return True


def verify_design(directory: Path, expected_rows: int, expected_takes: int, failures: list[str]) -> dict[str, Any]:
    schedule_path = directory / "draft_schedule.jsonl"
    audit_path = directory / "draft_design_audit.json"
    fold_path = directory / "draft_fold_maps.json"
    rows = read_jsonl(schedule_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    folds = json.loads(fold_path.read_text(encoding="utf-8"))
    prefix = directory.name
    check(len(rows) == expected_rows, f"{prefix}: row count", failures)
    for key in ("scheduled_cell_id", "attempt_id", "clip_id", "schedule_order_id"):
        values = [row.get(key) for row in rows]
        check(all(values) and len(values) == len(set(values)), f"{prefix}: duplicate/missing {key}", failures)
    check(all(row.get("attempt_id") == row.get("clip_id") for row in rows), f"{prefix}: clip/attempt alias", failures)
    check(all(row.get("attempt_id") == f"{row.get('scheduled_cell_id')}-T0" for row in rows), f"{prefix}: T0 lineage", failures)
    check({row.get("take_number") for row in rows} == set(range(1, expected_takes + 1)), f"{prefix}: take set", failures)
    check(
        all(CELL_RE.fullmatch(str(row.get("scheduled_cell_id", ""))) for row in rows),
        f"{prefix}: scheduled-cell ID syntax",
        failures,
    )
    island_counts = pd.Series([row["island_id"] for row in rows]).value_counts()
    check(set(island_counts.index) == set(ISLANDS) and island_counts.nunique() == 1, f"{prefix}: island balance", failures)
    classes = pd.Series([row["scheduled_class"] for row in rows]).value_counts()
    check(
        set(classes.index) == {"BONA_FIDE", "REPLAY_DP01", "REPLAY_DP02"}
        and classes.nunique() == 1,
        f"{prefix}: class balance",
        failures,
    )
    expected_cells = {
        (island, f"{island}-{subject}", f"{island}-{unit}", session, light, eis, klass, take)
        for island in ISLANDS
        for subject in SUBJECTS
        for unit in UNITS
        for session in SESSIONS
        for light in LIGHTS
        for eis in EIS_STATES
        for klass in CLASSES
        for take in range(1, expected_takes + 1)
    }
    observed_cells = Counter(
        (
            row.get("island_id"), row.get("subject_id"), row.get("capture_unit_id"),
            row.get("session_id"), row.get("scheduled_light"), row.get("scheduled_eis"),
            row.get("scheduled_class"), row.get("take_number"),
        )
        for row in rows
    )
    check(set(observed_cells) == expected_cells and set(observed_cells.values()) == {1}, f"{prefix}: exact full-factorial coverage", failures)

    lineage_ok = True
    for row in rows:
        island = str(row.get("island_id"))
        subject = str(row.get("subject_id")).split("-")[-1]
        unit = str(row.get("capture_unit_id")).split("-")[-1]
        klass = str(row.get("scheduled_class"))
        take = int(row.get("take_number", -1))
        expected_id = (
            f"{island}-{subject}-{unit}-{row.get('session_id')}-{row.get('scheduled_light')}-"
            f"{row.get('scheduled_eis')}-{CLASS_COMPONENT.get(klass, 'INVALID')}-R{take}"
        )
        expected_display = None if klass == "BONA_FIDE" else f"{island}-DP{klass[-2:]}"
        lineage_ok &= (
            row.get("scheduled_cell_id") == expected_id
            and row.get("scheduled_take_id") == f"R{take}"
            and row.get("technical_take_id") == "T0"
            and row.get("requested_eis") == row.get("scheduled_eis")
            and row.get("display_id") == expected_display
            and row.get("source_unit_id") == f"{island}-SRC01"
            and row.get("source_session_id") == row.get("session_id")
            and row.get("room_id") == f"{island}-ROOM01"
            and row.get("capture_status") == "SCHEDULED"
            and row.get("design_status") == "DRAFT_NOT_FROZEN"
            and row.get("generator_version") == "physres6-design-1.0.0"
        )
    check(bool(lineage_ok), f"{prefix}: identifier/source/display lineage", failures)

    source_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(field) for field in (
            "island_id", "subject_id", "session_id", "scheduled_light", "scheduled_eis"
        ))
        source_groups[key].append(row)
    source_ok = len(source_groups) == 400
    for group in source_groups.values():
        source_ok &= len({row.get("source_id") for row in group}) == 1
        source_ok &= len({row.get("prompt_id") for row in group}) == 1
        prompt = str(group[0].get("prompt_id", ""))
        source_ok &= len(prompt) == 4 and prompt.isdigit()
        per_class = Counter(row.get("scheduled_class") for row in group)
        source_ok &= per_class == Counter({klass: 2 * expected_takes for klass in CLASSES})
    check(bool(source_ok), f"{prefix}: source/prompt matching", failures)

    operator_groupings = (
        ("island_id",), ("island_id", "session_id"), ("island_id", "subject_id"),
        ("island_id", "capture_unit_id"), ("island_id", "scheduled_light"),
        ("island_id", "scheduled_eis"), ("island_id", "scheduled_class"),
        ("island_id", "scheduled_take_id"), ("island_id", "early_late"),
        ("island_id", "session_id", "subject_id"),
        ("island_id", "session_id", "capture_unit_id"),
        ("island_id", "session_id", "scheduled_light"),
        ("island_id", "session_id", "scheduled_eis"),
        ("island_id", "session_id", "scheduled_class"),
        ("island_id", "session_id", "early_late"),
        ("island_id", "session_id", "early_late", "scheduled_class"),
    )
    check(all(balanced_operators(rows, fields) for fields in operator_groupings), f"{prefix}: operator marginal balance", failures)

    check([row.get("global_schedule_order") for row in rows] == list(range(1, expected_rows + 1)), f"{prefix}: global order", failures)
    for island in ISLANDS:
        for session in SESSIONS:
            values = sorted(
                int(row["schedule_order"])
                for row in rows
                if row.get("island_id") == island and row.get("session_id") == session
            )
            check(values == list(range(1, len(values) + 1)), f"{prefix}: session order {island}/{session}", failures)

    check(sha256_file(schedule_path) == audit["jsonl_file_sha256"], f"{prefix}: schedule file hash", failures)
    check(canonical_sha256(rows) == audit["schedule_sha256"], f"{prefix}: canonical schedule hash", failures)
    check(sha256_file(fold_path) == audit["fold_map_file_sha256"], f"{prefix}: fold file hash", failures)
    check(canonical_sha256(folds) == audit["fold_validation"]["fold_map_sha256"], f"{prefix}: canonical fold hash", failures)
    outer = folds["outer_folds"]
    test_islands = [island for fold in outer for island in fold["test_islands"]]
    check(len(outer) == 5 and test_islands == list(ISLANDS), f"{prefix}: outer folds", failures)
    for fold_index, fold in enumerate(outer, start=1):
        train = set(fold["training_islands"])
        test = set(fold["test_islands"])
        expected_test = {f"I{2 * fold_index - 1:02d}", f"I{2 * fold_index:02d}"}
        check(test == expected_test and train == set(ISLANDS) - expected_test, f"{prefix}: outer leakage/map", failures)
        validation = [island for item in fold["inner_folds"] for island in item["validation_islands"]]
        check(len(fold["inner_folds"]) == 4 and Counter(validation) == Counter(train), f"{prefix}: inner coverage", failures)
        for inner in fold["inner_folds"]:
            valid = set(inner["validation_islands"])
            inner_train = set(inner["training_islands"])
            check(len(valid) == 2 and inner_train == train - valid, f"{prefix}: inner leakage/map", failures)
    return {
        "rows": len(rows),
        "takes": expected_takes,
        "full_factorial": True,
        "source_prompt_matching": True,
        "operator_balance": True,
        "schedule_file_sha256": sha256_file(schedule_path),
        "fold_file_sha256": sha256_file(fold_path),
    }


def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores, sample_weight=weights))


def independent_bootstrap(oof: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    islands = sorted(oof["island"].unique())
    row_islands = oof["island"].to_numpy()
    labels = oof["label_attack"].to_numpy(int)
    pad = oof["pad_score"].to_numpy(float)
    fusion = oof["fusion_score"].to_numpy(float)
    generator = np.random.default_rng(seed)
    deltas = np.empty(n)
    for index in range(n):
        sampled = generator.choice(islands, size=10, replace=True)
        counts = {island: int(np.sum(sampled == island)) for island in islands}
        weights = np.asarray([counts[island] for island in row_islands], dtype=float)
        deltas[index] = weighted_auc(labels, fusion, weights) - weighted_auc(labels, pad, weights)
    return deltas


def display_mask(frame: pd.DataFrame, display: str) -> np.ndarray:
    labels = frame["label_attack"].to_numpy(int)
    attack = (labels == 1) & frame["display_condition"].eq(display).to_numpy()
    attack_ids = frame.loc[attack, "scheduled_cell_id"].astype(str)
    bona_ids = set(
        value.replace(f"-{display}-", "-BONA_FIDE-") for value in attack_ids
    )
    bona = (labels == 0) & frame["scheduled_cell_id"].astype(str).isin(bona_ids).to_numpy()
    return attack | bona


def contains_exact_promote(value: Any) -> bool:
    if isinstance(value, dict):
        return any(contains_exact_promote(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_exact_promote(item) for item in value)
    return value == "PROMOTE"


def independent_prediction_digest(rows: pd.DataFrame) -> str:
    ordered = rows.loc[:, ["scheduled_cell_id", "pad_logit"]].copy()
    ordered["scheduled_cell_id"] = ordered["scheduled_cell_id"].astype(str)
    ordered["pad_logit"] = pd.to_numeric(ordered["pad_logit"], errors="coerce")
    ordered = ordered.sort_values("scheduled_cell_id", kind="stable")
    pairs = [
        [cell_id, None if pd.isna(value) else float(value).hex()]
        for cell_id, value in ordered.itertuples(index=False, name=None)
    ]
    return hashlib.sha256(
        json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_synthetic(failures: list[str]) -> dict[str, Any]:
    directory = ROOT / "artifacts" / "synthetic_dry_run"
    manifest = json.loads((directory / "synthetic_artifact_manifest.json").read_text())
    check(manifest.get("status") == SYNTHETIC_STATUS, "synthetic manifest status", failures)
    for name, facts in manifest["artifacts"].items():
        path = directory / name
        check(path.stat().st_size == facts["bytes"], f"synthetic {name}: byte count", failures)
        check(sha256_file(path) == facts["sha256"], f"synthetic {name}: hash", failures)
    for name, expected in manifest["code"].items():
        check(sha256_file(ROOT / name) == expected, f"synthetic code changed: {name}", failures)
    report = json.loads((directory / "synthetic_analysis.json").read_text())
    check(report.get("status") == SYNTHETIC_STATUS, "synthetic status label", failures)
    check(not contains_exact_promote(report), "synthetic report contains confirmatory PROMOTE", failures)
    recorded = report["analysis"]
    check(
        recorded.get("verdict") in {"SYNTHETIC_PIPELINE_PASS", "SYNTHETIC_PIPELINE_FAIL"},
        "synthetic verdict namespace",
        failures,
    )
    check(
        recorded.get("numerical_verdict") in {"NUMERICAL_GATES_PASS", "NUMERICAL_GATES_FAIL"}
        and recorded.get("attribution_gate", {}).get("status") == "NOT_APPLICABLE_SYNTHETIC"
        and recorded.get("attribution_gate", {}).get("passed") is False,
        "synthetic numerical/attribution verdict separation",
        failures,
    )
    # Exact receipt digests use IEEE-754 hex values; request pandas' round-trip
    # parser so the CSV representation is restored to the original binary float.
    scores = pd.read_csv(
        directory / "synthetic_fold_specific_scores.csv", float_precision="round_trip"
    )
    oof = pd.read_csv(
        directory / "synthetic_outer_oof_predictions.csv", float_precision="round_trip"
    )
    check(
        "artifact_status" in scores and scores["artifact_status"].eq(SYNTHETIC_STATUS).all(),
        "synthetic long-score row labels",
        failures,
    )
    check(
        "artifact_status" in oof and oof["artifact_status"].eq(SYNTHETIC_STATUS).all(),
        "synthetic OOF row labels",
        failures,
    )
    check(
        len(scores) == 12_000
        and scores["scheduled_cell_id"].nunique() == 2_400
        and scores["analysis_outer_fold"].nunique() == 5
        and scores["pad_model_id"].nunique() == 25,
        "synthetic long-score topology",
        failures,
    )
    fold_counts = scores.groupby("scheduled_cell_id")["analysis_outer_fold"].nunique()
    check(len(fold_counts) == 2_400 and fold_counts.eq(5).all(), "synthetic five-fold copies", failures)
    check(len(oof) == 2400 and oof["scheduled_cell_id"].nunique() == 2400, "synthetic OOF coverage", failures)

    schedule_audit = recorded.get("schedule_contract_audit", {})
    schedule_artifact = schedule_audit.get("schedule_artifact", {}) or {}
    synthetic_schedule = directory / "synthetic_draft_schedule.jsonl"
    check(
        schedule_audit.get("mode") == "SYNTHETIC_ACCEPTANCE"
        and schedule_audit.get("expected_cell_count") == 2_400
        and schedule_artifact.get("verified") is True
        and schedule_artifact.get("row_count") == 2_400
        and schedule_artifact.get("schedule_sha256") == sha256_file(synthetic_schedule),
        "synthetic schedule contract audit",
        failures,
    )
    provenance = recorded.get("pad_provenance_audit", {})
    check(
        provenance.get("verified") is True
        and provenance.get("n_models") == 25
        and provenance.get("proves_upstream_training_execution") is False,
        "synthetic PAD provenance audit",
        failures,
    )
    receipt_ok = True
    models = provenance.get("models", [])
    receipt_ok &= len(models) == 25
    by_model = {str(item.get("model_id")): item for item in models}
    expected_fold_models: dict[str, dict[str, Any]] = {}
    for fold_index in range(1, 6):
        fold = f"OF{fold_index}"
        held = {f"I{2 * fold_index - 1:02d}", f"I{2 * fold_index:02d}"}
        outer_train = set(ISLANDS) - held
        expected_fold_models[f"{fold}__OUTER_HELDOUT"] = {
            "role": "OUTER_HELDOUT",
            "fold": fold,
            "training": outer_train,
            "prediction": held,
        }
        ordered_train = sorted(outer_train)
        for inner_index in range(1, 5):
            prediction = set(ordered_train[2 * (inner_index - 1) : 2 * inner_index])
            model_id = f"{fold}__INNER__{fold}-IF{inner_index}"
            expected_fold_models[model_id] = {
                "role": "INNER_CROSSFIT",
                "fold": fold,
                "training": outer_train - prediction,
                "prediction": prediction,
            }
    receipt_ok &= set(by_model) == set(expected_fold_models)
    for receipt in models:
        model_id = receipt.get("model_id")
        model_rows = scores.loc[scores["pad_model_id"].eq(model_id)]
        expected = expected_fold_models.get(str(model_id), {})
        receipt_ok &= not model_rows.empty
        receipt_ok &= receipt.get("role") == expected.get("role")
        receipt_ok &= receipt.get("analysis_outer_fold") == expected.get("fold")
        receipt_ok &= set(receipt.get("training_islands", [])) == expected.get("training")
        receipt_ok &= set(receipt.get("prediction_islands", [])) == expected.get("prediction")
        receipt_ok &= set(model_rows["island"].astype(str)) == set(receipt.get("prediction_islands", []))
        receipt_ok &= set(model_rows["analysis_outer_fold"].astype(str)) == {str(receipt.get("analysis_outer_fold"))}
        receipt_ok &= independent_prediction_digest(model_rows) == receipt.get("prediction_digest")
        receipt_ok &= re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("checkpoint_sha256", ""))) is not None
        receipt_ok &= set(receipt.get("training_islands", [])).isdisjoint(receipt.get("prediction_islands", []))
    fold_receipts = provenance.get("folds", [])
    receipt_ok &= len(fold_receipts) == 5
    for fold_index, fold_receipt in enumerate(fold_receipts, start=1):
        fold = f"OF{fold_index}"
        receipt_ok &= fold_receipt.get("analysis_outer_fold") == fold
        receipt_ok &= fold_receipt.get("verified") is True
        receipt_ok &= fold_receipt.get("outer_model_id") == f"{fold}__OUTER_HELDOUT"
        receipt_ok &= set(fold_receipt.get("inner_model_ids", [])) == {
            f"{fold}__INNER__{fold}-IF{inner_index}" for inner_index in range(1, 5)
        }
    check(bool(receipt_ok), "synthetic PAD receipt/digest structure", failures)

    labels = oof["label_attack"].to_numpy(int)
    pad_auc = float(roc_auc_score(labels, oof["pad_score"]))
    fusion_auc = float(roc_auc_score(labels, oof["fusion_score"]))
    delta = fusion_auc - pad_auc
    check(math.isclose(pad_auc, recorded["metrics"]["auc_pad"], abs_tol=1e-14), "synthetic PAD AUC", failures)
    check(math.isclose(fusion_auc, recorded["metrics"]["auc_fusion"], abs_tol=1e-14), "synthetic fusion AUC", failures)
    check(math.isclose(delta, recorded["metrics"]["delta_auc"], abs_tol=1e-14), "synthetic delta AUC", failures)
    pad_decision = oof["pad_score"].to_numpy() >= oof["pad_threshold"].to_numpy()
    fusion_decision = oof["fusion_score"].to_numpy() >= oof["fusion_threshold"].to_numpy()
    check(np.array_equal(pad_decision.astype(int), oof["pad_decision_attack"].to_numpy(int)), "synthetic PAD decisions", failures)
    check(np.array_equal(fusion_decision.astype(int), oof["fusion_decision_attack"].to_numpy(int)), "synthetic fusion decisions", failures)
    bona = labels == 0
    bpcer_delta = float(np.mean(fusion_decision[bona]) - np.mean(pad_decision[bona]))
    check(math.isclose(bpcer_delta, recorded["metrics"]["bpcer_delta"], abs_tol=1e-14), "synthetic BPCER delta", failures)

    condition_deltas: list[float] = []
    for column, levels in (
        ("session", ("P1", "P2")),
        ("light", ("NORMAL", "LOW")),
        ("eis", ("EIS_OFF", "EIS_ON")),
        ("unit_position", ("C01", "C02")),
    ):
        for level in levels:
            mask = oof[column].eq(level).to_numpy()
            condition_deltas.append(float(roc_auc_score(labels[mask], oof.loc[mask, "fusion_score"]) - roc_auc_score(labels[mask], oof.loc[mask, "pad_score"])))
    for display in ("DP01", "DP02"):
        mask = display_mask(oof, display)
        condition_deltas.append(float(roc_auc_score(labels[mask], oof.loc[mask, "fusion_score"]) - roc_auc_score(labels[mask], oof.loc[mask, "pad_score"])))
    recorded_condition = [item["delta_auc"] for item in recorded["condition_deltas"]]
    check(np.allclose(condition_deltas, recorded_condition, atol=1e-14), "synthetic condition deltas", failures)

    bootstrap = independent_bootstrap(
        oof,
        int(recorded["bootstrap"]["n_bootstrap"]),
        int(recorded["bootstrap"]["seed"]),
    )
    lower, upper = np.quantile(bootstrap, [0.025, 0.975], method="linear")
    check(math.isclose(float(lower), recorded["bootstrap"]["lower_95"], abs_tol=1e-14), "synthetic bootstrap low", failures)
    check(math.isclose(float(upper), recorded["bootstrap"]["upper_95"], abs_tol=1e-14), "synthetic bootstrap high", failures)
    check(int(recorded["bootstrap"]["n_bootstrap"]) == 20_000, "synthetic bootstrap count", failures)
    return {
        "rows": len(oof),
        "auc_pad": pad_auc,
        "auc_fusion": fusion_auc,
        "delta_auc": delta,
        "bpcer_delta": bpcer_delta,
        "bootstrap_lower_95": float(lower),
        "bootstrap_upper_95": float(upper),
        "condition_count": len(condition_deltas),
        "status": report["status"],
        "verdict": recorded["verdict"],
        "schedule_contract_verified": schedule_artifact.get("verified") is True,
        "pad_receipts_verified": provenance.get("verified") is True,
        "pad_receipts_prove_training_execution": provenance.get("proves_upstream_training_execution"),
    }


def main() -> None:
    failures: list[str] = []
    design_one = verify_design(ROOT / "artifacts" / "draft_design_1take", 2400, 1, failures)
    design_two = verify_design(ROOT / "artifacts" / "draft_design_2take", 4800, 2, failures)
    power_path = ROOT / "artifacts" / "power_consistency_diagnostic.json"
    power = json.loads(power_path.read_text())
    check(power["decision"] == "BLOCK_FREEZE__AMEND_POWER_CLAUSE", "power freeze blocker", failures)
    check(sha256_file(ROOT / "power_simulation.py") == power["simulation_code_sha256"], "power code hash", failures)
    for screen in power["score_level_screens"]:
        check(screen["studies"] == 10_000, "power study count", failures)
        check(screen["gate_power"]["all"]["normal_95_half_width"] <= 0.01, "power MC half width", failures)
    synthetic = verify_synthetic(failures)
    freeze = json.loads((ROOT / "freeze_record.template.json").read_text())
    check(freeze["status"] == "TEMPLATE_NOT_FROZEN", "freeze template status", failures)
    result = {
        "status": "PASS" if not failures else "FAIL",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "draft design and synthetic software outputs only; no physical media/results",
        "failures": failures,
        "design_one_take": design_one,
        "design_two_take": design_two,
        "power_decision": power["decision"],
        "synthetic": synthetic,
        "freeze_status": freeze["status"],
        "verifier_code_sha256": sha256_file(Path(__file__).resolve()),
    }
    output = ROOT / "artifacts" / "independent_package_verification.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **result}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
