"""Confirmatory score-level PAD + PRNU fusion for the ten-island protocol.

The attack class is positive.  This module deliberately exposes only the two
pixel-derived predictors named in the protocol: ``pad_logit`` and
``ncc_fisher_z``.  Identifiers and acquisition metadata are used solely for
split construction and stratified reporting.

The central entry point is :func:`run_confirmatory_analysis`.  Its input is a
five-slice long table: each scheduled cell occurs once for every
``analysis_outer_fold``.  It expects PAD logits that were themselves produced
legitimately out of fold for that analysis slice:

* rows from an outer-training island contain cross-fitted PAD logits from the
  corresponding inner PAD fit; and
* rows from the two outer-test islands contain logits from the PAD model fit on
  all eight outer-training islands.

This module cannot prove that upstream provenance, but it prevents those rows
from leaking into imputation, scaling, fusion fitting, regularization choice,
or operating-threshold choice.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import warnings
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss, roc_auc_score


DEFAULT_C_GRID: tuple[float, ...] = (
    0.0001,
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "scheduled_cell_id",
    "island",
    "outer_fold",
    "analysis_outer_fold",
    "pad_model_id",
    "label_attack",
    "session",
    "light",
    "eis",
    "unit_position",
    "display_condition",
    "pad_logit",
    "ncc_fisher_z",
)

FEATURES: Mapping[str, tuple[str, ...]] = {
    "PAD": ("pad_logit",),
    "PAD+NCC": ("pad_logit", "ncc_fisher_z"),
}

CONDITION_LEVELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("session", ("P1", "P2")),
    ("light", ("NORMAL", "LOW")),
    ("eis", ("EIS_OFF", "EIS_ON")),
    ("unit_position", ("C01", "C02")),
)

ANALYSIS_MODES: tuple[str, ...] = (
    "CONFIRMATORY",
    "SYNTHETIC_ACCEPTANCE",
    "UNIT_TEST",
)

_HEX_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_SCHEDULED_CELL_ID = re.compile(
    r"^(I\d{2})-(P\d{2})-(C0[12])-(P[12])-(NORMAL|LOW)-"
    r"(EIS_(?:OFF|ON))-(BONA_FIDE|(?:REPLAY_)?DP0[12])-(R[12])(?:-T[01])?$"
)


class AnalysisInvariantError(ValueError):
    """Raised when an immutable design/split invariant is violated."""


class FoldFitError(RuntimeError):
    """A numerical fold failure that must produce a fail-closed verdict."""


def _finalize_verdict(
    analysis_mode: str, all_gates_pass: bool
) -> tuple[str, dict[str, Any]]:
    """Return a mode-scoped verdict without fabricating attribution evidence."""

    if analysis_mode == "CONFIRMATORY":
        return "NO_PROMOTION", {
            "status": "NOT_EVALUATED__AUTHENTICATED_EXTERNAL_GATE_REQUIRED",
            "passed": False,
            "positive_verdict_available": False,
        }
    if analysis_mode == "SYNTHETIC_ACCEPTANCE":
        return (
            "SYNTHETIC_PIPELINE_PASS" if all_gates_pass else "SYNTHETIC_PIPELINE_FAIL"
        ), {
            "status": "NOT_APPLICABLE_SYNTHETIC",
            "passed": False,
            "positive_verdict_available": False,
        }
    if analysis_mode == "UNIT_TEST":
        return (
            "UNIT_TEST_PIPELINE_PASS" if all_gates_pass else "UNIT_TEST_PIPELINE_FAIL"
        ), {
            "status": "NOT_APPLICABLE_UNIT_TEST",
            "passed": False,
            "positive_verdict_available": False,
        }
    raise AnalysisInvariantError(f"unknown analysis mode {analysis_mode!r}")


def _validate_schedule_contract(
    schedule_contract: Mapping[str, Any] | None,
    *,
    observed_cell_ids: Iterable[str],
) -> dict[str, Any]:
    """Bind analysis to an exact frozen, synthetic, or unit-test schedule."""

    if not isinstance(schedule_contract, Mapping):
        raise AnalysisInvariantError(
            "schedule_contract is required; analysis cannot run or promote without it"
        )
    required = {
        "mode",
        "status",
        "schedule_sha256",
        "takes_per_cell",
        "expected_cell_count",
        "expected_scheduled_cell_ids",
    }
    missing = sorted(required - set(schedule_contract))
    if missing:
        raise AnalysisInvariantError(
            f"schedule_contract is missing required fields {missing}"
        )

    mode = str(schedule_contract["mode"])
    status = str(schedule_contract["status"])
    if mode not in ANALYSIS_MODES:
        raise AnalysisInvariantError(
            f"schedule_contract.mode must be one of {list(ANALYSIS_MODES)}, found {mode!r}"
        )
    expected_status = {
        "CONFIRMATORY": "FROZEN_BEFORE_E",
        "SYNTHETIC_ACCEPTANCE": "DRAFT_NOT_FROZEN",
        "UNIT_TEST": "UNIT_TEST_ONLY",
    }[mode]
    if status != expected_status:
        raise AnalysisInvariantError(
            f"{mode} mode requires schedule status {expected_status!r}, found {status!r}"
        )

    schedule_sha256 = str(schedule_contract["schedule_sha256"])
    if _HEX_SHA256.fullmatch(schedule_sha256) is None:
        raise AnalysisInvariantError(
            "schedule_contract.schedule_sha256 must be exactly 64 hexadecimal characters"
        )

    takes_raw = schedule_contract["takes_per_cell"]
    count_raw = schedule_contract["expected_cell_count"]
    if isinstance(takes_raw, bool) or not isinstance(takes_raw, (int, np.integer)):
        raise AnalysisInvariantError("schedule_contract.takes_per_cell must be integer 1 or 2")
    takes_per_cell = int(takes_raw)
    if takes_per_cell not in {1, 2}:
        raise AnalysisInvariantError("schedule_contract.takes_per_cell must be 1 or 2")
    if isinstance(count_raw, bool) or not isinstance(count_raw, (int, np.integer)):
        raise AnalysisInvariantError("schedule_contract.expected_cell_count must be an integer")
    expected_count = int(count_raw)
    if expected_count <= 0:
        raise AnalysisInvariantError("schedule_contract.expected_cell_count must be positive")
    if mode in {"CONFIRMATORY", "SYNTHETIC_ACCEPTANCE"}:
        protocol_count = 2_400 * takes_per_cell
        if expected_count != protocol_count:
            raise AnalysisInvariantError(
                f"{mode} with takes_per_cell={takes_per_cell} requires exactly "
                f"{protocol_count} scheduled cells, found contract count {expected_count}"
            )

    raw_ids = schedule_contract["expected_scheduled_cell_ids"]
    if isinstance(raw_ids, (str, bytes, Mapping)) or not isinstance(raw_ids, Iterable):
        raise AnalysisInvariantError(
            "schedule_contract.expected_scheduled_cell_ids must be an iterable of IDs"
        )
    expected_ids_list: list[str] = []
    for value in raw_ids:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            raise AnalysisInvariantError("expected scheduled cell IDs may not be missing")
        cell_id = str(value)
        if not cell_id:
            raise AnalysisInvariantError("expected scheduled cell IDs may not be empty")
        expected_ids_list.append(cell_id)
    expected_ids = frozenset(expected_ids_list)
    if len(expected_ids_list) != len(expected_ids):
        raise AnalysisInvariantError(
            "schedule_contract.expected_scheduled_cell_ids contains duplicates"
        )
    if len(expected_ids) != expected_count:
        raise AnalysisInvariantError(
            "schedule_contract ID cardinality disagrees with expected_cell_count: "
            f"ids={len(expected_ids)}, count={expected_count}"
        )

    observed_ids = frozenset(str(value) for value in observed_cell_ids)
    missing_ids = sorted(expected_ids - observed_ids)
    unknown_ids = sorted(observed_ids - expected_ids)
    if len(observed_ids) != expected_count or missing_ids or unknown_ids:
        raise AnalysisInvariantError(
            "input scheduled_cell_id set does not exactly match schedule_contract; "
            f"observed_count={len(observed_ids)}, expected_count={expected_count}, "
            f"missing_examples={missing_ids[:5]}, unknown_examples={unknown_ids[:5]}"
        )

    artifact_audit: dict[str, Any] | None = None
    if mode in {"CONFIRMATORY", "SYNTHETIC_ACCEPTANCE"}:
        if "schedule_path" not in schedule_contract:
            raise AnalysisInvariantError(
                f"{mode} schedule_contract requires schedule_path"
            )
        artifact_audit = _validate_schedule_artifact(
            schedule_path=schedule_contract["schedule_path"],
            expected_sha256=schedule_sha256,
            expected_ids=expected_ids,
            expected_count=expected_count,
            expected_status=status,
            takes_per_cell=takes_per_cell,
        )

    ids_sha256 = hashlib.sha256(
        "\n".join(sorted(expected_ids)).encode("utf-8")
    ).hexdigest()
    return {
        "mode": mode,
        "status": status,
        "schedule_sha256": schedule_sha256.lower(),
        "takes_per_cell": takes_per_cell,
        "expected_cell_count": expected_count,
        "expected_ids_sha256": ids_sha256,
        "schedule_artifact": artifact_audit,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_schedule_artifact(path: Path) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise AnalysisInvariantError(f"cannot read schedule artifact {path}: {error}") from error
    stripped = text.strip()
    if not stripped:
        raise AnalysisInvariantError(f"schedule artifact {path} is empty")
    metadata: dict[str, Any] = {}
    payload: Any
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        rows: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise AnalysisInvariantError(
                    f"schedule artifact JSONL parse error at line {line_number}: {error}"
                ) from error
        payload = rows

    if isinstance(payload, list):
        rows = payload
        artifact_format = "JSON_ARRAY" if stripped.startswith("[") else "JSONL"
    elif isinstance(payload, Mapping):
        metadata = dict(payload)
        candidate = payload.get("rows", payload.get("schedule"))
        if not isinstance(candidate, list):
            raise AnalysisInvariantError(
                "schedule artifact JSON object must contain a rows or schedule list"
            )
        rows = candidate
        artifact_format = "JSON_OBJECT"
    else:
        raise AnalysisInvariantError("schedule artifact must contain JSON rows")
    if not rows or any(not isinstance(row, Mapping) for row in rows):
        raise AnalysisInvariantError("every schedule artifact row must be a JSON object")
    return list(rows), {"format": artifact_format, "metadata": metadata}


def _validate_schedule_artifact(
    *,
    schedule_path: Any,
    expected_sha256: str,
    expected_ids: frozenset[str],
    expected_count: int,
    expected_status: str,
    takes_per_cell: int,
) -> dict[str, Any]:
    if not isinstance(schedule_path, (str, Path)) or not str(schedule_path):
        raise AnalysisInvariantError("schedule_path must be a nonempty filesystem path")
    path = Path(schedule_path).expanduser().resolve()
    if not path.is_file():
        raise AnalysisInvariantError(f"schedule artifact does not exist: {path}")
    observed_sha256 = _file_sha256(path)
    if observed_sha256 != expected_sha256.lower():
        raise AnalysisInvariantError(
            "schedule artifact SHA-256 mismatch: "
            f"observed={observed_sha256}, contract={expected_sha256.lower()}"
        )
    rows, parsed = _load_schedule_artifact(path)
    if len(rows) != expected_count:
        raise AnalysisInvariantError(
            f"schedule artifact row count {len(rows)} != contract count {expected_count}"
        )
    try:
        artifact_ids = [str(row["scheduled_cell_id"]) for row in rows]
    except KeyError as error:
        raise AnalysisInvariantError(
            "schedule artifact row is missing scheduled_cell_id"
        ) from error
    if len(set(artifact_ids)) != len(artifact_ids):
        raise AnalysisInvariantError("schedule artifact scheduled_cell_id values are not unique")
    artifact_id_set = frozenset(artifact_ids)
    if artifact_id_set != expected_ids:
        raise AnalysisInvariantError(
            "schedule artifact ID set does not match schedule_contract expected IDs"
        )

    metadata = parsed["metadata"]
    top_status = metadata.get("status", metadata.get("design_status"))
    if top_status is not None and str(top_status) != expected_status:
        raise AnalysisInvariantError(
            f"schedule artifact status {top_status!r} != contract status {expected_status!r}"
        )
    top_takes = metadata.get("takes_per_cell")
    if top_takes is not None and int(top_takes) != takes_per_cell:
        raise AnalysisInvariantError(
            f"schedule artifact takes_per_cell {top_takes!r} != contract {takes_per_cell}"
        )

    statuses: set[str] = set()
    take_counts: dict[str, int] = {}
    for row in rows:
        row_status = row.get(
            "freeze_status", row.get("design_status", row.get("status"))
        )
        if row_status is None:
            raise AnalysisInvariantError(
                "every schedule artifact row must carry freeze_status/design_status/status"
            )
        statuses.add(str(row_status))
        take = row.get("scheduled_take_id")
        if take not in {"R1", "R2"}:
            raise AnalysisInvariantError(
                "every schedule artifact row must carry scheduled_take_id R1 or R2"
            )
        take_counts[str(take)] = take_counts.get(str(take), 0) + 1
        take_number = row.get("take_number")
        if take_number is not None and int(take_number) != int(str(take)[1:]):
            raise AnalysisInvariantError(
                "schedule artifact take_number disagrees with scheduled_take_id"
            )
    if statuses != {expected_status}:
        raise AnalysisInvariantError(
            f"schedule artifact row statuses {sorted(statuses)} != {expected_status!r}"
        )
    expected_take_counts = {f"R{take}": expected_count // takes_per_cell for take in range(1, takes_per_cell + 1)}
    if take_counts != expected_take_counts:
        raise AnalysisInvariantError(
            f"schedule artifact take counts {take_counts} != expected {expected_take_counts}"
        )
    return {
        "verified": True,
        "schedule_path": str(path),
        "schedule_sha256": observed_sha256,
        "format": parsed["format"],
        "row_count": len(rows),
        "status": expected_status,
        "takes_per_cell": takes_per_cell,
        "take_counts": take_counts,
    }


def compute_pad_prediction_digest(rows: pd.DataFrame) -> str:
    """Canonical SHA-256 of sorted ``scheduled_cell_id``/``pad_logit`` pairs."""

    required = {"scheduled_cell_id", "pad_logit"}
    if not isinstance(rows, pd.DataFrame) or not required.issubset(rows.columns):
        raise AnalysisInvariantError(
            "PAD prediction digest requires scheduled_cell_id and pad_logit columns"
        )
    ordered = rows.loc[:, ["scheduled_cell_id", "pad_logit"]].copy()
    ordered["scheduled_cell_id"] = ordered["scheduled_cell_id"].astype(str)
    if ordered["scheduled_cell_id"].duplicated().any():
        raise AnalysisInvariantError(
            "PAD prediction digest rows must have unique scheduled_cell_id values"
        )
    numeric = pd.to_numeric(ordered["pad_logit"], errors="coerce")
    invalid = ordered["pad_logit"].notna() & numeric.isna()
    if invalid.any() or np.isinf(numeric.to_numpy(float)).any():
        raise AnalysisInvariantError(
            "PAD prediction digest accepts only finite or explicitly missing logits"
        )
    ordered["_numeric"] = numeric
    ordered = ordered.sort_values("scheduled_cell_id", kind="stable")
    pairs = [
        [cell_id, None if pd.isna(value) else float(value).hex()]
        for cell_id, value in ordered[["scheduled_cell_id", "_numeric"]].itertuples(
            index=False, name=None
        )
    ]
    payload = json.dumps(
        pairs, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_id_metadata(frame: pd.DataFrame, *, takes_per_cell: int) -> None:
    """Cross-check ID-encoded lineage against analysis-table metadata."""

    base = frame.drop_duplicates("scheduled_cell_id", keep="first")
    failures: list[str] = []
    for row in base.itertuples(index=False):
        cell_id = str(row.scheduled_cell_id)
        match = _SCHEDULED_CELL_ID.fullmatch(cell_id)
        if match is None:
            failures.append(f"{cell_id}: malformed scheduled_cell_id")
            if len(failures) >= 5:
                break
            continue
        island, _subject, unit, session, light, eis, class_token, take = match.groups()
        class_display = _display_number(class_token)
        expected_attack = int(class_token != "BONA_FIDE")
        observed_display = _display_number(row.display_condition)
        mismatches: list[str] = []
        for field, observed, expected in (
            ("island", str(row.island), island),
            ("unit_position", str(row.unit_position), unit),
            ("session", str(row.session), session),
            ("light", str(row.light), light),
            ("eis", str(row.eis), eis),
            ("label_attack", int(row.label_attack), expected_attack),
        ):
            if observed != expected:
                mismatches.append(f"{field}={observed!r}, expected {expected!r}")
        if expected_attack and observed_display != class_display:
            mismatches.append(
                f"display_condition={row.display_condition!r}, expected {class_display!r}"
            )
        if not expected_attack and observed_display is not None:
            mismatches.append("bona fide row must not identify a replay display")
        if take == "R2" and takes_per_cell != 2:
            mismatches.append("R2 appears when takes_per_cell is not 2")
        if mismatches:
            failures.append(f"{cell_id}: " + "; ".join(mismatches))
            if len(failures) >= 5:
                break
    if failures:
        raise AnalysisInvariantError(
            "scheduled_cell_id lineage disagrees with table metadata: " + " | ".join(failures)
        )


def _string_set(value: Any, *, field: str) -> frozenset[str]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise AnalysisInvariantError(f"{field} must be an iterable of island IDs")
    values = [str(item) for item in value]
    result = frozenset(values)
    if not values or len(values) != len(result):
        raise AnalysisInvariantError(f"{field} must be nonempty and contain unique IDs")
    return result


def _validate_pad_provenance(
    frame: pd.DataFrame,
    *,
    pad_provenance_contract: Mapping[Any, Any] | None,
    outer_by_island: Mapping[str, str],
    inner_maps: Mapping[str, Mapping[str, str]],
    folds: Sequence[str],
) -> dict[str, Any]:
    """Verify split-specific PAD model receipts and prediction digests."""

    if not isinstance(pad_provenance_contract, Mapping):
        raise AnalysisInvariantError(
            "pad_provenance_contract is required; unreceipted PAD logits are forbidden"
        )
    receipts: dict[str, dict[str, Any]] = {}
    required = {
        "role",
        "training_islands",
        "prediction_islands",
        "analysis_outer_fold",
        "checkpoint_sha256",
        "prediction_digest",
    }
    all_islands = frozenset(outer_by_island)
    for raw_model_id, raw_receipt in pad_provenance_contract.items():
        model_id = str(raw_model_id)
        if not model_id or model_id in receipts:
            raise AnalysisInvariantError("PAD provenance model IDs must be unique and nonempty")
        if not isinstance(raw_receipt, Mapping):
            raise AnalysisInvariantError(f"PAD receipt {model_id!r} must be a mapping")
        missing = sorted(required - set(raw_receipt))
        if missing:
            raise AnalysisInvariantError(
                f"PAD receipt {model_id!r} is missing fields {missing}"
            )
        role = str(raw_receipt["role"])
        if role not in {"OUTER_HELDOUT", "INNER_CROSSFIT"}:
            raise AnalysisInvariantError(
                f"PAD receipt {model_id!r} has invalid role {role!r}"
            )
        analysis_fold = _canon(raw_receipt["analysis_outer_fold"])
        if analysis_fold not in folds:
            raise AnalysisInvariantError(
                f"PAD receipt {model_id!r} has unknown analysis fold {analysis_fold!r}"
            )
        training = _string_set(
            raw_receipt["training_islands"],
            field=f"PAD receipt {model_id}.training_islands",
        )
        prediction = _string_set(
            raw_receipt["prediction_islands"],
            field=f"PAD receipt {model_id}.prediction_islands",
        )
        if not training.issubset(all_islands) or not prediction.issubset(all_islands):
            raise AnalysisInvariantError(
                f"PAD receipt {model_id!r} references islands outside the frozen design"
            )
        if training & prediction:
            raise AnalysisInvariantError(
                f"PAD receipt {model_id!r} overlaps training and prediction islands"
            )
        checkpoint = str(raw_receipt["checkpoint_sha256"])
        prediction_digest = str(raw_receipt["prediction_digest"])
        if _HEX_SHA256.fullmatch(checkpoint) is None:
            raise AnalysisInvariantError(
                f"PAD receipt {model_id!r} checkpoint_sha256 must be 64 hexadecimal characters"
            )
        if _HEX_SHA256.fullmatch(prediction_digest) is None:
            raise AnalysisInvariantError(
                f"PAD receipt {model_id!r} prediction_digest must be 64 hexadecimal characters"
            )
        receipts[model_id] = {
            "model_id": model_id,
            "role": role,
            "analysis_outer_fold": analysis_fold,
            "training_islands": training,
            "prediction_islands": prediction,
            "checkpoint_sha256": checkpoint.lower(),
            "prediction_digest": prediction_digest.lower(),
        }

    referenced = frozenset(frame["pad_model_id"].map(_canon))
    receipt_ids = frozenset(receipts)
    if referenced != receipt_ids:
        raise AnalysisInvariantError(
            "PAD provenance receipts must exactly cover referenced pad_model_id values; "
            f"missing_receipts={sorted(referenced - receipt_ids)}, "
            f"unused_receipts={sorted(receipt_ids - referenced)}"
        )

    receipt_audit: list[dict[str, Any]] = []
    for model_id, receipt in receipts.items():
        model_rows = frame.loc[frame["pad_model_id"].eq(model_id)]
        row_folds = frozenset(model_rows["analysis_outer_fold"])
        row_islands = frozenset(model_rows["island"])
        if row_folds != {receipt["analysis_outer_fold"]}:
            raise AnalysisInvariantError(
                f"PAD model {model_id!r} rows do not match its analysis_outer_fold receipt"
            )
        if row_islands != receipt["prediction_islands"]:
            raise AnalysisInvariantError(
                f"PAD model {model_id!r} rows do not match its prediction_islands receipt"
            )
        observed_digest = compute_pad_prediction_digest(model_rows)
        if observed_digest != receipt["prediction_digest"]:
            raise AnalysisInvariantError(
                f"PAD model {model_id!r} prediction digest mismatch: "
                f"observed={observed_digest}, receipt={receipt['prediction_digest']}"
            )
        receipt_audit.append(
            {
                "model_id": model_id,
                "role": receipt["role"],
                "analysis_outer_fold": receipt["analysis_outer_fold"],
                "training_islands": sorted(receipt["training_islands"]),
                "prediction_islands": sorted(receipt["prediction_islands"]),
                "checkpoint_sha256": receipt["checkpoint_sha256"],
                "prediction_digest": receipt["prediction_digest"],
                "prediction_rows": int(len(model_rows)),
                "digest_verified": True,
            }
        )

    fold_audit: list[dict[str, Any]] = []
    for fold in folds:
        fold_rows = frame.loc[frame["analysis_outer_fold"].eq(fold)]
        held_islands = frozenset(
            island for island, assigned in outer_by_island.items() if assigned == fold
        )
        training_islands = all_islands - held_islands
        held_rows = fold_rows.loc[fold_rows["island"].isin(held_islands)]
        outer_models = frozenset(held_rows["pad_model_id"])
        if len(outer_models) != 1:
            raise AnalysisInvariantError(
                f"analysis fold {fold!r} must use exactly one OUTER_HELDOUT PAD model"
            )
        outer_model = next(iter(outer_models))
        outer_receipt = receipts[outer_model]
        if (
            outer_receipt["role"] != "OUTER_HELDOUT"
            or outer_receipt["analysis_outer_fold"] != fold
            or outer_receipt["training_islands"] != training_islands
            or outer_receipt["prediction_islands"] != held_islands
        ):
            raise AnalysisInvariantError(
                f"analysis fold {fold!r} OUTER_HELDOUT receipt has incorrect split islands"
            )

        inner_models: list[str] = []
        for inner_group in sorted(set(inner_maps[fold].values())):
            prediction_islands = frozenset(
                island
                for island, group in inner_maps[fold].items()
                if group == inner_group
            )
            expected_training = training_islands - prediction_islands
            prediction_rows = fold_rows.loc[
                fold_rows["island"].isin(prediction_islands)
            ]
            model_ids = frozenset(prediction_rows["pad_model_id"])
            if len(model_ids) != 1:
                raise AnalysisInvariantError(
                    f"analysis fold {fold!r} inner pair {inner_group!r} must use "
                    "exactly one INNER_CROSSFIT PAD model"
                )
            model_id = next(iter(model_ids))
            receipt = receipts[model_id]
            if (
                receipt["role"] != "INNER_CROSSFIT"
                or receipt["analysis_outer_fold"] != fold
                or receipt["training_islands"] != expected_training
                or receipt["prediction_islands"] != prediction_islands
            ):
                raise AnalysisInvariantError(
                    f"analysis fold {fold!r} inner pair {inner_group!r} receipt "
                    "has incorrect six-island/prediction-pair split"
                )
            inner_models.append(model_id)
        if len(set(inner_models)) != 4 or outer_model in inner_models:
            raise AnalysisInvariantError(
                f"analysis fold {fold!r} must reference four distinct inner models "
                "plus one distinct outer model"
            )
        fold_audit.append(
            {
                "analysis_outer_fold": fold,
                "outer_model_id": outer_model,
                "inner_model_ids": inner_models,
                "verified": True,
            }
        )

    return {
        "verified": True,
        "verification_scope": (
            "structural split routing, checkpoint/digest syntax, and exact PAD "
            "prediction-table digest binding"
        ),
        "proves_upstream_training_execution": False,
        "limitation": (
            "Receipts and checkpoint hashes must be independently authenticated by "
            "the fold-freeze verifier; score equality across folds is not itself a "
            "failure because legitimate models may emit equal values."
        ),
        "n_models": len(receipts),
        "models": sorted(receipt_audit, key=lambda item: item["model_id"]),
        "folds": fold_audit,
    }


@dataclass(frozen=True)
class _Transform:
    features: tuple[str, ...]
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray

    def as_dict(self) -> dict[str, dict[str, float]]:
        return {
            feature: {
                "median": float(self.medians[index]),
                "mean_after_imputation": float(self.means[index]),
                "population_sd": float(self.scales[index]),
            }
            for index, feature in enumerate(self.features)
        }


def _canon(value: Any) -> str:
    """Canonical split/category representation, stable across JSON round trips."""

    if pd.isna(value):
        raise AnalysisInvariantError("split identifiers may not be missing")
    return str(value)


def _is_nonstring_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _normalize_item_group_map(
    mapping: Any,
    *,
    items: Iterable[str],
    map_name: str,
) -> dict[str, str]:
    """Accept either item->group, group->items, or an ordered list of groups."""

    expected = {_canon(item) for item in items}
    result: dict[str, str] = {}

    if isinstance(mapping, Mapping):
        canonical_keys = {_canon(key) for key in mapping}
        scalar_values = all(not _is_nonstring_sequence(value) for value in mapping.values())
        if canonical_keys == expected and scalar_values:
            result = {_canon(item): _canon(group) for item, group in mapping.items()}
        elif all(_is_nonstring_sequence(value) for value in mapping.values()):
            for group, group_items in mapping.items():
                for item in group_items:
                    item_key = _canon(item)
                    if item_key in result:
                        raise AnalysisInvariantError(
                            f"{map_name}: island {item_key!r} occurs in more than one group"
                        )
                    result[item_key] = _canon(group)
        else:
            raise AnalysisInvariantError(
                f"{map_name} must be island->group or group->list[island]"
            )
    elif _is_nonstring_sequence(mapping):
        for group_index, group_items in enumerate(mapping, start=1):
            if not _is_nonstring_sequence(group_items):
                raise AnalysisInvariantError(f"{map_name} groups must be sequences")
            group = str(group_index)
            for item in group_items:
                item_key = _canon(item)
                if item_key in result:
                    raise AnalysisInvariantError(
                        f"{map_name}: island {item_key!r} occurs in more than one group"
                    )
                result[item_key] = group
    else:
        raise AnalysisInvariantError(f"{map_name} has an unsupported representation")

    missing = sorted(expected - set(result))
    extra = sorted(set(result) - expected)
    if missing or extra:
        raise AnalysisInvariantError(
            f"{map_name} does not exactly cover its islands; missing={missing}, extra={extra}"
        )
    return result


def _normalize_outer_map(
    frame: pd.DataFrame, outer_fold_map: Any | None
) -> tuple[dict[str, str], list[str]]:
    observed: dict[str, str] = {}
    for island, group in frame.groupby("island", sort=False):
        folds = {_canon(value) for value in group["outer_fold"]}
        if len(folds) != 1:
            raise AnalysisInvariantError(
                f"island {_canon(island)!r} is assigned to multiple outer folds"
            )
        observed[_canon(island)] = next(iter(folds))

    if outer_fold_map is not None:
        provided = _normalize_item_group_map(
            outer_fold_map, items=observed, map_name="outer_fold_map"
        )
        if provided != observed:
            differences = {
                island: {"table": observed[island], "map": provided[island]}
                for island in observed
                if observed[island] != provided[island]
            }
            raise AnalysisInvariantError(
                f"outer_fold_map disagrees with the score table: {differences}"
            )

    folds = sorted(set(observed.values()))
    if len(observed) != 10:
        raise AnalysisInvariantError(
            f"confirmatory design requires exactly 10 islands, found {len(observed)}"
        )
    if len(folds) != 5:
        raise AnalysisInvariantError(
            f"confirmatory design requires exactly 5 outer folds, found {len(folds)}"
        )
    counts = {fold: sum(value == fold for value in observed.values()) for fold in folds}
    if any(count != 2 for count in counts.values()):
        raise AnalysisInvariantError(
            f"each outer fold must hold exactly two islands, found {counts}"
        )
    return observed, folds


def _lookup_fold_entry(mapping: Mapping[Any, Any], fold: str) -> Any:
    matches = [value for key, value in mapping.items() if _canon(key) == fold]
    if len(matches) != 1:
        raise AnalysisInvariantError(
            f"inner_pair_map must contain exactly one entry for outer fold {fold!r}"
        )
    return matches[0]


def _normalize_inner_maps(
    inner_pair_map: Mapping[Any, Any],
    outer_by_island: Mapping[str, str],
    folds: Sequence[str],
) -> dict[str, dict[str, str]]:
    if not isinstance(inner_pair_map, Mapping):
        raise AnalysisInvariantError("inner_pair_map must map outer folds to four island pairs")

    normalized: dict[str, dict[str, str]] = {}
    all_islands = set(outer_by_island)
    for fold in folds:
        train_islands = {
            island for island, held_fold in outer_by_island.items() if held_fold != fold
        }
        entry = _lookup_fold_entry(inner_pair_map, fold)
        island_to_inner = _normalize_item_group_map(
            entry, items=train_islands, map_name=f"inner_pair_map[{fold}]"
        )
        groups = sorted(set(island_to_inner.values()))
        counts = {
            group: sum(value == group for value in island_to_inner.values())
            for group in groups
        }
        if len(groups) != 4 or any(count != 2 for count in counts.values()):
            raise AnalysisInvariantError(
                f"inner_pair_map[{fold}] must contain four disjoint pairs; found {counts}"
            )
        held_out = all_islands - train_islands
        overlap = held_out & set(island_to_inner)
        if overlap:
            raise AnalysisInvariantError(
                f"inner_pair_map[{fold}] includes outer-test islands {sorted(overlap)}"
            )
        normalized[fold] = island_to_inner
    return normalized


def validate_schedule(
    scores: pd.DataFrame,
    *,
    inner_pair_map: Mapping[Any, Any],
    schedule_contract: Mapping[str, Any] | None = None,
    pad_provenance_contract: Mapping[Any, Any] | None = None,
    outer_fold_map: Any | None = None,
) -> dict[str, Any]:
    """Validate the five-slice score table and frozen split topology."""

    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a pandas DataFrame")
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(scores.columns))
    if missing_columns:
        raise AnalysisInvariantError(f"score table is missing columns {missing_columns}")
    if scores.empty:
        raise AnalysisInvariantError("score table is empty")
    frame = scores.reset_index(drop=True).copy()
    if frame["scheduled_cell_id"].isna().any():
        raise AnalysisInvariantError("scheduled_cell_id may not be missing")
    if frame["analysis_outer_fold"].isna().any():
        raise AnalysisInvariantError("analysis_outer_fold may not be missing")
    if frame["pad_model_id"].isna().any():
        raise AnalysisInvariantError("pad_model_id may not be missing")
    frame["scheduled_cell_id"] = frame["scheduled_cell_id"].astype(str)
    frame["analysis_outer_fold"] = frame["analysis_outer_fold"].map(_canon)
    frame["pad_model_id"] = frame["pad_model_id"].map(_canon)

    normalized_contract = _validate_schedule_contract(
        schedule_contract,
        observed_cell_ids=frame["scheduled_cell_id"].unique(),
    )
    if (
        normalized_contract["mode"] in {"CONFIRMATORY", "SYNTHETIC_ACCEPTANCE"}
        and outer_fold_map is None
    ):
        raise AnalysisInvariantError(
            f"{normalized_contract['mode']} mode requires an explicit frozen outer_fold_map"
        )

    composite_duplicate = frame.duplicated(
        subset=["analysis_outer_fold", "scheduled_cell_id"], keep=False
    )
    if composite_duplicate.any():
        examples = (
            frame.loc[
                composite_duplicate,
                ["analysis_outer_fold", "scheduled_cell_id"],
            ]
            .head(5)
            .to_dict("records")
        )
        raise AnalysisInvariantError(
            "(analysis_outer_fold, scheduled_cell_id) must be unique; "
            f"examples={examples}"
        )

    labels = pd.to_numeric(frame["label_attack"], errors="coerce")
    if labels.isna().any() or not set(labels.astype(int).unique()).issubset({0, 1}):
        raise AnalysisInvariantError("label_attack must contain only numeric 0/1 values")
    if not np.array_equal(labels.to_numpy(), labels.astype(int).to_numpy()):
        raise AnalysisInvariantError("label_attack must contain only exact 0/1 values")
    frame["label_attack"] = labels.astype(int)

    for feature in ("pad_logit", "ncc_fisher_z"):
        converted = pd.to_numeric(frame[feature], errors="coerce")
        invalid_text = frame[feature].notna() & converted.isna()
        if invalid_text.any():
            raise AnalysisInvariantError(
                f"{feature} contains nonnumeric nonmissing values"
            )
        if np.isinf(converted.to_numpy(float)).any():
            raise AnalysisInvariantError(
                f"{feature} must contain only finite values or explicit missing values"
            )

    _validate_id_metadata(
        frame, takes_per_cell=normalized_contract["takes_per_cell"]
    )

    if frame["island"].isna().any() or frame["outer_fold"].isna().any():
        raise AnalysisInvariantError("island and outer_fold may not be missing")
    outer_by_island, folds = _normalize_outer_map(frame, outer_fold_map)
    analysis_folds = sorted(set(frame["analysis_outer_fold"]))
    if analysis_folds != folds:
        raise AnalysisInvariantError(
            "analysis_outer_fold levels must exactly equal the five outer folds; "
            f"analysis={analysis_folds}, outer={folds}"
        )

    fold_coverage = frame.groupby("scheduled_cell_id", sort=False)[
        "analysis_outer_fold"
    ].agg(lambda values: frozenset(values))
    expected_coverage = frozenset(folds)
    bad_coverage = fold_coverage[fold_coverage.ne(expected_coverage)]
    if not bad_coverage.empty:
        examples = {
            cell: sorted(values)
            for cell, values in bad_coverage.head(5).items()
        }
        raise AnalysisInvariantError(
            "every scheduled_cell_id must occur exactly once in all five analysis "
            f"folds; bad examples={examples}"
        )

    # Fold-specific PAD logits are the sole allowed varying study value.  All
    # labels, lineage metadata, designated outer folds, and NCC values must be
    # identical across the five copies of a scheduled cell.
    static_columns = [
        column
        for column in frame.columns
        if column
        not in {
            "scheduled_cell_id",
            "analysis_outer_fold",
            "pad_logit",
            "pad_model_id",
        }
    ]
    inconsistent: dict[str, list[str]] = {}
    for column in static_columns:
        cardinality = frame.groupby("scheduled_cell_id", sort=False)[column].nunique(
            dropna=False
        )
        bad = cardinality[cardinality.ne(1)]
        if not bad.empty:
            inconsistent[column] = bad.head(5).index.astype(str).tolist()
    if inconsistent:
        raise AnalysisInvariantError(
            "metadata, labels, outer_fold, and ncc_fisher_z must be exactly "
            f"consistent across analysis-fold copies: {inconsistent}"
        )

    normalized_inner = _normalize_inner_maps(inner_pair_map, outer_by_island, folds)
    provenance_audit = _validate_pad_provenance(
        frame,
        pad_provenance_contract=pad_provenance_contract,
        outer_by_island=outer_by_island,
        inner_maps=normalized_inner,
        folds=folds,
    )

    for island, group in frame.groupby(frame["island"].map(_canon), sort=False):
        island_labels = set(labels.iloc[group.index].astype(int))
        if island_labels != {0, 1}:
            raise AnalysisInvariantError(
                f"island {island!r} must contain both bona fide and attack rows"
            )

    return {
        "outer_by_island": outer_by_island,
        "outer_folds": folds,
        "inner_by_outer_fold": normalized_inner,
        "scheduled_cell_count": int(frame["scheduled_cell_id"].nunique()),
        "schedule_contract": normalized_contract,
        "pad_provenance_audit": provenance_audit,
    }


def _numeric_matrix(frame: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    matrix = frame.loc[:, list(features)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    matrix[~np.isfinite(matrix)] = np.nan
    return matrix


def _fit_transform(frame: pd.DataFrame, features: tuple[str, ...]) -> _Transform:
    matrix = _numeric_matrix(frame, features)
    finite_counts = np.isfinite(matrix).sum(axis=0)
    if np.any(finite_counts == 0):
        failed = [features[i] for i in np.flatnonzero(finite_counts == 0)]
        raise FoldFitError(f"entire training feature is nonfinite: {failed}")
    medians = np.nanmedian(matrix, axis=0)
    imputed = np.where(np.isnan(matrix), medians, matrix)
    means = np.mean(imputed, axis=0)
    scales = np.std(imputed, axis=0, ddof=0)
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0.0):
        failed = [features[i] for i in np.flatnonzero((~np.isfinite(scales)) | (scales <= 0.0))]
        raise FoldFitError(f"constant or invalid training feature: {failed}")
    return _Transform(features, medians, means, scales)


def _apply_transform(frame: pd.DataFrame, transform: _Transform) -> np.ndarray:
    matrix = _numeric_matrix(frame, transform.features)
    imputed = np.where(np.isnan(matrix), transform.medians, matrix)
    standardized = (imputed - transform.means) / transform.scales
    if not np.isfinite(standardized).all():
        raise FoldFitError("standardization produced a nonfinite value")
    return standardized


def _class_weights(labels: np.ndarray) -> dict[int, float]:
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=2)
    if np.any(counts == 0):
        raise FoldFitError("fusion training split does not contain both labels")
    n = int(labels.size)
    return {0: n / (2.0 * counts[0]), 1: n / (2.0 * counts[1])}


def _fit_model(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    c_value: float,
    seed: int,
) -> LogisticRegression:
    labels = np.asarray(labels, dtype=int)
    model = LogisticRegression(
        C=float(c_value),
        l1_ratio=0.0,  # exact L2 under sklearn >=1.8 (the penalty arg is deprecated)
        class_weight=_class_weights(labels),
        fit_intercept=True,
        intercept_scaling=1.0,
        solver="lbfgs",  # sklearn's lbfgs does not penalize the intercept
        max_iter=10_000,
        tol=1e-10,
        random_state=int(seed),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, labels)
    if any(issubclass(item.category, ConvergenceWarning) for item in caught):
        raise FoldFitError("logistic regression did not converge")
    if np.max(model.n_iter_) >= model.max_iter:
        raise FoldFitError("logistic regression reached max_iter without convergence")
    if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all():
        raise FoldFitError("logistic regression produced nonfinite coefficients")
    return model


def _predict_attack(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(x)[:, 1]
    if not np.isfinite(probabilities).all():
        raise FoldFitError("logistic regression produced nonfinite probabilities")
    return probabilities


def _inner_groups(inner_by_island: Mapping[str, str]) -> list[str]:
    return sorted(set(inner_by_island.values()))


def _inner_validation_predictions(
    train: pd.DataFrame,
    *,
    features: tuple[str, ...],
    c_value: float,
    inner_by_island: Mapping[str, str],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Predict every outer-training row from a fit excluding its inner pair."""

    predictions = np.full(len(train), np.nan, dtype=float)
    provenance: list[dict[str, Any]] = []
    canonical_island = train["island"].map(_canon)
    for inner_index, inner_group in enumerate(_inner_groups(inner_by_island)):
        validation_islands = sorted(
            island for island, group in inner_by_island.items() if group == inner_group
        )
        validation_mask = canonical_island.isin(validation_islands).to_numpy()
        fitting_mask = ~validation_mask
        if validation_mask.sum() == 0 or fitting_mask.sum() == 0:
            raise FoldFitError(f"empty inner split {inner_group!r}")
        fit_rows = train.iloc[np.flatnonzero(fitting_mask)]
        validation_rows = train.iloc[np.flatnonzero(validation_mask)]
        transform = _fit_transform(fit_rows, features)
        x_fit = _apply_transform(fit_rows, transform)
        x_validation = _apply_transform(validation_rows, transform)
        y_fit = fit_rows["label_attack"].to_numpy(int)
        model = _fit_model(
            x_fit, y_fit, c_value=c_value, seed=seed + inner_index
        )
        predictions[validation_mask] = _predict_attack(model, x_validation)
        fitting_islands = sorted(set(canonical_island[fitting_mask]))
        if set(fitting_islands) & set(validation_islands):
            raise AssertionError("internal leakage: inner fit/validation island overlap")
        provenance.append(
            {
                "inner_group": inner_group,
                "fitting_islands": fitting_islands,
                "validation_islands": validation_islands,
                "validation_rows": int(validation_mask.sum()),
                "transform": transform.as_dict(),
            }
        )
    if not np.isfinite(predictions).all():
        raise FoldFitError("inner cross-fitting did not produce one finite prediction per row")
    return predictions, provenance


def _mean_island_log_loss(
    labels: np.ndarray, probabilities: np.ndarray, islands: Sequence[str]
) -> float:
    values: list[float] = []
    canonical_islands = np.asarray([_canon(value) for value in islands], dtype=object)
    for island in sorted(set(canonical_islands)):
        mask = canonical_islands == island
        values.append(float(log_loss(labels[mask], probabilities[mask], labels=[0, 1])))
    return float(np.mean(values))


def _select_c(
    train: pd.DataFrame,
    *,
    features: tuple[str, ...],
    inner_by_island: Mapping[str, str],
    c_grid: tuple[float, ...],
    seed: int,
) -> tuple[float, list[dict[str, float]]]:
    losses: list[dict[str, float]] = []
    labels = train["label_attack"].to_numpy(int)
    islands = train["island"].map(_canon).to_numpy()
    for index, c_value in enumerate(c_grid):
        predictions, _ = _inner_validation_predictions(
            train,
            features=features,
            c_value=c_value,
            inner_by_island=inner_by_island,
            seed=seed + 100 * index,
        )
        loss = _mean_island_log_loss(labels, predictions, islands)
        losses.append({"C": float(c_value), "mean_island_log_loss": loss})

    minimum = min(item["mean_island_log_loss"] for item in losses)
    eligible = [
        item["C"]
        for item in losses
        if item["mean_island_log_loss"] <= minimum + 1e-12
    ]
    return float(min(eligible)), losses


def select_apcer_threshold(
    attack_scores: Sequence[float], *, max_apcer: float = 0.05
) -> float:
    """Largest finite ``score >= threshold`` boundary with APCER <= target.

    APCER is the proportion of attack scores strictly below the threshold.
    Equal scores are classified as attack.  If the attack-score vector is
    empty or contains any nonfinite value, ``-inf`` is returned, the
    fail-closed all-attack boundary; scheduled rows are never silently dropped.
    """

    if not 0.0 <= max_apcer < 1.0:
        raise ValueError("max_apcer must be in [0, 1)")
    scores = np.asarray(attack_scores, dtype=float)
    if scores.size == 0 or not np.isfinite(scores).all():
        return float("-inf")
    candidates = np.unique(scores)
    apcer = np.asarray([np.mean(scores < threshold) for threshold in candidates])
    valid = candidates[apcer <= max_apcer + 1e-15]
    if valid.size == 0:
        return float("-inf")
    return float(np.max(valid))


def _safe_auc(labels: np.ndarray, scores: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    mask = np.isfinite(scores)
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=float)
        mask &= np.isfinite(weights) & (weights > 0)
        weights = weights[mask]
    else:
        weights = None
    labels = labels[mask]
    scores = scores[mask]
    if labels.size == 0 or set(labels) != {0, 1}:
        return float("nan")
    return float(roc_auc_score(labels, scores, sample_weight=weights))


def paired_island_bootstrap(
    predictions: pd.DataFrame,
    *,
    n_bootstrap: int = 20_000,
    seed: int,
) -> dict[str, Any]:
    """Paired ten-island bootstrap using duplicate-cluster row weights."""

    required = {"island", "label_attack", "pad_score", "fusion_score"}
    if not required.issubset(predictions):
        raise AnalysisInvariantError(
            f"bootstrap predictions are missing {sorted(required - set(predictions))}"
        )
    if not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")
    islands = sorted({_canon(value) for value in predictions["island"]})
    if len(islands) != 10:
        raise AnalysisInvariantError("paired bootstrap requires exactly ten islands")
    canonical_rows = predictions["island"].map(_canon).to_numpy()
    labels = predictions["label_attack"].to_numpy(int)
    pad = predictions["pad_score"].to_numpy(float)
    fusion = predictions["fusion_score"].to_numpy(float)
    if not np.isfinite(pad).all() or not np.isfinite(fusion).all():
        return {
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "valid_replicates": 0,
            "lower_95": None,
            "upper_95": None,
            "mean_delta": None,
            "failure": "nonfinite pooled predictions",
        }

    generator = np.random.default_rng(int(seed))
    deltas = np.empty(int(n_bootstrap), dtype=float)
    for replicate in range(int(n_bootstrap)):
        sampled = generator.choice(islands, size=len(islands), replace=True)
        counts = {island: int(np.sum(sampled == island)) for island in islands}
        row_weights = np.asarray([counts[island] for island in canonical_rows], dtype=float)
        auc_pad = _safe_auc(labels, pad, row_weights)
        auc_fusion = _safe_auc(labels, fusion, row_weights)
        deltas[replicate] = auc_fusion - auc_pad

    valid = deltas[np.isfinite(deltas)]
    if valid.size != n_bootstrap:
        return {
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "valid_replicates": int(valid.size),
            "lower_95": None,
            "upper_95": None,
            "mean_delta": None,
            "failure": "one or more bootstrap replicates lacked both weighted labels",
        }
    lower, upper = np.quantile(valid, [0.025, 0.975], method="linear")
    return {
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "valid_replicates": int(valid.size),
        "lower_95": float(lower),
        "upper_95": float(upper),
        "mean_delta": float(np.mean(valid)),
        "failure": None,
    }


def _display_number(value: Any) -> str | None:
    token = str(value).upper().replace("-", "_")
    if token.endswith("DP01") or token in {"DISPLAY1", "DISPLAY_1", "D01"}:
        return "DP01"
    if token.endswith("DP02") or token in {"DISPLAY2", "DISPLAY_2", "D02"}:
        return "DP02"
    return None


def _classless_cell_key(cell_id: Any) -> str | None:
    value = str(cell_id)
    for class_token in (
        "BONA_FIDE",
        "REPLAY_DP01",
        "REPLAY_DP02",
        "DP01",
        "DP02",
    ):
        marker = f"-{class_token}-"
        if marker in value:
            return value.replace(marker, "-CLASS-")
    return None


def _matched_bona_fide_mask(frame: pd.DataFrame, attack_mask: np.ndarray) -> np.ndarray:
    """Find bona fide rows matched to a chosen display's attacks."""

    labels = frame["label_attack"].to_numpy(int)
    classless = frame["scheduled_cell_id"].map(_classless_cell_key)
    attack_keys = set(classless.iloc[np.flatnonzero(attack_mask)].dropna())
    if attack_keys:
        return ((labels == 0) & classless.isin(attack_keys).to_numpy())

    # Fallback for manifests whose immutable ID does not embed the class token.
    # Use only lineage/stratification columns, never a predictive feature.
    candidate_columns = [
        column
        for column in (
            "island",
            "subject",
            "subject_id",
            "capture_unit",
            "capture_unit_id",
            "session",
            "light",
            "eis",
            "unit_position",
            "take",
            "take_id",
        )
        if column in frame.columns
    ]
    attack_tuples = {
        tuple(row)
        for row in frame.loc[attack_mask, candidate_columns].astype(str).to_numpy()
    }
    row_tuples = [
        tuple(row) for row in frame.loc[:, candidate_columns].astype(str).to_numpy()
    ]
    return np.asarray(
        [label == 0 and key in attack_tuples for label, key in zip(labels, row_tuples)],
        dtype=bool,
    )


def _condition_results(predictions: pd.DataFrame) -> list[dict[str, Any]]:
    labels = predictions["label_attack"].to_numpy(int)
    results: list[dict[str, Any]] = []
    for column, levels in CONDITION_LEVELS:
        for level in levels:
            mask = predictions[column].astype(str).eq(level).to_numpy()
            auc_pad = _safe_auc(labels[mask], predictions.loc[mask, "pad_score"].to_numpy())
            auc_fusion = _safe_auc(
                labels[mask], predictions.loc[mask, "fusion_score"].to_numpy()
            )
            estimable = bool(np.isfinite(auc_pad) and np.isfinite(auc_fusion))
            results.append(
                {
                    "dimension": column,
                    "level": level,
                    "n_rows": int(mask.sum()),
                    "n_bona_fide": int(np.sum(labels[mask] == 0)),
                    "n_attack": int(np.sum(labels[mask] == 1)),
                    "auc_pad": float(auc_pad) if np.isfinite(auc_pad) else None,
                    "auc_fusion": float(auc_fusion) if np.isfinite(auc_fusion) else None,
                    "delta_auc": float(auc_fusion - auc_pad) if estimable else None,
                    "estimable": estimable,
                    "matched_bona_fide": False,
                }
            )

    display_tokens = predictions["display_condition"].map(_display_number).to_numpy()
    for display in ("DP01", "DP02"):
        attack_mask = (labels == 1) & (display_tokens == display)
        bona_fide_mask = _matched_bona_fide_mask(predictions, attack_mask)
        mask = attack_mask | bona_fide_mask
        auc_pad = _safe_auc(labels[mask], predictions.loc[mask, "pad_score"].to_numpy())
        auc_fusion = _safe_auc(
            labels[mask], predictions.loc[mask, "fusion_score"].to_numpy()
        )
        estimable = bool(np.isfinite(auc_pad) and np.isfinite(auc_fusion))
        results.append(
            {
                "dimension": "display",
                "level": display,
                "n_rows": int(mask.sum()),
                "n_bona_fide": int(np.sum(labels[mask] == 0)),
                "n_attack": int(np.sum(labels[mask] == 1)),
                "auc_pad": float(auc_pad) if np.isfinite(auc_pad) else None,
                "auc_fusion": float(auc_fusion) if np.isfinite(auc_fusion) else None,
                "delta_auc": float(auc_fusion - auc_pad) if estimable else None,
                "estimable": estimable,
                "matched_bona_fide": True,
            }
        )
    if len(results) != 10:
        raise AssertionError("internal error: condition report must contain ten slices")
    return results


def _leave_one_island_out(predictions: pd.DataFrame) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    canonical = predictions["island"].map(_canon)
    for omitted in sorted(set(canonical)):
        keep = canonical.ne(omitted).to_numpy()
        labels = predictions.loc[keep, "label_attack"].to_numpy(int)
        auc_pad = _safe_auc(labels, predictions.loc[keep, "pad_score"].to_numpy())
        auc_fusion = _safe_auc(labels, predictions.loc[keep, "fusion_score"].to_numpy())
        output.append(
            {
                "omitted_island": omitted,
                "auc_pad": float(auc_pad) if np.isfinite(auc_pad) else None,
                "auc_fusion": float(auc_fusion) if np.isfinite(auc_fusion) else None,
                "delta_auc": (
                    float(auc_fusion - auc_pad)
                    if np.isfinite(auc_pad) and np.isfinite(auc_fusion)
                    else None
                ),
            }
        )
    return output


def _failed_oof_rows(test: pd.DataFrame, fold: str, message: str) -> pd.DataFrame:
    output = test.copy()
    output["analysis_outer_fold"] = fold
    output["pad_score"] = np.nan
    output["fusion_score"] = np.nan
    output["pad_threshold"] = -np.inf
    output["fusion_threshold"] = -np.inf
    output["pad_decision_attack"] = 1
    output["fusion_decision_attack"] = 1
    output["fold_failure"] = message
    return output


def run_confirmatory_analysis(
    scores: pd.DataFrame,
    inner_pair_map: Mapping[Any, Any],
    *,
    schedule_contract: Mapping[str, Any] | None = None,
    pad_provenance_contract: Mapping[Any, Any] | None = None,
    outer_fold_map: Any | None = None,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    n_bootstrap: int = 20_000,
    bootstrap_seed: int = 20260821,
    model_seed: int = 20260821,
    max_apcer: float = 0.05,
) -> dict[str, Any]:
    """Run the preregistered nested score-fusion analysis.

    Returns a dictionary whose ``oof_predictions`` value is a DataFrame.  All
    remaining values contain only JSON-friendly scalars/containers.
    """

    topology = validate_schedule(
        scores,
        inner_pair_map=inner_pair_map,
        schedule_contract=schedule_contract,
        pad_provenance_contract=pad_provenance_contract,
        outer_fold_map=outer_fold_map,
    )
    grid = tuple(sorted({float(value) for value in c_grid}))
    if not grid or any(not np.isfinite(value) or value <= 0.0 for value in grid):
        raise ValueError("c_grid must contain finite positive values")
    if topology["schedule_contract"]["mode"] == "CONFIRMATORY":
        if grid != DEFAULT_C_GRID:
            raise AnalysisInvariantError(
                "CONFIRMATORY mode requires the frozen seven-value DEFAULT_C_GRID"
            )
        if n_bootstrap != 20_000:
            raise AnalysisInvariantError(
                "CONFIRMATORY mode requires exactly 20,000 paired island bootstraps"
            )
        if float(max_apcer) != 0.05:
            raise AnalysisInvariantError(
                "CONFIRMATORY mode requires the frozen 5% training APCER target"
            )

    frame = scores.copy(deep=True).reset_index(drop=True)
    frame["scheduled_cell_id"] = frame["scheduled_cell_id"].astype(str)
    frame["label_attack"] = pd.to_numeric(frame["label_attack"]).astype(int)
    frame["island"] = frame["island"].map(_canon)
    frame["outer_fold"] = frame["outer_fold"].map(_canon)
    frame["analysis_outer_fold"] = frame["analysis_outer_fold"].map(_canon)
    frame["pad_model_id"] = frame["pad_model_id"].map(_canon)
    outer_by_island: dict[str, str] = topology["outer_by_island"]
    folds: list[str] = topology["outer_folds"]
    inner_maps: dict[str, dict[str, str]] = topology["inner_by_outer_fold"]

    fold_reports: list[dict[str, Any]] = []
    oof_parts: list[pd.DataFrame] = []
    for fold_index, fold in enumerate(folds):
        fold_slice = frame.loc[frame["analysis_outer_fold"].eq(fold)].copy()
        if len(fold_slice) != topology["scheduled_cell_count"]:
            raise AssertionError(
                f"internal error: analysis fold {fold!r} lacks one row per scheduled cell"
            )
        held_islands = sorted(
            island for island, assigned in outer_by_island.items() if assigned == fold
        )
        training_islands = sorted(set(outer_by_island) - set(held_islands))
        train = (
            fold_slice.loc[fold_slice["island"].isin(training_islands)]
            .copy()
            .reset_index(drop=True)
        )
        test = (
            fold_slice.loc[fold_slice["island"].isin(held_islands)]
            .copy()
            .reset_index(drop=True)
        )
        if set(train["island"]) & set(test["island"]):
            raise AssertionError("internal leakage: outer train/test island overlap")

        fold_report: dict[str, Any] = {
            "outer_fold": fold,
            "analysis_outer_fold": fold,
            "training_islands": training_islands,
            "heldout_islands": held_islands,
            "n_training_rows": int(len(train)),
            "n_heldout_rows": int(len(test)),
            "methods": {},
            "failure": None,
        }
        method_outputs: dict[str, dict[str, Any]] = {}
        failures: list[str] = []
        for method_index, (method, features) in enumerate(FEATURES.items()):
            try:
                chosen_c, selection = _select_c(
                    train,
                    features=features,
                    inner_by_island=inner_maps[fold],
                    c_grid=grid,
                    seed=model_seed + 10_000 * fold_index + 1_000 * method_index,
                )
                cross_fitted, inner_provenance = _inner_validation_predictions(
                    train,
                    features=features,
                    c_value=chosen_c,
                    inner_by_island=inner_maps[fold],
                    seed=model_seed + 10_000 * fold_index + 1_000 * method_index + 500,
                )
                threshold = select_apcer_threshold(
                    cross_fitted[train["label_attack"].to_numpy(int) == 1],
                    max_apcer=max_apcer,
                )
                training_attack = train["label_attack"].to_numpy(int) == 1
                threshold_training_apcer = float(
                    np.mean(cross_fitted[training_attack] < threshold)
                )

                outer_transform = _fit_transform(train, features)
                x_train = _apply_transform(train, outer_transform)
                x_test = _apply_transform(test, outer_transform)
                model = _fit_model(
                    x_train,
                    train["label_attack"].to_numpy(int),
                    c_value=chosen_c,
                    seed=model_seed + 10_000 * fold_index + 1_000 * method_index + 900,
                )
                heldout_scores = _predict_attack(model, x_test)
                outer_weights = _class_weights(
                    train["label_attack"].to_numpy(int)
                )
                method_outputs[method] = {
                    "scores": heldout_scores,
                    "threshold": threshold,
                }
                fold_report["methods"][method] = {
                    "features": list(features),
                    "selected_C": chosen_c,
                    "C_selection": selection,
                    "outer_training_transform": outer_transform.as_dict(),
                    "intercept": float(model.intercept_[0]),
                    "class_weights": {
                        str(label): float(weight)
                        for label, weight in outer_weights.items()
                    },
                    "coefficients": {
                        feature: float(model.coef_[0, index])
                        for index, feature in enumerate(features)
                    },
                    "threshold": threshold,
                    "threshold_fail_closed": bool(np.isneginf(threshold)),
                    "threshold_training_apcer": threshold_training_apcer,
                    "threshold_source": "leave-one-inner-pair-out cross-fitted training predictions",
                    "threshold_training_rows": int(len(cross_fitted)),
                    "threshold_training_attack_rows": int(
                        np.sum(train["label_attack"].to_numpy(int) == 1)
                    ),
                    "inner_crossfit": inner_provenance,
                }
            except (FoldFitError, ValueError) as error:
                failures.append(f"{method}: {error}")
                fold_report["methods"][method] = {
                    "features": list(features),
                    "failure": str(error),
                }

        if failures:
            message = "; ".join(failures)
            fold_report["failure"] = message
            oof_parts.append(_failed_oof_rows(test, fold, message))
        else:
            output = test.copy()
            output["analysis_outer_fold"] = fold
            output["pad_score"] = method_outputs["PAD"]["scores"]
            output["fusion_score"] = method_outputs["PAD+NCC"]["scores"]
            output["pad_threshold"] = method_outputs["PAD"]["threshold"]
            output["fusion_threshold"] = method_outputs["PAD+NCC"]["threshold"]
            output["pad_decision_attack"] = (
                output["pad_score"].to_numpy() >= output["pad_threshold"].to_numpy()
            ).astype(int)
            output["fusion_decision_attack"] = (
                output["fusion_score"].to_numpy()
                >= output["fusion_threshold"].to_numpy()
            ).astype(int)
            output["fold_failure"] = None
            oof_parts.append(output)
        fold_reports.append(fold_report)

    oof = pd.concat(oof_parts, ignore_index=True)
    oof = oof.sort_values("scheduled_cell_id", kind="stable").reset_index(drop=True)
    if (
        len(oof) != topology["scheduled_cell_count"]
        or not oof["scheduled_cell_id"].is_unique
        or set(oof["scheduled_cell_id"]) != set(frame["scheduled_cell_id"])
    ):
        raise AssertionError("internal error: outer OOF table does not cover every scheduled row once")

    failed_folds = [report["outer_fold"] for report in fold_reports if report["failure"]]
    labels = oof["label_attack"].to_numpy(int)
    auc_pad = _safe_auc(labels, oof["pad_score"].to_numpy(float))
    auc_fusion = _safe_auc(labels, oof["fusion_score"].to_numpy(float))
    delta_auc = (
        float(auc_fusion - auc_pad)
        if np.isfinite(auc_pad) and np.isfinite(auc_fusion)
        else None
    )

    bona_fide = labels == 0
    bpcer_pad = (
        float(np.mean(oof.loc[bona_fide, "pad_decision_attack"]))
        if bona_fide.any()
        else None
    )
    bpcer_fusion = (
        float(np.mean(oof.loc[bona_fide, "fusion_decision_attack"]))
        if bona_fide.any()
        else None
    )
    bpcer_delta = (
        float(bpcer_fusion - bpcer_pad)
        if bpcer_pad is not None and bpcer_fusion is not None
        else None
    )
    attack = labels == 1
    apcer_pad = (
        float(np.mean(oof.loc[attack, "pad_decision_attack"] == 0)) if attack.any() else None
    )
    apcer_fusion = (
        float(np.mean(oof.loc[attack, "fusion_decision_attack"] == 0))
        if attack.any()
        else None
    )

    if failed_folds:
        bootstrap = {
            "n_bootstrap": int(n_bootstrap),
            "seed": int(bootstrap_seed),
            "valid_replicates": 0,
            "lower_95": None,
            "upper_95": None,
            "mean_delta": None,
            "failure": "one or more outer folds failed closed",
        }
        conditions = _condition_results(oof)
        loio = _leave_one_island_out(oof)
    else:
        bootstrap = paired_island_bootstrap(
            oof, n_bootstrap=n_bootstrap, seed=bootstrap_seed
        )
        conditions = _condition_results(oof)
        loio = _leave_one_island_out(oof)

    condition_gate = bool(
        len(conditions) == 10
        and all(
            item["estimable"]
            and item["delta_auc"] is not None
            and item["delta_auc"] >= -0.03
            for item in conditions
        )
    )
    gates = {
        "no_fold_failure": not failed_folds,
        "delta_auc_at_least_0_03": delta_auc is not None and delta_auc >= 0.03,
        "bootstrap_lower_above_zero": (
            bootstrap["lower_95"] is not None and bootstrap["lower_95"] > 0.0
        ),
        "bpcer_delta_at_most_0_01": (
            bpcer_delta is not None and bpcer_delta <= 0.01
        ),
        "all_10_condition_deltas_at_least_minus_0_03": condition_gate,
    }
    all_gates_pass = all(gates.values())
    analysis_mode = topology["schedule_contract"]["mode"]
    numerical_verdict = "NUMERICAL_GATES_PASS" if all_gates_pass else "NUMERICAL_GATES_FAIL"
    # This routine evaluates predictive fusion only. The R3 final positive
    # verdict additionally requires authenticated PRNU attribution and
    # manipulation/falsification checks, which are deliberately not accepted as
    # self-attested booleans here. Missing attribution fails the final verdict
    # closed even when every numerical gate passes.
    verdict, attribution_gate = _finalize_verdict(analysis_mode, all_gates_pass)

    return {
        "verdict": verdict,
        "numerical_verdict": numerical_verdict,
        "attribution_gate": attribution_gate,
        "verdict_scope": (
            "predictive PAD+PRNU fusion only; this analysis does not establish "
            "sensor-PRNU attribution. It cannot emit "
            "PREDICTIVE_PROMOTION_AND_SENSOR_ATTRIBUTION_SUPPORTED without a "
            "separately authenticated falsification/manipulation gate."
        ),
        "oof_predictions": oof,
        "folds": fold_reports,
        "failed_folds": failed_folds,
        "metrics": {
            "n_rows": int(len(oof)),
            "n_islands": 10,
            "auc_pad": float(auc_pad) if np.isfinite(auc_pad) else None,
            "auc_fusion": float(auc_fusion) if np.isfinite(auc_fusion) else None,
            "delta_auc": delta_auc,
            "bpcer_pad": bpcer_pad,
            "bpcer_fusion": bpcer_fusion,
            "bpcer_delta": bpcer_delta,
            "apcer_pad": apcer_pad,
            "apcer_fusion": apcer_fusion,
        },
        "bootstrap": bootstrap,
        "condition_deltas": conditions,
        "leave_one_island_out": loio,
        "gates": gates,
        "schedule_contract_audit": topology["schedule_contract"],
        "pad_provenance_audit": topology["pad_provenance_audit"],
        "configuration": {
            "analysis_mode": analysis_mode,
            "features": {key: list(value) for key, value in FEATURES.items()},
            "c_grid": list(grid),
            "solver": "lbfgs",
            "penalty": "l2",
            "intercept_penalized": False,
            "class_weight": "empirical inverse class frequency",
            "population_sd_ddof": 0,
            "max_iterations": 10_000,
            "tolerance": 1e-10,
            "attack_positive": True,
            "attack_rule": "score >= threshold",
            "max_training_apcer": float(max_apcer),
            "bootstrap_unit": "island",
            "bootstrap_rng": "numpy.random.default_rng (PCG64)",
            "bootstrap_quantile_method": "linear",
            "auc_tie_credit": 0.5,
            "n_bootstrap": int(n_bootstrap),
            "bootstrap_seed": int(bootstrap_seed),
            "model_seed": int(model_seed),
            "metadata_predictors": [],
        },
    }


__all__ = [
    "AnalysisInvariantError",
    "DEFAULT_C_GRID",
    "compute_pad_prediction_digest",
    "paired_island_bootstrap",
    "run_confirmatory_analysis",
    "select_apcer_threshold",
    "validate_schedule",
]
