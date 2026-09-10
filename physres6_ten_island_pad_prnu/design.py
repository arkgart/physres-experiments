"""Deterministic design utilities for the ten-island PAD+PRNU study.

This module creates a *draft* acquisition schedule.  It is deliberately not a
freeze record and does not make the protocol executable without the remaining
ethics, inventory, power, implementation, and signature gates described by the
protocol.

The implementation uses SHA-256 sorting instead of process-global random state,
so a seed produces the same schedule across runs and platforms.  All scheduled
originals are ``T0``.  A technical retake is lineage-preserved later by changing
only the final identifier component to ``T1``; it is not an extra scheduled row.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROTOCOL_REVISION = "PHYSRES5-ARM-B-10I-R2-TEMPLATE"
DESIGN_STATUS = "DRAFT_NOT_FROZEN"
SCHEMA_VERSION = "1.0.0-draft"
GENERATOR_VERSION = "physres6-design-1.0.0"

ISLANDS = tuple(f"I{i:02d}" for i in range(1, 11))
SUBJECT_POSITIONS = tuple(f"P{i:02d}" for i in range(1, 6))
CAPTURE_POSITIONS = ("C01", "C02")
SESSIONS = ("P1", "P2")
LIGHTS = ("NORMAL", "LOW")
EIS_STATES = ("EIS_OFF", "EIS_ON")
CLASSES = ("BONA_FIDE", "REPLAY_DP01", "REPLAY_DP02")
CLASS_ID_COMPONENT = {
    "BONA_FIDE": "BONA_FIDE",
    "REPLAY_DP01": "DP01",
    "REPLAY_DP02": "DP02",
}

# These pairs are an inspectable draft map.  They become fixed study folds only
# when included in the signed pre-enrollment freeze record.
OUTER_TEST_PAIRS = tuple(
    (f"I{i:02d}", f"I{i + 1:02d}") for i in range(1, 11, 2)
)

ROWS_PER_ISLAND_PER_TAKE = (
    len(CAPTURE_POSITIONS)
    * len(SUBJECT_POSITIONS)
    * len(SESSIONS)
    * len(LIGHTS)
    * len(EIS_STATES)
    * len(CLASSES)
)

_NULL_MEDIA_FIELDS: dict[str, Any] = {
    "observed_class": None,
    "observed_light": None,
    "observed_eis": None,
    "start_utc": None,
    "end_utc": None,
    "clock_offset_ms": None,
    "original_path": None,
    "original_bytes": None,
    "original_sha256": None,
    "parent_source_sha256": None,
    "matched_source_sha256": None,
    "width": None,
    "height": None,
    "nominal_fps": None,
    "measured_fps": None,
    "decoded_frames": None,
    "target_frame_offsets_ms": None,
    "duration_seconds": None,
    "container": None,
    "codec": None,
    "codec_profile": None,
    "codec_level": None,
    "pixel_format": None,
    "bitrate_bps": None,
    "gop": None,
    "rotation_degrees": None,
    "color_primaries": None,
    "color_transfer": None,
    "color_space": None,
    "color_range": None,
    "camera_module_id": None,
    "firmware_version": None,
    "camera_app_version": None,
    "focus_policy": None,
    "exposure_policy": None,
    "white_balance_policy": None,
    "effects_policy": None,
    "eis_evidence": None,
    "motion_path_check": None,
    "geometry_check": None,
    "face_detected_target_frames": None,
    "median_face_width_fraction": None,
    "median_face_center_x_offset_fraction": None,
    "median_face_center_y_offset_fraction": None,
    "lux_pre": None,
    "lux_post": None,
    "lux_meter_id": None,
    "spatial_uniformity_max_deviation": None,
    "display_serial": None,
    "display_settings": None,
    "display_luminance_cdm2": None,
    "source_session_match": None,
    "prompt_match": None,
    "consent_code": None,
    "qc_flags": [],
    "retake_reason": None,
    "operator_signature": None,
    "ingest_utc": None,
}


class DesignValidationError(ValueError):
    """Raised when a schedule or fold map violates a design invariant."""


def _require_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer (bool is not accepted)")
    if seed < 0 or seed > 2**63 - 1:
        raise ValueError("seed must be between 0 and 2**63-1 inclusive")
    return seed


def _require_takes(takes_per_cell: int) -> int:
    if isinstance(takes_per_cell, bool) or takes_per_cell not in (1, 2):
        raise ValueError("takes_per_cell must be exactly 1 or 2")
    return int(takes_per_cell)


def canonical_json_bytes(payload: Any) -> bytes:
    """Return the canonical UTF-8 representation used by checksum helpers."""

    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    """SHA-256 of :func:`canonical_json_bytes` for any JSON-compatible value."""

    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file and return its lowercase SHA-256 digest."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def schedule_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Canonical checksum of a schedule in acquisition order."""

    return canonical_sha256(list(rows))


def _hash_rank(seed: int, namespace: str, key: str, item: str) -> bytes:
    material = f"{GENERATOR_VERSION}|{seed}|{namespace}|{key}|{item}"
    return hashlib.sha256(material.encode("utf-8")).digest()


def _hash_bit(seed: int, namespace: str, key: str) -> int:
    return _hash_rank(seed, namespace, key, "bit")[0] & 1


def _class_order(seed: int, triplet_id: str) -> tuple[str, ...]:
    return tuple(
        sorted(CLASSES, key=lambda value: _hash_rank(seed, "class", triplet_id, value))
    )


def _prompt_id(seed: int, source_id: str) -> str:
    # Exactly four displayed digits.  Reuse across different cells is harmless;
    # equality within a source cell is the anti-shortcut requirement.
    value = int.from_bytes(_hash_rank(seed, "prompt", source_id, "digits")[:8], "big")
    return f"{value % 10_000:04d}"


def _condition_sequence(
    seed: int, island_index: int, session_index: int, subject_index: int
) -> tuple[tuple[str, str], ...]:
    """Counterbalanced four-block order with at most one relighting per subject.

    Adjacent subjects use a serpentine light order: the light ending one subject
    is the light starting the next.  EIS order reverses by subject and light.
    """

    key = f"I{island_index + 1:02d}|P{session_index + 1}|start-light"
    first_normal = _hash_bit(seed, "condition", key) == 0
    if subject_index % 2:
        first_normal = not first_normal
    light_order = ("NORMAL", "LOW") if first_normal else ("LOW", "NORMAL")

    output: list[tuple[str, str]] = []
    # One seed-derived starting orientation is then alternated, rather than
    # independently randomized, so adjacent subjects receive opposite EIS
    # orders by construction.
    initial_eis_flip = _hash_bit(
        seed,
        "condition",
        f"I{island_index + 1:02d}|P{session_index + 1}|eis",
    )
    for light in light_order:
        reverse = (initial_eis_flip + subject_index) % 2 == 1
        eis_order = tuple(reversed(EIS_STATES)) if reverse else EIS_STATES
        output.extend((light, eis) for eis in eis_order)
    return tuple(output)


def _operator_id(
    island: str,
    island_index: int,
    subject_index: int,
    capture_index: int,
    session_index: int,
    light_index: int,
    eis_index: int,
    class_index: int,
    take_index: int,
) -> str:
    # A parity construction gives exact equality on every required marginal,
    # while class order remains independently SHA-randomized within each triplet.
    parity = (
        island_index
        + subject_index
        + capture_index
        + session_index
        + light_index
        + eis_index
        + class_index
        + take_index
    ) % 2
    return f"{island}-O{parity + 1:02d}"


def _blank_media_fields() -> dict[str, Any]:
    # ``qc_flags`` must not alias between rows.
    return copy.deepcopy(_NULL_MEDIA_FIELDS)


def generate_schedule(
    seed: int,
    takes_per_cell: int = 1,
    *,
    protocol_revision: str = PROTOCOL_REVISION,
) -> list[dict[str, Any]]:
    """Generate all scheduled T0 probe originals in acquisition order.

    One take yields exactly 2,400 rows; two takes yield exactly 4,800.  The
    returned records include pending original-media fields so they validate
    against ``schemas/original_media.schema.json`` before and after ingest.
    """

    seed = _require_seed(seed)
    takes_per_cell = _require_takes(takes_per_cell)
    if not isinstance(protocol_revision, str) or not protocol_revision.strip():
        raise ValueError("protocol_revision must be a nonempty string")

    rows: list[dict[str, Any]] = []
    global_order = 0
    expected_session_rows = 120 * takes_per_cell

    for island_index, island in enumerate(ISLANDS):
        room_id = f"{island}-ROOM01"
        source_unit_id = f"{island}-SRC01"

        for session_index, session in enumerate(SESSIONS):
            session_order = 0
            block_number = 0

            for subject_index, subject_position in enumerate(SUBJECT_POSITIONS):
                subject_id = f"{island}-{subject_position}"
                condition_sequence = _condition_sequence(
                    seed, island_index, session_index, subject_index
                )

                for light, eis in condition_sequence:
                    block_number += 1
                    block_id = f"{island}-{session}-B{block_number:02d}"
                    light_index = LIGHTS.index(light)
                    eis_index = EIS_STATES.index(eis)
                    source_id = (
                        f"{island}-SRC-{subject_position}-{session}-{light}-{eis}"
                    )
                    prompt_id = _prompt_id(seed, source_id)

                    # Hash-sort the unit order without changing balance.
                    unit_key = f"{island}|{session}|{block_id}"
                    unit_order = sorted(
                        CAPTURE_POSITIONS,
                        key=lambda unit: _hash_rank(seed, "unit", unit_key, unit),
                    )
                    for capture_position in unit_order:
                        capture_index = CAPTURE_POSITIONS.index(capture_position)
                        capture_unit_id = f"{island}-{capture_position}"

                        for take in range(1, takes_per_cell + 1):
                            take_index = take - 1
                            scheduled_take_id = f"R{take}"
                            triplet_id = (
                                f"{island}-{subject_position}-{capture_position}-"
                                f"{session}-{light}-{eis}-{scheduled_take_id}"
                            )
                            class_order = _class_order(seed, triplet_id)

                            for class_position, scheduled_class in enumerate(
                                class_order, start=1
                            ):
                                class_index = CLASSES.index(scheduled_class)
                                session_order += 1
                                global_order += 1
                                class_component = CLASS_ID_COMPONENT[scheduled_class]
                                scheduled_cell_id = (
                                    f"{island}-{subject_position}-{capture_position}-"
                                    f"{session}-{light}-{eis}-{class_component}-"
                                    f"{scheduled_take_id}"
                                )
                                attempt_id = f"{scheduled_cell_id}-T0"
                                display_id = (
                                    None
                                    if scheduled_class == "BONA_FIDE"
                                    else f"{island}-DP{scheduled_class[-2:]}"
                                )
                                operator_id = _operator_id(
                                    island,
                                    island_index,
                                    subject_index,
                                    capture_index,
                                    session_index,
                                    light_index,
                                    eis_index,
                                    class_index,
                                    take_index,
                                )

                                row: dict[str, Any] = {
                                    "schema_version": SCHEMA_VERSION,
                                    "design_status": DESIGN_STATUS,
                                    "protocol_revision": protocol_revision,
                                    "generator_version": GENERATOR_VERSION,
                                    "randomization_seed": seed,
                                    "scheduled_cell_id": scheduled_cell_id,
                                    "attempt_id": attempt_id,
                                    # Backward-compatible alias for consumers of
                                    # the parent R2 manifest terminology.
                                    "clip_id": attempt_id,
                                    "island_id": island,
                                    "subject_id": subject_id,
                                    "capture_unit_id": capture_unit_id,
                                    "source_unit_id": source_unit_id,
                                    "source_id": source_id,
                                    "display_id": display_id,
                                    "operator_id": operator_id,
                                    "room_id": room_id,
                                    "session_id": session,
                                    "block_id": block_id,
                                    "scheduled_take_id": scheduled_take_id,
                                    "technical_take_id": "T0",
                                    "take_number": take,
                                    "prompt_id": prompt_id,
                                    "schedule_order_id": (
                                        f"{island}-{session}-O{session_order:04d}"
                                    ),
                                    "schedule_order": session_order,
                                    "global_schedule_order": global_order,
                                    "early_late": (
                                        "EARLY"
                                        if session_order <= expected_session_rows // 2
                                        else "LATE"
                                    ),
                                    "matched_triplet_id": triplet_id,
                                    "class_order_in_triplet": class_position,
                                    "scheduled_class": scheduled_class,
                                    "scheduled_light": light,
                                    "scheduled_eis": eis,
                                    "requested_eis": eis,
                                    "source_session_id": session,
                                    "capture_status": "SCHEDULED",
                                }
                                row.update(_blank_media_fields())
                                rows.append(row)

    return rows


def generate_fold_maps() -> dict[str, Any]:
    """Return five fixed outer pairs and four fixed inner pairs per outer fold."""

    outer_folds: list[dict[str, Any]] = []
    for outer_index, test_pair in enumerate(OUTER_TEST_PAIRS, start=1):
        outer_id = f"OF{outer_index}"
        outer_test = list(test_pair)
        outer_train = [island for island in ISLANDS if island not in test_pair]
        inner_pairs = [outer_train[i : i + 2] for i in range(0, 8, 2)]
        inner_folds = []
        for inner_index, validation_pair in enumerate(inner_pairs, start=1):
            inner_folds.append(
                {
                    "inner_fold_id": f"{outer_id}-IF{inner_index}",
                    "validation_islands": validation_pair,
                    "training_islands": [
                        island
                        for island in outer_train
                        if island not in validation_pair
                    ],
                }
            )
        outer_folds.append(
            {
                "outer_fold_id": outer_id,
                "test_islands": outer_test,
                "training_islands": outer_train,
                "inner_folds": inner_folds,
            }
        )
    return {
        "design_status": DESIGN_STATUS,
        "protocol_revision": PROTOCOL_REVISION,
        "fold_map_version": "fixed-adjacent-pairs-1.0.0-draft",
        "outer_folds": outer_folds,
    }


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise DesignValidationError(message)


def validate_fold_maps(fold_maps: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Prove outer/inner cardinality, coverage, and zero island overlap."""

    fold_maps = generate_fold_maps() if fold_maps is None else fold_maps
    outer_folds = list(fold_maps.get("outer_folds", []))
    _check(len(outer_folds) == 5, "fold map must contain exactly five outer folds")

    seen_outer: list[str] = []
    for outer in outer_folds:
        outer_id = outer.get("outer_fold_id", "<unknown>")
        test = list(outer.get("test_islands", []))
        train = list(outer.get("training_islands", []))
        _check(len(test) == 2 and len(set(test)) == 2, f"{outer_id}: outer test must be a pair")
        _check(len(train) == 8 and len(set(train)) == 8, f"{outer_id}: outer train must contain eight islands")
        _check(set(test).isdisjoint(train), f"{outer_id}: outer train/test overlap")
        _check(set(test) | set(train) == set(ISLANDS), f"{outer_id}: incomplete island coverage")
        seen_outer.extend(test)

        inner_folds = list(outer.get("inner_folds", []))
        _check(len(inner_folds) == 4, f"{outer_id}: exactly four inner folds required")
        seen_inner_validation: list[str] = []
        for inner in inner_folds:
            inner_id = inner.get("inner_fold_id", "<unknown>")
            validation = list(inner.get("validation_islands", []))
            inner_train = list(inner.get("training_islands", []))
            _check(len(validation) == 2 and len(set(validation)) == 2, f"{inner_id}: validation must be a pair")
            _check(len(inner_train) == 6 and len(set(inner_train)) == 6, f"{inner_id}: training must contain six islands")
            _check(set(validation).isdisjoint(inner_train), f"{inner_id}: inner train/validation overlap")
            _check(set(test).isdisjoint(validation), f"{inner_id}: outer test leaked into inner validation")
            _check(set(test).isdisjoint(inner_train), f"{inner_id}: outer test leaked into inner training")
            _check(set(validation) | set(inner_train) == set(train), f"{inner_id}: inner split does not cover outer training islands")
            seen_inner_validation.extend(validation)
        _check(
            Counter(seen_inner_validation) == Counter(train),
            f"{outer_id}: each outer-training island must be inner validation exactly once",
        )

    _check(Counter(seen_outer) == Counter(ISLANDS), "each island must be outer test exactly once")
    return {
        "status": "PASS",
        "outer_folds": 5,
        "outer_test_islands_per_fold": 2,
        "inner_folds_per_outer": 4,
        "inner_validation_islands_per_fold": 2,
        "zero_island_overlap": True,
        "fold_map_sha256": canonical_sha256(fold_maps),
    }


def _balanced_operator_counts(
    rows: Sequence[Mapping[str, Any]],
    grouping_fields: Sequence[str],
) -> None:
    grouped: dict[tuple[Any, ...], Counter[str]] = defaultdict(Counter)
    for row in rows:
        key = tuple(row[field] for field in grouping_fields)
        grouped[key][str(row["operator_id"])] += 1
    for key, counts in grouped.items():
        island = str(key[0])
        expected_operators = {f"{island}-O01", f"{island}-O02"}
        _check(
            set(counts) == expected_operators,
            f"operator coverage failure for {tuple(grouping_fields)}={key}: {dict(counts)}",
        )
        values = list(counts.values())
        _check(
            values[0] == values[1],
            f"operator imbalance for {tuple(grouping_fields)}={key}: {dict(counts)}",
        )


def _infer_takes(rows: Sequence[Mapping[str, Any]]) -> int:
    values = {row.get("take_number") for row in rows}
    if values == {1}:
        return 1
    if values == {1, 2}:
        return 2
    raise DesignValidationError(f"invalid scheduled take set: {sorted(values, key=str)}")


def validate_schedule(
    rows: Sequence[Mapping[str, Any]],
    *,
    takes_per_cell: int | None = None,
    fold_maps: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate all deterministic design invariants and return an audit record."""

    _check(bool(rows), "schedule is empty")
    inferred_takes = _infer_takes(rows)
    if takes_per_cell is None:
        takes_per_cell = inferred_takes
    else:
        takes_per_cell = _require_takes(takes_per_cell)
        _check(takes_per_cell == inferred_takes, "declared and observed take counts differ")

    expected_total = len(ISLANDS) * ROWS_PER_ISLAND_PER_TAKE * takes_per_cell
    _check(len(rows) == expected_total, f"expected {expected_total} rows, found {len(rows)}")

    scheduled_cell_ids = [row.get("scheduled_cell_id") for row in rows]
    attempt_ids = [row.get("attempt_id") for row in rows]
    clip_ids = [row.get("clip_id") for row in rows]
    order_ids = [row.get("schedule_order_id") for row in rows]
    global_orders = [row.get("global_schedule_order") for row in rows]
    _check(
        len(set(scheduled_cell_ids)) == len(rows),
        "scheduled_cell_id values are not unique",
    )
    _check(len(set(attempt_ids)) == len(rows), "attempt_id values are not unique")
    _check(len(set(clip_ids)) == len(rows), "clip_id values are not unique")
    _check(len(set(order_ids)) == len(rows), "schedule_order_id values are not unique")
    _check(global_orders == list(range(1, len(rows) + 1)), "global schedule order is not contiguous")

    seeds = {row.get("randomization_seed") for row in rows}
    generators = {row.get("generator_version") for row in rows}
    statuses = {row.get("design_status") for row in rows}
    _check(len(seeds) == 1, "schedule contains multiple randomization seeds")
    seed = _require_seed(next(iter(seeds)))
    _check(generators == {GENERATOR_VERSION}, "unexpected or mixed generator version")
    _check(statuses == {DESIGN_STATUS}, "schedule is not uniformly marked draft/not frozen")

    per_island = Counter(row.get("island_id") for row in rows)
    expected_per_island = ROWS_PER_ISLAND_PER_TAKE * takes_per_cell
    _check(set(per_island) == set(ISLANDS), "schedule island set is incomplete or unexpected")
    _check(
        all(count == expected_per_island for count in per_island.values()),
        f"each island must contain {expected_per_island} rows",
    )

    # Exact dimensional cell coverage: one T0 row per class and scheduled take.
    cell_counts: Counter[tuple[Any, ...]] = Counter()
    for row in rows:
        island = str(row.get("island_id"))
        expected_subjects = {f"{island}-{position}" for position in SUBJECT_POSITIONS}
        expected_units = {f"{island}-{position}" for position in CAPTURE_POSITIONS}
        _check(row.get("subject_id") in expected_subjects, f"invalid subject_id in {row.get('clip_id')}")
        _check(row.get("capture_unit_id") in expected_units, f"invalid capture_unit_id in {row.get('clip_id')}")
        _check(row.get("session_id") in SESSIONS, f"invalid session in {row.get('clip_id')}")
        _check(row.get("scheduled_light") in LIGHTS, f"invalid light in {row.get('clip_id')}")
        _check(row.get("scheduled_eis") in EIS_STATES, f"invalid EIS in {row.get('clip_id')}")
        _check(row.get("requested_eis") == row.get("scheduled_eis"), f"requested EIS mismatch in {row.get('clip_id')}")
        _check(row.get("scheduled_class") in CLASSES, f"invalid class in {row.get('clip_id')}")
        _check(row.get("technical_take_id") == "T0", f"scheduled row is not T0: {row.get('clip_id')}")
        _check(row.get("capture_status") == "SCHEDULED", f"draft row is not scheduled: {row.get('clip_id')}")

        class_component = CLASS_ID_COMPONENT[str(row["scheduled_class"])]
        subject_position = str(row["subject_id"]).split("-")[-1]
        capture_position = str(row["capture_unit_id"]).split("-")[-1]
        expected_scheduled_cell_id = (
            f"{island}-{subject_position}-{capture_position}-{row['session_id']}-"
            f"{row['scheduled_light']}-{row['scheduled_eis']}-{class_component}-"
            f"R{row['take_number']}"
        )
        expected_attempt_id = f"{expected_scheduled_cell_id}-T0"
        _check(
            row.get("scheduled_cell_id") == expected_scheduled_cell_id,
            f"immutable scheduled-cell ID mismatch: {row.get('scheduled_cell_id')}",
        )
        _check(
            row.get("attempt_id") == expected_attempt_id,
            f"immutable attempt ID mismatch: {row.get('attempt_id')}",
        )
        _check(
            row.get("clip_id") == row.get("attempt_id"),
            f"clip_id alias differs from attempt_id: {row.get('clip_id')}",
        )
        _check(row.get("scheduled_take_id") == f"R{row['take_number']}", f"take ID mismatch in {row.get('clip_id')}")

        display_expected = {
            "BONA_FIDE": None,
            "REPLAY_DP01": f"{island}-DP01",
            "REPLAY_DP02": f"{island}-DP02",
        }[str(row["scheduled_class"])]
        _check(row.get("display_id") == display_expected, f"display/class mismatch in {row.get('clip_id')}")
        _check(row.get("source_unit_id") == f"{island}-SRC01", f"source unit mismatch in {row.get('clip_id')}")
        _check(row.get("source_session_id") == row.get("session_id"), f"source session mismatch in {row.get('clip_id')}")

        cell_key = (
            row.get("island_id"),
            row.get("subject_id"),
            row.get("capture_unit_id"),
            row.get("session_id"),
            row.get("scheduled_light"),
            row.get("scheduled_eis"),
            row.get("scheduled_class"),
            row.get("take_number"),
        )
        cell_counts[cell_key] += 1
    _check(all(count == 1 for count in cell_counts.values()), "a design cell is duplicated")
    _check(len(cell_counts) == expected_total, "exact design cell coverage failed")

    # Every class triplet must be a deterministic permutation at adjacent orders.
    triplets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        triplets[str(row.get("matched_triplet_id"))].append(row)
    expected_triplets = expected_total // 3
    _check(len(triplets) == expected_triplets, "matched triplet cardinality failed")
    observed_permutations: Counter[tuple[str, ...]] = Counter()
    for triplet_id, group in triplets.items():
        ordered = sorted(group, key=lambda row: int(row["class_order_in_triplet"]))
        observed = tuple(str(row["scheduled_class"]) for row in ordered)
        _check(set(observed) == set(CLASSES) and len(observed) == 3, f"{triplet_id}: incomplete classes")
        _check(observed == _class_order(seed, triplet_id), f"{triplet_id}: class order is not seed-derived")
        positions = [int(row["class_order_in_triplet"]) for row in ordered]
        _check(positions == [1, 2, 3], f"{triplet_id}: invalid class positions")
        session_orders = sorted(int(row["schedule_order"]) for row in group)
        _check(session_orders[2] - session_orders[0] == 2, f"{triplet_id}: class triplet is not contiguous")
        observed_permutations[observed] += 1
    _check(len(observed_permutations) >= 2, "class ordering was not meaningfully permuted")

    # A source/prompt cell excludes recorder and class by protocol.  All rows in
    # it must use one source ID, one source session, and one prompt.
    source_groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        source_key = (
            row["island_id"],
            row["subject_id"],
            row["session_id"],
            row["scheduled_light"],
            row["scheduled_eis"],
        )
        source_groups[source_key].append(row)
    expected_source_cells = len(ISLANDS) * len(SUBJECT_POSITIONS) * len(SESSIONS) * len(LIGHTS) * len(EIS_STATES)
    _check(len(source_groups) == expected_source_cells, "source cell cardinality failed")
    for source_key, group in source_groups.items():
        _check(len({row["source_id"] for row in group}) == 1, f"source mismatch in {source_key}")
        _check(len({row["prompt_id"] for row in group}) == 1, f"prompt mismatch in {source_key}")
        _check(len({row["source_session_id"] for row in group}) == 1, f"source-session mismatch in {source_key}")
        prompt = str(group[0]["prompt_id"])
        _check(len(prompt) == 4 and prompt.isdigit(), f"prompt is not four digits in {source_key}")
        by_class = Counter(str(row["scheduled_class"]) for row in group)
        expected_each = len(CAPTURE_POSITIONS) * takes_per_cell
        _check(all(by_class[value] == expected_each for value in CLASSES), f"class/prompt imbalance in {source_key}")

    # Exact balance for the required operator marginals, within session, and in
    # each session half.  Class-conditioned checks cover each replay display.
    operator_groupings = (
        ("island_id",),
        ("island_id", "session_id"),
        ("island_id", "subject_id"),
        ("island_id", "capture_unit_id"),
        ("island_id", "scheduled_light"),
        ("island_id", "scheduled_eis"),
        ("island_id", "scheduled_class"),
        ("island_id", "scheduled_take_id"),
        ("island_id", "early_late"),
        ("island_id", "session_id", "subject_id"),
        ("island_id", "session_id", "capture_unit_id"),
        ("island_id", "session_id", "scheduled_light"),
        ("island_id", "session_id", "scheduled_eis"),
        ("island_id", "session_id", "scheduled_class"),
        ("island_id", "session_id", "early_late"),
        ("island_id", "session_id", "early_late", "scheduled_class"),
    )
    for grouping in operator_groupings:
        _balanced_operator_counts(rows, grouping)

    # Session orders must each be a complete 1..N sequence and labels must agree.
    sessions_grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        sessions_grouped[(str(row["island_id"]), str(row["session_id"]))].append(row)
    for key, group in sessions_grouped.items():
        ordered_values = sorted(int(row["schedule_order"]) for row in group)
        _check(ordered_values == list(range(1, len(group) + 1)), f"noncontiguous session order in {key}")
        half = len(group) // 2
        for row in group:
            expected_label = "EARLY" if int(row["schedule_order"]) <= half else "LATE"
            _check(row["early_late"] == expected_label, f"early/late label mismatch in {row['clip_id']}")

    fold_report = validate_fold_maps(fold_maps)
    return {
        "status": "PASS",
        "design_status": DESIGN_STATUS,
        "generator_version": GENERATOR_VERSION,
        "randomization_seed": seed,
        "takes_per_cell": takes_per_cell,
        "total_rows": len(rows),
        "expected_total_rows": expected_total,
        "rows_per_island": expected_per_island,
        "unique_scheduled_cell_ids": True,
        "unique_attempt_ids": True,
        "unique_clip_ids": True,
        "unique_schedule_order_ids": True,
        "matched_source_prompt_cells": len(source_groups),
        "class_order_permutations_observed": len(observed_permutations),
        "operator_balance": "PASS",
        "fold_validation": fold_report,
        "schedule_sha256": schedule_sha256(rows),
    }


def validate_design(
    rows: Sequence[Mapping[str, Any]],
    fold_maps: Mapping[str, Any] | None = None,
    *,
    takes_per_cell: int | None = None,
) -> dict[str, Any]:
    """Explicit alias for the combined schedule and fold-map audit."""

    return validate_schedule(
        rows, takes_per_cell=takes_per_cell, fold_maps=fold_maps
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--takes-per-cell", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)

    rows = generate_schedule(args.seed, args.takes_per_cell)
    folds = generate_fold_maps()
    audit = validate_design(rows, folds, takes_per_cell=args.takes_per_cell)
    if args.output_dir is None:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    schedule_path = args.output_dir / "draft_schedule.jsonl"
    folds_path = args.output_dir / "draft_fold_maps.json"
    audit_path = args.output_dir / "draft_design_audit.json"
    _write_jsonl(schedule_path, rows)
    _write_json(folds_path, folds)
    audit["jsonl_file_sha256"] = sha256_file(schedule_path)
    audit["fold_map_file_sha256"] = sha256_file(folds_path)
    _write_json(audit_path, audit)
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
