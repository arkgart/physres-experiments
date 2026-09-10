from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import design  # noqa: E402


SEED = 20260821
CLIP_PATTERN = re.compile(
    r"^I(?:0[1-9]|10)-P0[1-5]-C0[12]-P[12]-(?:NORMAL|LOW)-"
    r"EIS_(?:OFF|ON)-(?:BONA_FIDE|DP0[12])-R[12]-T0$"
)
SCHEDULED_CELL_PATTERN = re.compile(
    r"^I(?:0[1-9]|10)-P0[1-5]-C0[12]-P[12]-(?:NORMAL|LOW)-"
    r"EIS_(?:OFF|ON)-(?:BONA_FIDE|DP0[12])-R[12]$"
)


@pytest.fixture(scope="module")
def one_take() -> list[dict]:
    return design.generate_schedule(SEED, 1)


@pytest.fixture(scope="module")
def two_take() -> list[dict]:
    return design.generate_schedule(SEED, 2)


def test_one_take_exact_cardinality_dimensions_and_ids(one_take: list[dict]) -> None:
    assert len(one_take) == 2400
    assert Counter(row["island_id"] for row in one_take) == {
        island: 240 for island in design.ISLANDS
    }
    assert len({row["clip_id"] for row in one_take}) == 2400
    assert len({row["scheduled_cell_id"] for row in one_take}) == 2400
    assert len({row["attempt_id"] for row in one_take}) == 2400
    assert len({row["schedule_order_id"] for row in one_take}) == 2400
    assert [row["global_schedule_order"] for row in one_take] == list(
        range(1, 2401)
    )
    assert all(CLIP_PATTERN.fullmatch(row["clip_id"]) for row in one_take)
    assert all(
        SCHEDULED_CELL_PATTERN.fullmatch(row["scheduled_cell_id"])
        for row in one_take
    )
    assert all(
        row["attempt_id"] == f"{row['scheduled_cell_id']}-T0"
        and row["clip_id"] == row["attempt_id"]
        for row in one_take
    )
    assert {row["take_number"] for row in one_take} == {1}
    assert {row["technical_take_id"] for row in one_take} == {"T0"}
    assert {row["design_status"] for row in one_take} == {
        design.DESIGN_STATUS
    }

    assert {row["island_id"] for row in one_take} == set(design.ISLANDS)
    assert {
        row["subject_id"].split("-")[-1] for row in one_take
    } == set(design.SUBJECT_POSITIONS)
    assert {
        row["capture_unit_id"].split("-")[-1] for row in one_take
    } == set(design.CAPTURE_POSITIONS)
    assert {row["session_id"] for row in one_take} == set(design.SESSIONS)
    assert {row["scheduled_light"] for row in one_take} == set(design.LIGHTS)
    assert {row["scheduled_eis"] for row in one_take} == set(
        design.EIS_STATES
    )
    assert {row["scheduled_class"] for row in one_take} == set(design.CLASSES)


def test_two_take_exact_cardinality_and_no_pseudo_replication(
    two_take: list[dict],
) -> None:
    assert len(two_take) == 4800
    assert Counter(row["island_id"] for row in two_take) == {
        island: 480 for island in design.ISLANDS
    }
    assert {row["take_number"] for row in two_take} == {1, 2}
    assert Counter(row["scheduled_take_id"] for row in two_take) == {
        "R1": 2400,
        "R2": 2400,
    }
    assert {row["technical_take_id"] for row in two_take} == {"T0"}
    assert not any(row["clip_id"].endswith("-T1") for row in two_take)
    assert all(not row["scheduled_cell_id"].endswith(("-T0", "-T1")) for row in two_take)
    assert all(row["attempt_id"].endswith("-T0") for row in two_take)
    analytic_cells = Counter(
        (
            row["island_id"],
            row["subject_id"],
            row["capture_unit_id"],
            row["session_id"],
            row["scheduled_light"],
            row["scheduled_eis"],
            row["scheduled_class"],
            row["take_number"],
        )
        for row in two_take
    )
    assert len(analytic_cells) == 4800
    assert set(analytic_cells.values()) == {1}


def test_source_prompt_and_session_are_matched_across_units_classes_takes(
    two_take: list[dict],
) -> None:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in two_take:
        key = (
            row["island_id"],
            row["subject_id"],
            row["session_id"],
            row["scheduled_light"],
            row["scheduled_eis"],
        )
        groups[key].append(row)

    assert len(groups) == 400
    for rows in groups.values():
        assert len(rows) == 12
        assert len({row["source_id"] for row in rows}) == 1
        assert len({row["source_unit_id"] for row in rows}) == 1
        assert len({row["prompt_id"] for row in rows}) == 1
        assert len({row["source_session_id"] for row in rows}) == 1
        assert rows[0]["source_session_id"] == rows[0]["session_id"]
        assert re.fullmatch(r"[0-9]{4}", rows[0]["prompt_id"])
        assert Counter(row["scheduled_class"] for row in rows) == {
            class_name: 4 for class_name in design.CLASSES
        }


def test_class_is_seed_randomized_within_every_contiguous_triplet(
    one_take: list[dict],
) -> None:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in one_take:
        groups[row["matched_triplet_id"]].append(row)
    assert len(groups) == 800

    permutations = Counter()
    for rows in groups.values():
        ordered = sorted(rows, key=lambda row: row["class_order_in_triplet"])
        permutation = tuple(row["scheduled_class"] for row in ordered)
        permutations[permutation] += 1
        assert set(permutation) == set(design.CLASSES)
        assert [row["class_order_in_triplet"] for row in ordered] == [1, 2, 3]
        orders = [row["schedule_order"] for row in ordered]
        assert orders == list(range(orders[0], orders[0] + 3))
    assert len(permutations) == 6


def test_operator_balance_on_required_marginals_and_early_late(
    one_take: list[dict],
) -> None:
    groupings = (
        ("island_id",),
        ("island_id", "session_id"),
        ("island_id", "subject_id"),
        ("island_id", "capture_unit_id"),
        ("island_id", "scheduled_light"),
        ("island_id", "scheduled_eis"),
        ("island_id", "scheduled_class"),
        ("island_id", "session_id", "early_late"),
        ("island_id", "session_id", "early_late", "scheduled_class"),
    )
    for fields in groupings:
        groups: dict[tuple, Counter] = defaultdict(Counter)
        for row in one_take:
            groups[tuple(row[field] for field in fields)][row["operator_id"]] += 1
        for key, counts in groups.items():
            island = key[0]
            assert set(counts) == {f"{island}-O01", f"{island}-O02"}
            assert len(set(counts.values())) == 1


def test_light_blocks_use_serpentine_counterbalance_without_rapid_relighting(
    one_take: list[dict],
) -> None:
    # Check one ordered block record per island/session/subject. Each subject has
    # four blocks, exactly one light change, and adjacent subjects join on the
    # same light rather than forcing a second immediate relight.
    for island in design.ISLANDS:
        for session in design.SESSIONS:
            subject_sequences: list[list[str]] = []
            subject_eis_by_light: list[dict[str, list[str]]] = []
            for position in design.SUBJECT_POSITIONS:
                subject_id = f"{island}-{position}"
                block_conditions: dict[str, tuple[str, str]] = {}
                for row in one_take:
                    if (
                        row["island_id"] == island
                        and row["session_id"] == session
                        and row["subject_id"] == subject_id
                    ):
                        block_conditions[row["block_id"]] = (
                            row["scheduled_light"],
                            row["scheduled_eis"],
                        )
                ordered_conditions = [
                    condition
                    for _, condition in sorted(
                        block_conditions.items(),
                        key=lambda item: int(item[0][-2:]),
                    )
                ]
                sequence = [light for light, _ in ordered_conditions]
                assert len(sequence) == 4
                assert sum(a != b for a, b in zip(sequence, sequence[1:])) == 1
                subject_sequences.append(sequence)
                eis_by_light = {
                    light: [
                        eis
                        for observed_light, eis in ordered_conditions
                        if observed_light == light
                    ]
                    for light in design.LIGHTS
                }
                assert all(set(values) == set(design.EIS_STATES) for values in eis_by_light.values())
                subject_eis_by_light.append(eis_by_light)
            for left, right in zip(subject_sequences, subject_sequences[1:]):
                assert left[-1] == right[0]
            for left, right in zip(
                subject_eis_by_light, subject_eis_by_light[1:]
            ):
                for light in design.LIGHTS:
                    assert left[light] == list(reversed(right[light]))


def test_fixed_outer_and_inner_maps_have_zero_overlap_and_full_coverage() -> None:
    maps = design.generate_fold_maps()
    audit = design.validate_fold_maps(maps)
    assert audit["status"] == "PASS"
    assert audit["zero_island_overlap"] is True
    assert len(maps["outer_folds"]) == 5

    outer_test = []
    for outer in maps["outer_folds"]:
        assert len(outer["test_islands"]) == 2
        assert len(outer["training_islands"]) == 8
        assert set(outer["test_islands"]).isdisjoint(outer["training_islands"])
        outer_test.extend(outer["test_islands"])
        inner_validation = []
        for inner in outer["inner_folds"]:
            assert len(inner["validation_islands"]) == 2
            assert len(inner["training_islands"]) == 6
            assert set(inner["validation_islands"]).isdisjoint(
                inner["training_islands"]
            )
            assert set(outer["test_islands"]).isdisjoint(
                inner["validation_islands"] + inner["training_islands"]
            )
            inner_validation.extend(inner["validation_islands"])
        assert Counter(inner_validation) == Counter(outer["training_islands"])
    assert Counter(outer_test) == Counter(design.ISLANDS)


def test_generation_is_reproducible_and_seed_sensitive(one_take: list[dict]) -> None:
    regenerated = design.generate_schedule(SEED, 1)
    alternate = design.generate_schedule(SEED + 1, 1)
    assert design.schedule_sha256(regenerated) == design.schedule_sha256(one_take)
    assert design.schedule_sha256(alternate) != design.schedule_sha256(one_take)
    assert [row["clip_id"] for row in alternate] != [
        row["clip_id"] for row in one_take
    ]


def test_checksum_helpers_are_canonical_and_stream_files(tmp_path: Path) -> None:
    left = {"b": [3, 2, 1], "a": {"z": True}}
    right = {"a": {"z": True}, "b": [3, 2, 1]}
    assert design.canonical_sha256(left) == design.canonical_sha256(right)
    expected = hashlib.sha256(design.canonical_json_bytes(left)).hexdigest()
    assert design.canonical_sha256(left) == expected

    payload_path = tmp_path / "payload.bin"
    payload_path.write_bytes(b"ten-island\x00payload\n")
    assert design.sha256_file(payload_path) == hashlib.sha256(
        payload_path.read_bytes()
    ).hexdigest()


def test_schema_is_valid_and_accepts_generated_draft_row(one_take: list[dict]) -> None:
    schema_path = PROJECT / "schemas" / "original_media.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["$schema"].endswith("draft/2020-12/schema")
    assert design.DESIGN_STATUS in schema["properties"]["design_status"]["enum"]

    required_core = {
        "protocol_revision",
        "scheduled_cell_id",
        "attempt_id",
        "clip_id",
        "island_id",
        "subject_id",
        "capture_unit_id",
        "source_unit_id",
        "display_id",
        "operator_id",
        "room_id",
        "session_id",
        "block_id",
        "scheduled_take_id",
        "prompt_id",
        "schedule_order_id",
        "scheduled_class",
        "observed_class",
        "scheduled_light",
        "observed_light",
        "scheduled_eis",
        "observed_eis",
        "original_bytes",
        "original_sha256",
        "parent_source_sha256",
        "matched_source_sha256",
        "codec",
        "camera_module_id",
        "eis_evidence",
        "lux_pre",
        "lux_post",
        "display_luminance_cdm2",
        "source_session_match",
        "prompt_match",
        "consent_code",
        "capture_status",
        "qc_flags",
        "operator_signature",
        "ingest_utc",
    }
    assert required_core <= set(schema["required"])
    assert set(one_take[0]) == set(schema["properties"])

    try:
        import jsonschema
    except ModuleNotFoundError:
        return
    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator_class(schema).validate(one_take[0])
    bona_fide = next(
        row for row in one_take if row["scheduled_class"] == "BONA_FIDE"
    )
    assert bona_fide["display_id"] is None
    validator_class(schema).validate(bona_fide)

    qc_pass_with_pending_facts = copy.deepcopy(one_take[0])
    qc_pass_with_pending_facts["capture_status"] = "QC_PASS"
    with pytest.raises(jsonschema.ValidationError):
        validator_class(schema).validate(qc_pass_with_pending_facts)

    replay_pending = copy.deepcopy(
        next(row for row in one_take if row["scheduled_class"] == "REPLAY_DP01")
    )
    replay_pending["capture_status"] = "INGESTED_PENDING_QC"
    replay_pending["original_path"] = "/immutable/replay.mp4"
    replay_pending["original_bytes"] = 1
    replay_pending["original_sha256"] = "a" * 64
    replay_pending["matched_source_sha256"] = "b" * 64
    replay_pending["ingest_utc"] = "2026-08-21T00:00:00Z"
    with pytest.raises(jsonschema.ValidationError):
        validator_class(schema).validate(replay_pending)

    ingested = copy.deepcopy(bona_fide)
    ingested["capture_status"] = "INGESTED_PENDING_QC"
    with pytest.raises(jsonschema.ValidationError):
        validator_class(schema).validate(ingested)
    ingested["matched_source_sha256"] = "a" * 64
    ingested["original_path"] = "/immutable/bona_fide.mp4"
    ingested["original_bytes"] = 1
    ingested["original_sha256"] = "b" * 64
    ingested["ingest_utc"] = "2026-08-21T00:00:00Z"
    validator_class(schema).validate(ingested)


def test_full_validation_reports_both_design_and_fold_proofs(
    one_take: list[dict], two_take: list[dict]
) -> None:
    one_audit = design.validate_design(one_take, design.generate_fold_maps())
    two_audit = design.validate_design(two_take, design.generate_fold_maps())
    assert one_audit["status"] == "PASS"
    assert one_audit["total_rows"] == 2400
    assert one_audit["rows_per_island"] == 240
    assert one_audit["unique_scheduled_cell_ids"] is True
    assert one_audit["unique_attempt_ids"] is True
    assert one_audit["operator_balance"] == "PASS"
    assert one_audit["matched_source_prompt_cells"] == 400
    assert one_audit["fold_validation"]["zero_island_overlap"] is True
    assert two_audit["status"] == "PASS"
    assert two_audit["total_rows"] == 4800
    assert two_audit["rows_per_island"] == 480


@pytest.mark.parametrize(
    "tamper",
    [
        "duplicate_id",
        "duplicate_scheduled_cell",
        "attempt_alias",
        "source",
        "operator",
        "fold",
    ],
)
def test_validation_fails_closed_on_tampering(
    one_take: list[dict], tamper: str
) -> None:
    rows = copy.deepcopy(one_take)
    folds = copy.deepcopy(design.generate_fold_maps())
    if tamper == "duplicate_id":
        rows[1]["clip_id"] = rows[0]["clip_id"]
    elif tamper == "duplicate_scheduled_cell":
        rows[1]["scheduled_cell_id"] = rows[0]["scheduled_cell_id"]
    elif tamper == "attempt_alias":
        rows[0]["attempt_id"] = rows[0]["attempt_id"].replace("-T0", "-T1")
    elif tamper == "source":
        rows[0]["prompt_id"] = "9999" if rows[0]["prompt_id"] != "9999" else "0000"
    elif tamper == "operator":
        island = rows[0]["island_id"]
        rows[0]["operator_id"] = (
            f"{island}-O02"
            if rows[0]["operator_id"] == f"{island}-O01"
            else f"{island}-O01"
        )
    else:
        folds["outer_folds"][0]["training_islands"][0] = folds["outer_folds"][0][
            "test_islands"
        ][0]

    with pytest.raises(design.DesignValidationError):
        design.validate_design(rows, folds)


def test_invalid_take_count_and_seed_are_rejected() -> None:
    for value in (0, 3, True):
        with pytest.raises(ValueError):
            design.generate_schedule(SEED, value)
    for value in (-1, 2**63):
        with pytest.raises(ValueError):
            design.generate_schedule(value, 1)
    with pytest.raises(TypeError):
        design.generate_schedule(True, 1)
