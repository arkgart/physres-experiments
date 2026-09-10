#!/usr/bin/env python3
"""Outcome-blind structural checks for the PHYSRES4-PRNU-R1 lock.

This utility deliberately does not read score files or compute performance.  It
checks only a protocol configuration and an acquisition manifest.  Run it
before confirmatory query identities are revealed.

Expected Arm A usage::

    python3 protocol_checks.py \
        --config locked_replication_config.json \
        --manifest data/prnu_bench_20/manifest.json \
        --output protocol_check_report.json \
        --verify-files

The nested locked JSON format above is validated exactly.  The prospective Arm
B path also accepts its acquisition CSV contract.  Both are documented in
``preregistration_draft.md``. ``--self-test`` exercises passing fixtures and
deliberate leakage/coverage failures without using study outcomes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PROTOCOL_ID = "PHYSRES4-PRNU-R1"
ARM_A = "A_EXISTING_DATA"
ARM_B = "B_PROSPECTIVE"
EXPECTED_METHODS = (
    "classic_ncc",
    "empirical_cutoff_chi",
    "gaussian_weighting_chi",
)
EXPECTED_CONSTANTS: dict[str, int | float] = {
    "analysis_seed": 20260814,
    "bootstrap_replicates": 20_000,
    "n_bands": 20,
    "wavelet_levels": 4,
    "wavelet_sigma": 5.0,
}
MIN_CONFIRMATORY_DEVICES = 20
MIN_CONFIRMATORY_MODELS = 5
MIN_UNITS_PER_MODEL = 2
REQUIRED_TEST_SESSIONS = {"T1", "T2"}
REQUIRED_LEVELS: dict[str, set[str]] = {
    "clean": {"native_still_jpeg", "native_video_h264"},
    "jpeg": {"jpeg_q70", "jpeg_q30"},
    "h264": {"h264_crf23", "h264_crf35"},
    "crop": {"crop_0p80", "crop_0p60"},
    "scale": {"scale_0p75", "scale_0p50"},
    "stabilization": {"stabilization_s15", "stabilization_s30"},
    "low_light": {"low_light_native_still", "low_light_native_video"},
}
ARM_A_DATASET_REVISION = "3cd515c8e989c9f7b1f2c8b8af232a6f341714dd"
ARM_A_DEVICES = (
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
ARM_A_TRUST_DEVICES = {
    "camera_2",
    "camera_3",
    "camera_4",
    "camera_5",
    "camera_6",
    "camera_8",
    "camera_9",
}
ARM_A_HAMA_DEVICES = set(ARM_A_DEVICES) - ARM_A_TRUST_DEVICES
ARM_A_LEVELS: dict[str, set[str]] = {
    "source": {"source_png"},
    "jpeg": {"jpeg70", "jpeg30"},
    "crop": {"crop80"},
    "scale": {"scale50"},
    "h264": {"h264_crf23", "h264_crf35"},
}
LOCKED_ARM_A_PROTOCOL_ID = "PHYSRES4-PRNUBENCH-R1"
LOCKED_ARM_A_CONDITIONS = (
    "clean",
    "jpeg70",
    "jpeg30",
    "h264_crf23",
    "h264_crf35",
    "crop80",
    "scale50",
)
LOCKED_ARM_A_STRESS = (
    "jpeg70",
    "jpeg30",
    "h264_crf23",
    "h264_crf35",
    "crop80",
    "scale50",
)
REQUIRED_MANIFEST_COLUMNS = {
    "opaque_file_id",
    "path",
    "source_relative_path",
    "sha256",
    "bytes",
    "partition",
    "device_id",
    "device_model",
    "session_id",
    "operator_id",
    "media_type",
    "condition_family",
    "condition_level",
    "base_capture_id",
    "role",
}
FORBIDDEN_OUTCOME_COLUMNS = {
    "score",
    "scores",
    "prediction",
    "predicted_device",
    "predicted_label",
    "correct",
    "correctness",
    "rank",
    "rank1",
    "reciprocal_rank",
    "auc",
    "eer",
    "match_label",
    "target_label",
    "y_true",
    "y_pred",
    "exclude_after_score",
    "posthoc_exclusion",
}
HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class Finding:
    severity: str
    code: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"severity": self.severity, "code": self.code, "message": self.message}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _finding(code: str, message: str, severity: str = "ERROR") -> Finding:
    return Finding(severity=severity, code=code, message=message)


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_config(config: dict[str, Any], *, allow_draft: bool) -> list[Finding]:
    findings: list[Finding] = []
    arm = str(config.get("arm", ""))
    if arm not in {ARM_A, ARM_B}:
        findings.append(
            _finding("CONFIG_ARM", f"arm must be {ARM_A!r} or {ARM_B!r}; got {arm!r}")
        )
    if config.get("protocol_id") != PROTOCOL_ID:
        findings.append(
            _finding("CONFIG_PROTOCOL_ID", f"protocol_id must equal {PROTOCOL_ID!r}")
        )
    accepted_status = {"LOCKED"} if not allow_draft else {"DRAFT", "LOCKED"}
    if config.get("status") not in accepted_status:
        findings.append(
            _finding(
                "CONFIG_STATUS",
                f"status must be one of {sorted(accepted_status)} for this invocation",
            )
        )
    methods = tuple(config.get("methods", ()))
    if methods != EXPECTED_METHODS:
        findings.append(
            _finding(
                "CONFIG_METHODS",
                f"methods must be exactly, in order, {EXPECTED_METHODS}; got {methods}",
            )
        )
    for name, expected in EXPECTED_CONSTANTS.items():
        value = config.get(name)
        numeric = _as_float(value)
        if numeric is None or numeric != float(expected):
            findings.append(
                _finding("CONFIG_CONSTANT", f"{name} must equal {expected!r}; got {value!r}")
            )

    minimum_devices = _as_int(config.get("confirmatory_min_devices"))
    if minimum_devices is None or minimum_devices < MIN_CONFIRMATORY_DEVICES:
        findings.append(
            _finding(
                "CONFIG_MIN_DEVICES",
                f"confirmatory_min_devices must be at least {MIN_CONFIRMATORY_DEVICES}",
            )
        )
    if arm == ARM_B:
        minimum_models = _as_int(config.get("confirmatory_min_models"))
        if minimum_models is None or minimum_models < MIN_CONFIRMATORY_MODELS:
            findings.append(
                _finding(
                    "CONFIG_MIN_MODELS",
                    f"confirmatory_min_models must be at least {MIN_CONFIRMATORY_MODELS}",
                )
            )
        units_per_model = _as_int(config.get("confirmatory_min_units_per_model"))
        if units_per_model is None or units_per_model < MIN_UNITS_PER_MODEL:
            findings.append(
                _finding(
                    "CONFIG_UNITS_PER_MODEL",
                    f"confirmatory_min_units_per_model must be at least {MIN_UNITS_PER_MODEL}",
                )
            )

    expected_levels = ARM_A_LEVELS if arm == ARM_A else REQUIRED_LEVELS

    configured_levels = config.get("required_condition_levels")
    if not isinstance(configured_levels, dict):
        findings.append(_finding("CONFIG_CONDITIONS", "required_condition_levels must be an object"))
    else:
        normalized = {str(k): set(map(str, v)) for k, v in configured_levels.items()}
        if normalized != expected_levels:
            findings.append(
                _finding(
                    "CONFIG_CONDITIONS",
                    f"required_condition_levels differs from the frozen matrix: {expected_levels}",
                )
            )

    if arm == ARM_A:
        if config.get("dataset_revision") != ARM_A_DATASET_REVISION:
            findings.append(
                _finding(
                    "CONFIG_DATASET_REVISION",
                    f"Arm A dataset_revision must equal {ARM_A_DATASET_REVISION}",
                )
            )
        if tuple(config.get("selected_device_ids", ())) != ARM_A_DEVICES:
            findings.append(
                _finding(
                    "CONFIG_ARM_A_DEVICES",
                    "Arm A selected_device_ids must exactly match the frozen ordered list",
                )
            )

    toolchain = config.get("toolchain")
    if not isinstance(toolchain, dict):
        findings.append(_finding("CONFIG_TOOLCHAIN", "toolchain must be an object"))
    else:
        required_tools = ["jpeg", "h264", "resampler", "prnu_vendor", "python_environment"]
        if arm == ARM_B:
            required_tools.append("stabilizer")
        for tool in required_tools:
            entry = toolchain.get(tool)
            if not isinstance(entry, dict):
                findings.append(_finding("CONFIG_TOOLCHAIN", f"missing toolchain entry {tool!r}"))
                continue
            for key in ("version", "command_or_identity", "digest"):
                if not str(entry.get(key, "")).strip():
                    findings.append(
                        _finding("CONFIG_TOOLCHAIN", f"toolchain.{tool}.{key} must be populated")
                    )

    fitted = config.get("fitted_parameter_files")
    if not isinstance(fitted, list) or not fitted:
        findings.append(
            _finding(
                "CONFIG_FITTED_FILES",
                "fitted_parameter_files must contain the frozen EC/GW parameter artifacts",
            )
        )
    else:
        names = set()
        for index, entry in enumerate(fitted):
            if not isinstance(entry, dict):
                findings.append(
                    _finding("CONFIG_FITTED_FILES", f"entry {index} must be an object")
                )
                continue
            names.add(str(entry.get("name", "")))
            if not str(entry.get("path", "")).strip():
                findings.append(
                    _finding("CONFIG_FITTED_FILES", f"entry {index} has no path")
                )
            digest = str(entry.get("sha256", ""))
            if not HEX64.fullmatch(digest):
                findings.append(
                    _finding("CONFIG_FITTED_FILES", f"entry {index} has invalid sha256")
                )
        for required in ("empirical_cutoff_weights", "gaussian_weights", "universal_weights"):
            if required not in names:
                findings.append(
                    _finding("CONFIG_FITTED_FILES", f"missing fitted artifact {required!r}")
                )

    for field in ("source_bundle_sha256", "development_manifest_sha256"):
        digest = str(config.get(field, ""))
        if not HEX64.fullmatch(digest):
            findings.append(_finding("CONFIG_HASH", f"{field} must be a 64-character SHA-256"))

    blinding = config.get("blinding")
    if not isinstance(blinding, dict):
        findings.append(_finding("CONFIG_BLINDING", "blinding must be an object"))
    else:
        if not bool(blinding.get("opaque_confirmatory_query_ids")):
            findings.append(
                _finding("CONFIG_BLINDING", "opaque_confirmatory_query_ids must be true")
            )
        custodian = str(blinding.get("truth_key_custodian", "")).strip()
        analyst = str(blinding.get("analyst", "")).strip()
        if not custodian or not analyst or custodian == analyst:
            findings.append(
                _finding(
                    "CONFIG_BLINDING",
                    "truth-key custodian and analyst must be populated and different",
                )
            )
        if bool(blinding.get("truth_key_revealed")):
            findings.append(
                _finding(
                    "CONFIG_OUTCOME_BLINDNESS",
                    "truth_key_revealed is true; lock checks must run before reveal",
                )
            )
    return findings


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        return list(reader), columns


def _row_id(row: dict[str, str], index: int) -> str:
    return row.get("opaque_file_id") or f"row-{index + 2}"


def _duplicates(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if value and count > 1)


def validate_manifest(
    rows: list[dict[str, str]],
    columns: list[str],
    *,
    arm: str,
    verify_files: bool,
) -> list[Finding]:
    findings: list[Finding] = []
    expected_levels = ARM_A_LEVELS if arm == ARM_A else REQUIRED_LEVELS
    column_set = set(columns)
    missing = sorted(REQUIRED_MANIFEST_COLUMNS - column_set)
    if missing:
        findings.append(_finding("MANIFEST_COLUMNS", f"missing columns: {missing}"))
        return findings

    normalized_columns = {name.strip().lower() for name in columns}
    forbidden = sorted(normalized_columns & FORBIDDEN_OUTCOME_COLUMNS)
    suspicious = sorted(
        name
        for name in normalized_columns
        if name.endswith(("_score", "_rank", "_correct", "_prediction"))
    )
    if forbidden or suspicious:
        findings.append(
            _finding(
                "MANIFEST_OUTCOME_COLUMNS",
                f"outcome-bearing columns are prohibited before scoring: {sorted(set(forbidden + suspicious))}",
            )
        )

    if not rows:
        findings.append(_finding("MANIFEST_EMPTY", "manifest contains no rows"))
        return findings

    duplicate_ids = _duplicates(row["opaque_file_id"].strip() for row in rows)
    duplicate_paths = _duplicates(row["path"].strip() for row in rows)
    if duplicate_ids:
        findings.append(_finding("MANIFEST_DUPLICATE_ID", f"duplicate opaque IDs: {duplicate_ids[:10]}"))
    if duplicate_paths:
        findings.append(_finding("MANIFEST_DUPLICATE_PATH", f"duplicate paths: {duplicate_paths[:10]}"))

    for index, row in enumerate(rows):
        rid = _row_id(row, index)
        for column in REQUIRED_MANIFEST_COLUMNS:
            if not str(row.get(column, "")).strip():
                findings.append(_finding("MANIFEST_EMPTY_VALUE", f"{rid}: empty {column}"))
        digest = row.get("sha256", "").strip()
        if digest and not HEX64.fullmatch(digest):
            findings.append(_finding("MANIFEST_HASH", f"{rid}: invalid sha256"))
        byte_count = _as_int(row.get("bytes"))
        if byte_count is None or byte_count <= 0:
            findings.append(_finding("MANIFEST_BYTES", f"{rid}: bytes must be positive"))
        if row.get("partition") not in {"development", "confirmatory"}:
            findings.append(
                _finding("MANIFEST_PARTITION", f"{rid}: invalid partition {row.get('partition')!r}")
            )
        if row.get("role") not in {"enrollment", "query"}:
            findings.append(_finding("MANIFEST_ROLE", f"{rid}: invalid role {row.get('role')!r}"))
        if row.get("media_type") not in {"still", "video"}:
            findings.append(
                _finding("MANIFEST_MEDIA", f"{rid}: invalid media_type {row.get('media_type')!r}")
            )
        family = row.get("condition_family")
        level = row.get("condition_level")
        if family not in expected_levels or level not in expected_levels.get(family, set()):
            findings.append(
                _finding(
                    "MANIFEST_CONDITION",
                    f"{rid}: invalid family/level {family!r}/{level!r}",
                )
            )
        expected_enrollment_session = "view_1" if arm == ARM_A else "E"
        expected_query_sessions = {"view_2"} if arm == ARM_A else REQUIRED_TEST_SESSIONS
        if row.get("role") == "enrollment" and row.get("session_id") != expected_enrollment_session:
            findings.append(
                _finding(
                    "MANIFEST_SESSION",
                    f"{rid}: enrollment must use session {expected_enrollment_session}",
                )
            )
        if row.get("role") == "query" and row.get("session_id") not in expected_query_sessions:
            findings.append(
                _finding(
                    "MANIFEST_SESSION",
                    f"{rid}: query session must be one of {sorted(expected_query_sessions)}",
                )
            )
        if verify_files and row.get("path"):
            file_path = Path(row["path"]).expanduser()
            if not file_path.is_file():
                findings.append(_finding("MANIFEST_FILE_MISSING", f"{rid}: {file_path}"))
            else:
                actual_bytes = file_path.stat().st_size
                if byte_count is not None and actual_bytes != byte_count:
                    findings.append(
                        _finding(
                            "MANIFEST_FILE_BYTES",
                            f"{rid}: {actual_bytes} != manifest {byte_count}",
                        )
                    )
                if HEX64.fullmatch(digest) and sha256_file(file_path).lower() != digest.lower():
                    findings.append(_finding("MANIFEST_FILE_HASH", f"{rid}: SHA-256 mismatch"))

    development_devices = {
        row["device_id"] for row in rows if row["partition"] == "development"
    }
    confirmatory_devices = {
        row["device_id"] for row in rows if row["partition"] == "confirmatory"
    }
    overlap = sorted(development_devices & confirmatory_devices)
    if overlap:
        findings.append(
            _finding(
                "MANIFEST_DEVICE_LEAKAGE",
                f"physical IDs appear in development and confirmatory partitions: {overlap[:10]}",
            )
        )
    if arm == ARM_B and len(development_devices) < 8:
        findings.append(
            _finding(
                "MANIFEST_DEVELOPMENT_N",
                f"found {len(development_devices)} development devices; require at least 8",
            )
        )
    if len(confirmatory_devices) < MIN_CONFIRMATORY_DEVICES:
        findings.append(
            _finding(
                "MANIFEST_CONFIRMATORY_N",
                f"found {len(confirmatory_devices)} confirmatory devices; require at least {MIN_CONFIRMATORY_DEVICES}",
            )
        )

    device_models: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["partition"] == "confirmatory":
            device_models[row["device_model"]].add(row["device_id"])
    if arm == ARM_B and len(device_models) < MIN_CONFIRMATORY_MODELS:
        findings.append(
            _finding(
                "MANIFEST_MODEL_N",
                f"found {len(device_models)} confirmatory models; require at least {MIN_CONFIRMATORY_MODELS}",
            )
        )
    sparse_models = {model: len(ids) for model, ids in device_models.items() if len(ids) < 2}
    if arm == ARM_B and sparse_models:
        findings.append(
            _finding(
                "MANIFEST_MODEL_UNITS",
                f"confirmatory models with fewer than 2 physical units: {sparse_models}",
            )
        )

    if arm == ARM_A:
        observed_order = tuple(device for device in ARM_A_DEVICES if device in confirmatory_devices)
        if confirmatory_devices != set(ARM_A_DEVICES) or observed_order != ARM_A_DEVICES:
            missing_devices = sorted(set(ARM_A_DEVICES) - confirmatory_devices)
            extra_devices = sorted(confirmatory_devices - set(ARM_A_DEVICES))
            findings.append(
                _finding(
                    "MANIFEST_ARM_A_DEVICES",
                    f"Arm A sensor set differs from lock; missing={missing_devices}, extra={extra_devices}",
                )
            )
        expected_by_model = {
            "Trust Tyro Ful HD": ARM_A_TRUST_DEVICES,
            "Hama C-400": ARM_A_HAMA_DEVICES,
        }
        observed_by_model = {model: ids for model, ids in device_models.items()}
        if observed_by_model != expected_by_model:
            findings.append(
                _finding(
                    "MANIFEST_ARM_A_MODEL",
                    f"Arm A model/device blocks differ from the frozen 7 Trust + 13 Hama cohort",
                )
            )

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["partition"] == "confirmatory":
            grouped[(row["device_id"], row["session_id"])].append(row)
    for device in sorted(confirmatory_devices):
        sessions = {
            row["session_id"]
            for row in rows
            if row["partition"] == "confirmatory" and row["device_id"] == device
        }
        enrollment_session = "view_1" if arm == ARM_A else "E"
        test_sessions = {"view_2"} if arm == ARM_A else REQUIRED_TEST_SESSIONS
        if enrollment_session not in sessions:
            findings.append(
                _finding("MANIFEST_ENROLLMENT", f"{device}: no {enrollment_session} enrollment session")
            )
        missing_sessions = sorted(test_sessions - sessions)
        if missing_sessions:
            findings.append(
                _finding(
                    "MANIFEST_TEST_SESSIONS",
                    f"{device}: missing test sessions {missing_sessions}",
                )
            )
        for session in test_sessions:
            session_rows = [
                row
                for row in grouped.get((device, session), [])
                if row["role"] == "query"
            ]
            observed = defaultdict(set)
            for row in session_rows:
                observed[row["condition_family"]].add(row["condition_level"])
            for family, required in expected_levels.items():
                absent = sorted(required - observed.get(family, set()))
                if absent:
                    findings.append(
                        _finding(
                            "MANIFEST_COVERAGE",
                            f"{device}/{session}/{family}: missing levels {absent}",
                        )
                    )

    if arm == ARM_A:
        for device in sorted(confirmatory_devices):
            expected_references = {
                f"{device}/view_1/capture_{index:06d}.png" for index in range(5)
            }
            observed_references = {
                row["source_relative_path"]
                for row in rows
                if row["partition"] == "confirmatory"
                and row["device_id"] == device
                and row["role"] == "enrollment"
                and row["session_id"] == "view_1"
            }
            enrollment_count = sum(
                row["partition"] == "confirmatory"
                and row["device_id"] == device
                and row["role"] == "enrollment"
                and row["session_id"] == "view_1"
                for row in rows
            )
            if enrollment_count != 5:
                findings.append(
                    _finding(
                        "MANIFEST_ARM_A_ENROLLMENT_COUNT",
                        f"{device}: expected exactly 5 view_1 enrollment payloads, found {enrollment_count}",
                    )
                )
            if observed_references != expected_references:
                findings.append(
                    _finding(
                        "MANIFEST_ARM_A_REFERENCE_PATHS",
                        f"{device}: view_1 paths are not the frozen first five captures",
                    )
                )
            expected_queries = {
                f"{device}/view_2/capture_{index:06d}.png" for index in range(4)
            }
            observed_query_sources = {
                row["source_relative_path"]
                for row in rows
                if row["partition"] == "confirmatory"
                and row["device_id"] == device
                and row["role"] == "query"
            }
            if observed_query_sources != expected_queries:
                findings.append(
                    _finding(
                        "MANIFEST_ARM_A_QUERY_PATHS",
                        f"{device}: derivatives do not map exactly to the frozen first four view_2 captures",
                    )
                )
            for family, levels in ARM_A_LEVELS.items():
                for level in levels:
                    count = sum(
                        row["partition"] == "confirmatory"
                        and row["device_id"] == device
                        and row["role"] == "query"
                        and row["session_id"] == "view_2"
                        and row["condition_family"] == family
                        and row["condition_level"] == level
                        for row in rows
                    )
                    if count != 4:
                        findings.append(
                            _finding(
                                "MANIFEST_ARM_A_QUERY_COUNT",
                                f"{device}/{family}/{level}: expected exactly 4 analyzed queries, found {count}",
                            )
                        )
            source_bases = {
                row["base_capture_id"]
                for row in rows
                if row["partition"] == "confirmatory"
                and row["device_id"] == device
                and row["role"] == "query"
                and row["condition_family"] == "source"
            }
            all_query_bases = {
                row["base_capture_id"]
                for row in rows
                if row["partition"] == "confirmatory"
                and row["device_id"] == device
                and row["role"] == "query"
            }
            if len(source_bases) != 4 or all_query_bases != source_bases:
                findings.append(
                    _finding(
                        "MANIFEST_ARM_A_BASE_BLOCKS",
                        f"{device}: derivatives must map to exactly the four frozen view_2 source blocks",
                    )
                )
    else:
        for device in sorted(confirmatory_devices):
            operators = {
                session: {
                    row["operator_id"]
                    for row in rows
                    if row["partition"] == "confirmatory"
                    and row["device_id"] == device
                    and row["session_id"] == session
                }
                for session in REQUIRED_TEST_SESSIONS
            }
            t1 = operators.get("T1", set())
            t2 = operators.get("T2", set())
            if t1 and t2 and t1 == t2 and len(t1) == 1:
                findings.append(
                    _finding(
                        "MANIFEST_OPERATOR_REUSE",
                        f"{device}: T1 and T2 use the same sole operator; preregister an exception",
                        severity="WARNING",
                    )
                )

    # A derivative block needs a stable source-level cluster key.  Reuse is
    # expected within a block, but the same key must not cross devices/sessions.
    base_scope: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        if row["role"] == "query":
            base_scope[row["base_capture_id"]].add((row["device_id"], row["session_id"]))
    crossed = {base: sorted(scope) for base, scope in base_scope.items() if len(scope) > 1}
    if crossed:
        sample = dict(list(crossed.items())[:10])
        findings.append(
            _finding(
                "MANIFEST_BASE_CAPTURE_CROSSING",
                f"base_capture_id crosses device/session boundaries: {sample}",
            )
        )
    return findings


def verify_config_artifacts(config: dict[str, Any], config_dir: Path) -> list[Finding]:
    findings: list[Finding] = []
    for entry in config.get("fitted_parameter_files", []):
        if not isinstance(entry, dict) or not entry.get("path"):
            continue
        path = Path(str(entry["path"]))
        if not path.is_absolute():
            path = config_dir / path
        if not path.is_file():
            findings.append(_finding("CONFIG_ARTIFACT_MISSING", f"missing fitted file: {path}"))
            continue
        expected = str(entry.get("sha256", "")).lower()
        if HEX64.fullmatch(expected) and sha256_file(path).lower() != expected:
            findings.append(_finding("CONFIG_ARTIFACT_HASH", f"SHA-256 mismatch: {path}"))
    return findings


def validate_locked_arm_a_config(config: dict[str, Any]) -> list[Finding]:
    """Validate the exact nested schema already frozen for the 20-sensor run."""

    findings: list[Finding] = []

    def expect(path: str, value: Any, expected: Any) -> None:
        if value != expected:
            findings.append(
                _finding("LOCKED_CONFIG_VALUE", f"{path} must equal {expected!r}; got {value!r}")
            )

    expect("protocol_id", config.get("protocol_id"), LOCKED_ARM_A_PROTOCOL_ID)
    expect(
        "protocol_status",
        config.get("protocol_status"),
        "LOCKED_BEFORE_PHYSRES4_PAYLOAD_DOWNLOAD_OR_SCORING",
    )
    expect("seed", config.get("seed"), 20260814)
    dataset = config.get("dataset", {})
    if not isinstance(dataset, dict):
        findings.append(_finding("LOCKED_CONFIG_DATASET", "dataset must be an object"))
        dataset = {}
    expect("dataset.id", dataset.get("id"), "unibuc-cs/PRNU")
    expect("dataset.revision", dataset.get("revision"), ARM_A_DATASET_REVISION)
    expect("dataset.official_evaluation_partition_only", dataset.get("official_evaluation_partition_only"), True)
    expect("dataset.prior_pilot_sensors_excluded", dataset.get("prior_pilot_sensors_excluded"), ["camera_19", "camera_21"])
    expect("dataset.confirmatory_sensors", tuple(dataset.get("confirmatory_sensors", ())), ARM_A_DEVICES)
    expect("dataset.reference_files_per_sensor", dataset.get("reference_files_per_sensor"), 5)
    expect("dataset.query_files_per_sensor", dataset.get("query_files_per_sensor"), 4)
    expected_selection = (
        "lowest numeric sensor IDs in the official evaluation partition, excluding prior "
        "pilot sensors 19 and 21, with both views and at least five lexicographic files per view"
    )
    expect("dataset.selection_rule", dataset.get("selection_rule"), expected_selection)

    canvas = config.get("analysis_canvas", {})
    expect("analysis_canvas.height", canvas.get("height"), 1080)
    expect("analysis_canvas.width", canvas.get("width"), 1920)
    expect(
        "analysis_canvas.rule",
        canvas.get("rule"),
        "top-left common native canvas; no content- or outcome-dependent crop",
    )
    extraction = config.get("prnu_extraction", {})
    expect("prnu_extraction.wavelet", extraction.get("wavelet"), "db4")
    expect("prnu_extraction.levels", extraction.get("levels"), 4)
    expect("prnu_extraction.sigma", _as_float(extraction.get("sigma")), 5.0)
    expect(
        "prnu_extraction.fingerprint_estimator",
        extraction.get("fingerprint_estimator"),
        "extract_multiple_aligned with processes=1",
    )
    expect("prnu_extraction.radial_bands", extraction.get("radial_bands"), 20)
    expect("prnu_extraction.epsilon", _as_float(extraction.get("epsilon")), 1e-20)

    methods = config.get("methods", {})
    expect("methods.primary", methods.get("primary"), "gaussian_weighting")
    expect("methods.secondary_confirmatory", methods.get("secondary_confirmatory"), "empirical_cutoff")
    expect("methods.baseline", methods.get("baseline"), "classic_ncc")
    expect("methods.condition_specific_weights", methods.get("condition_specific_weights"), True)

    conditions = config.get("conditions", {})
    if tuple(conditions) != LOCKED_ARM_A_CONDITIONS:
        findings.append(
            _finding(
                "LOCKED_CONFIG_CONDITIONS",
                f"condition order/set must be exactly {LOCKED_ARM_A_CONDITIONS}; got {tuple(conditions)}",
            )
        )
    jpeg70 = conditions.get("jpeg70", {})
    jpeg30 = conditions.get("jpeg30", {})
    for name, entry, quality in (("jpeg70", jpeg70, 70), ("jpeg30", jpeg30, 30)):
        expect(f"conditions.{name}.quality", entry.get("quality"), quality)
        expect(f"conditions.{name}.subsampling", entry.get("subsampling"), 2)
        expect(f"conditions.{name}.optimize", entry.get("optimize"), False)
        expect(f"conditions.{name}.progressive", entry.get("progressive"), False)
    for name, crf in (("h264_crf23", 23), ("h264_crf35", 35)):
        entry = conditions.get(name, {})
        expect(f"conditions.{name}.codec", entry.get("codec"), "libx264")
        expect(f"conditions.{name}.crf", entry.get("crf"), crf)
        expect(f"conditions.{name}.preset", entry.get("preset"), "medium")
        expect(f"conditions.{name}.pix_fmt", entry.get("pix_fmt"), "yuv420p")
        expect(f"conditions.{name}.frames", entry.get("frames"), 2)
        expect(f"conditions.{name}.gop", entry.get("gop"), 1)
        expect(f"conditions.{name}.bf", entry.get("bf"), 0)
    if set(conditions) & {"crop60", "scale60", "scale75", "stabilization", "low_light"}:
        findings.append(
            _finding(
                "LOCKED_CONFIG_EXTRA_CONDITION",
                "Arm A must not add crop60, scale60/75, stabilization, or low-light conditions",
            )
        )
    if "80 percent" not in str(conditions.get("crop80", {}).get("kind", "")):
        findings.append(_finding("LOCKED_CONFIG_CROP80", "crop80 definition is not the locked 80% crop"))
    if "50 percent" not in str(conditions.get("scale50", {}).get("kind", "")):
        findings.append(_finding("LOCKED_CONFIG_SCALE50", "scale50 definition is not the locked 50% scale"))

    unavailable = config.get("unavailable_confirmatory_conditions", {})
    if set(unavailable) != {"stabilization", "low_light"}:
        findings.append(
            _finding(
                "LOCKED_CONFIG_UNAVAILABLE",
                "stabilization and low_light must remain explicitly unavailable in Arm A",
            )
        )
    endpoint = config.get("endpoint", {})
    expect("endpoint.primary", endpoint.get("primary"), "device-macro stress rank-1 for Gaussian minus classic NCC")
    expect("endpoint.stress_conditions", tuple(endpoint.get("stress_conditions", ())), LOCKED_ARM_A_STRESS)
    expect("endpoint.strict_ties_are_failures", endpoint.get("strict_ties_are_failures"), True)
    bootstrap = config.get("bootstrap", {})
    expect("bootstrap.replicates", bootstrap.get("replicates"), 20_000)
    expect("bootstrap.cluster", bootstrap.get("cluster"), "physical sensor")
    expect("bootstrap.paired_across_methods", bootstrap.get("paired_across_methods"), True)
    expect("bootstrap.seed", bootstrap.get("seed"), 20260814)
    expect("bootstrap.interval", bootstrap.get("interval"), "percentile 95 percent")
    gates = config.get("decision_gates", {})
    expected_gates = {
        "primary_delta_at_least": 0.05,
        "primary_ci_low_greater_than": 0.0,
        "clean_delta_at_least": -0.01,
        "no_stress_condition_delta_below": -0.05,
        "aligned_shift_control_ci_low_greater_than": 0.0,
        "minimum_valid_sensors": 20,
    }
    expect("decision_gates", gates, expected_gates)
    return findings


def validate_locked_arm_a_manifest(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    config_path: Path,
    verify_files: bool,
) -> tuple[list[Finding], int]:
    findings: list[Finding] = []
    files = manifest.get("files", [])
    if not isinstance(files, list):
        return [_finding("LOCKED_MANIFEST_FILES", "files must be a list")], 0
    if manifest.get("protocol_id") != LOCKED_ARM_A_PROTOCOL_ID:
        findings.append(_finding("LOCKED_MANIFEST_PROTOCOL", "manifest protocol_id mismatch"))
    if manifest.get("dataset_revision") != ARM_A_DATASET_REVISION:
        findings.append(_finding("LOCKED_MANIFEST_REVISION", "manifest dataset revision mismatch"))
    expected_config_hash = sha256_file(config_path)
    if manifest.get("locked_config_sha256") != expected_config_hash:
        findings.append(
            _finding(
                "LOCKED_MANIFEST_CONFIG_HASH",
                f"locked_config_sha256 does not match {config_path}",
            )
        )
    if manifest.get("file_count") != 180 or len(files) != 180:
        findings.append(
            _finding(
                "LOCKED_MANIFEST_COUNT",
                f"expected 180 payload entries; header={manifest.get('file_count')!r}, actual={len(files)}",
            )
        )
    byte_sum = sum(_as_int(entry.get("bytes")) or 0 for entry in files if isinstance(entry, dict))
    if manifest.get("total_bytes") != byte_sum:
        findings.append(_finding("LOCKED_MANIFEST_BYTES", "total_bytes does not equal file-entry sum"))

    identities: list[tuple[str, str, str]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    sensors: set[str] = set()
    for index, entry in enumerate(files):
        if not isinstance(entry, dict):
            findings.append(_finding("LOCKED_MANIFEST_ENTRY", f"entry {index} is not an object"))
            continue
        outcome_keys = set(map(str.lower, entry)) & FORBIDDEN_OUTCOME_COLUMNS
        if outcome_keys:
            findings.append(
                _finding(
                    "LOCKED_MANIFEST_OUTCOME",
                    f"entry {index} contains prohibited outcome keys {sorted(outcome_keys)}",
                )
            )
        sensor = str(entry.get("sensor", ""))
        view = str(entry.get("view", ""))
        role = str(entry.get("role", ""))
        path = str(entry.get("repo_path", ""))
        local_path = str(entry.get("local_path", ""))
        sensors.add(sensor)
        grouped[(sensor, role)].append(entry)
        identities.append((sensor, role, path))
        if role == "reference" and view != "view_1":
            findings.append(_finding("LOCKED_MANIFEST_VIEW", f"{path}: reference must use view_1"))
        if role == "query" and view != "view_2":
            findings.append(_finding("LOCKED_MANIFEST_VIEW", f"{path}: query must use view_2"))
        if role not in {"reference", "query"}:
            findings.append(_finding("LOCKED_MANIFEST_ROLE", f"{path}: invalid role {role!r}"))
        if not path.startswith(f"{sensor}/{view}/") or not path.lower().endswith(".png"):
            findings.append(_finding("LOCKED_MANIFEST_PATH", f"malformed repo_path {path!r}"))
        if local_path != path:
            findings.append(_finding("LOCKED_MANIFEST_LOCAL_PATH", f"local_path differs from repo_path: {path}"))
        digest = str(entry.get("sha256", ""))
        if not HEX64.fullmatch(digest):
            findings.append(_finding("LOCKED_MANIFEST_HASH", f"{path}: invalid SHA-256"))
        size = _as_int(entry.get("bytes"))
        if size is None or size <= 0:
            findings.append(_finding("LOCKED_MANIFEST_SIZE", f"{path}: invalid byte count"))
        if verify_files and local_path:
            payload = manifest_path.parent / local_path
            if not payload.is_file():
                findings.append(_finding("LOCKED_MANIFEST_MISSING", f"missing payload {payload}"))
            else:
                if size is not None and payload.stat().st_size != size:
                    findings.append(_finding("LOCKED_MANIFEST_FILE_SIZE", f"size mismatch {payload}"))
                if HEX64.fullmatch(digest) and sha256_file(payload).lower() != digest.lower():
                    findings.append(_finding("LOCKED_MANIFEST_FILE_HASH", f"SHA-256 mismatch {payload}"))
    if len(identities) != len(set(identities)):
        findings.append(_finding("LOCKED_MANIFEST_DUPLICATE", "duplicate sensor/role/repo_path entry"))
    if sensors != set(ARM_A_DEVICES):
        findings.append(
            _finding(
                "LOCKED_MANIFEST_SENSORS",
                f"sensor set differs; missing={sorted(set(ARM_A_DEVICES)-sensors)}, extra={sorted(sensors-set(ARM_A_DEVICES))}",
            )
        )
    if {"camera_19", "camera_21"} & sensors:
        findings.append(_finding("LOCKED_MANIFEST_PILOT_LEAKAGE", "pilot sensors 19/21 are present"))
    for sensor in ARM_A_DEVICES:
        for role, count in (("reference", 5), ("query", 4)):
            entries = grouped.get((sensor, role), [])
            if len(entries) != count:
                findings.append(
                    _finding(
                        "LOCKED_MANIFEST_PER_SENSOR_COUNT",
                        f"{sensor}/{role}: expected {count}, found {len(entries)}",
                    )
                )
                continue
            positions = [entry.get("position") for entry in entries]
            if sorted(positions) != list(range(count)):
                findings.append(
                    _finding(
                        "LOCKED_MANIFEST_POSITIONS",
                        f"{sensor}/{role}: positions must be 0..{count-1}",
                    )
                )
            ordered_paths = [
                str(entry.get("repo_path", ""))
                for entry in sorted(entries, key=lambda item: int(item.get("position", -1)))
            ]
            if ordered_paths != sorted(ordered_paths):
                findings.append(
                    _finding(
                        "LOCKED_MANIFEST_LEXICOGRAPHIC",
                        f"{sensor}/{role}: position order is not lexicographic",
                    )
                )
    return findings, len(files)


def run_checks(
    config_path: Path,
    manifest_path: Path,
    *,
    allow_draft: bool = False,
    verify_files: bool = False,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("protocol config must contain one JSON object")
    if config.get("protocol_id") == LOCKED_ARM_A_PROTOCOL_ID:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("locked Arm A manifest must contain one JSON object")
        findings = validate_locked_arm_a_config(config)
        manifest_findings, row_count = validate_locked_arm_a_manifest(
            manifest,
            manifest_path=manifest_path,
            config_path=config_path,
            verify_files=verify_files,
        )
        findings.extend(manifest_findings)
        weights_path = config_path.parent / "frozen_weights.json"
        if weights_path.is_file():
            weights = json.loads(weights_path.read_text(encoding="utf-8"))
            if weights.get("protocol_id") != LOCKED_ARM_A_PROTOCOL_ID:
                findings.append(_finding("LOCKED_WEIGHTS_PROTOCOL", "frozen_weights protocol mismatch"))
            if tuple(weights.get("conditions", ())) != LOCKED_ARM_A_CONDITIONS:
                findings.append(_finding("LOCKED_WEIGHTS_CONDITIONS", "frozen_weights conditions mismatch"))
            if weights.get("future_test_payloads_opened") is not False:
                findings.append(_finding("LOCKED_WEIGHTS_TIMING", "weights were not marked frozen before payload access"))
            recorded_hash = weights.get("hashes", {}).get("locked_config_sha256")
            if recorded_hash != sha256_file(config_path):
                findings.append(_finding("LOCKED_WEIGHTS_CONFIG_HASH", "frozen_weights config hash mismatch"))
        rows: list[dict[str, str]] = []
    else:
        rows, columns = read_manifest(manifest_path)
        findings = validate_config(config, allow_draft=allow_draft)
        findings.extend(
            validate_manifest(
                rows,
                columns,
                arm=str(config.get("arm", "")),
                verify_files=verify_files,
            )
        )
        row_count = len(rows)
        if verify_files:
            findings.extend(verify_config_artifacts(config, config_path.parent))
    errors = [finding for finding in findings if finding.severity == "ERROR"]
    warnings = [finding for finding in findings if finding.severity == "WARNING"]
    report = {
        "protocol_id": str(config.get("protocol_id", PROTOCOL_ID)),
        "status": "PASS" if not errors else "FAIL",
        "outcome_blind_scope": "config_and_acquisition_manifest_only",
        "config_path": str(config_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "config_canonical_sha256": canonical_json_hash(config),
        "manifest_sha256": sha256_file(manifest_path),
        "rows": row_count,
        "errors": len(errors),
        "warnings": len(warnings),
        "findings": [finding.as_dict() for finding in findings],
    }
    return report


def _fixture_config(root: Path) -> dict[str, Any]:
    dummy_hash = "0" * 64
    return {
        "protocol_id": PROTOCOL_ID,
        "arm": ARM_B,
        "status": "LOCKED",
        "methods": list(EXPECTED_METHODS),
        **EXPECTED_CONSTANTS,
        "confirmatory_min_devices": 20,
        "confirmatory_min_models": 5,
        "confirmatory_min_units_per_model": 2,
        "required_condition_levels": {
            family: sorted(levels) for family, levels in REQUIRED_LEVELS.items()
        },
        "toolchain": {
            name: {
                "version": "self-test",
                "command_or_identity": "self-test",
                "digest": dummy_hash,
            }
            for name in (
                "jpeg",
                "h264",
                "resampler",
                "stabilizer",
                "prnu_vendor",
                "python_environment",
            )
        },
        "fitted_parameter_files": [
            {"name": name, "path": str(root / f"{name}.json"), "sha256": dummy_hash}
            for name in (
                "empirical_cutoff_weights",
                "gaussian_weights",
                "universal_weights",
            )
        ],
        "source_bundle_sha256": dummy_hash,
        "development_manifest_sha256": dummy_hash,
        "blinding": {
            "opaque_confirmatory_query_ids": True,
            "truth_key_custodian": "custodian",
            "analyst": "analyst",
            "truth_key_revealed": False,
        },
    }


def _fixture_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    digest = "a" * 64
    sequence = 0
    all_levels = [(family, level) for family, levels in REQUIRED_LEVELS.items() for level in sorted(levels)]
    for partition, count, prefix in [("development", 8, "D"), ("confirmatory", 20, "C")]:
        for device_index in range(count):
            device = f"{prefix}{device_index:02d}"
            model = f"model_{device_index % (4 if partition == 'development' else 5)}"
            for media, level in [("still", "native_still_jpeg"), ("video", "native_video_h264")]:
                sequence += 1
                rows.append(
                    {
                        "opaque_file_id": f"F{sequence:06d}",
                        "path": f"/fixture/F{sequence:06d}.bin",
                        "source_relative_path": f"fixture/{device}/E/{media}/{sequence}",
                        "sha256": digest,
                        "bytes": "100",
                        "partition": partition,
                        "device_id": device,
                        "device_model": model,
                        "session_id": "E",
                        "operator_id": "op_enroll",
                        "media_type": media,
                        "condition_family": "clean",
                        "condition_level": level,
                        "base_capture_id": f"{device}_E_{media}",
                        "role": "enrollment",
                    }
                )
            for session, operator in [("T1", "op_a"), ("T2", "op_b")]:
                for family, level in all_levels:
                    sequence += 1
                    media = "video" if level in {"native_video_h264", "h264_crf23", "h264_crf35", "stabilization_s15", "stabilization_s30", "low_light_native_video"} else "still"
                    rows.append(
                        {
                            "opaque_file_id": f"F{sequence:06d}",
                            "path": f"/fixture/F{sequence:06d}.bin",
                            "source_relative_path": f"fixture/{device}/{session}/{sequence}",
                            "sha256": digest,
                            "bytes": "100",
                            "partition": partition,
                            "device_id": device,
                            "device_model": model,
                            "session_id": session,
                            "operator_id": operator,
                            "media_type": media,
                            "condition_family": family,
                            "condition_level": level,
                            "base_capture_id": f"{device}_{session}_{sequence}",
                            "role": "query",
                        }
                    )
    return rows


def _fixture_arm_a_config(root: Path) -> dict[str, Any]:
    config = _fixture_config(root)
    config["arm"] = ARM_A
    config["dataset_revision"] = ARM_A_DATASET_REVISION
    config["selected_device_ids"] = list(ARM_A_DEVICES)
    config["required_condition_levels"] = {
        family: sorted(levels) for family, levels in ARM_A_LEVELS.items()
    }
    config["toolchain"].pop("stabilizer")
    return config


def _fixture_arm_a_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    digest = "b" * 64
    sequence = 0
    for device in ARM_A_DEVICES:
        for reference in range(5):
            sequence += 1
            rows.append(
                {
                    "opaque_file_id": f"A{sequence:06d}",
                    "path": f"/fixture/A{sequence:06d}.png",
                    "source_relative_path": f"{device}/view_1/capture_{reference:06d}.png",
                    "sha256": digest,
                    "bytes": "100",
                    "partition": "confirmatory",
                    "device_id": device,
                    "device_model": "Trust Tyro Ful HD" if device in ARM_A_TRUST_DEVICES else "Hama C-400",
                    "session_id": "view_1",
                    "operator_id": "dataset_unknown",
                    "media_type": "still",
                    "condition_family": "source",
                    "condition_level": "source_png",
                    "base_capture_id": f"{device}_view1_{reference}",
                    "role": "enrollment",
                }
            )
        for query in range(4):
            base = f"{device}_view2_{query}"
            for family, levels in ARM_A_LEVELS.items():
                for level in sorted(levels):
                    sequence += 1
                    rows.append(
                        {
                            "opaque_file_id": f"A{sequence:06d}",
                            "path": f"/fixture/A{sequence:06d}.bin",
                            "source_relative_path": f"{device}/view_2/capture_{query:06d}.png",
                            "sha256": digest,
                            "bytes": "100",
                            "partition": "confirmatory",
                            "device_id": device,
                            "device_model": "Trust Tyro Ful HD" if device in ARM_A_TRUST_DEVICES else "Hama C-400",
                            "session_id": "view_2",
                            "operator_id": "dataset_unknown",
                            "media_type": "video" if family == "h264" else "still",
                            "condition_family": family,
                            "condition_level": level,
                            "base_capture_id": base,
                            "role": "query",
                        }
                    )
    return rows


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="physres4_protocol_check_") as temporary:
        root = Path(temporary)
        config_path = root / "config.json"
        manifest_path = root / "manifest.csv"
        config_path.write_text(json.dumps(_fixture_config(root), indent=2), encoding="utf-8")
        rows = _fixture_rows()
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(REQUIRED_MANIFEST_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
        passing = run_checks(config_path, manifest_path)
        if passing["status"] != "PASS":
            raise AssertionError(f"passing fixture failed: {passing['findings'][:5]}")

        leaked_path = root / "leaked.csv"
        leaked_rows = [dict(row, score="0.7") for row in rows]
        with leaked_path.open("w", encoding="utf-8", newline="") as handle:
            fields = sorted(REQUIRED_MANIFEST_COLUMNS | {"score"})
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(leaked_rows)
        leaked = run_checks(config_path, leaked_path)
        if leaked["status"] != "FAIL" or not any(
            item["code"] == "MANIFEST_OUTCOME_COLUMNS" for item in leaked["findings"]
        ):
            raise AssertionError("outcome-column fixture was not rejected")

        incomplete_path = root / "incomplete.csv"
        incomplete_rows = [row for row in rows if row["device_id"] != "C19"]
        with incomplete_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(REQUIRED_MANIFEST_COLUMNS))
            writer.writeheader()
            writer.writerows(incomplete_rows)
        incomplete = run_checks(config_path, incomplete_path)
        if incomplete["status"] != "FAIL" or not any(
            item["code"] == "MANIFEST_CONFIRMATORY_N" for item in incomplete["findings"]
        ):
            raise AssertionError("under-sized confirmatory fixture was not rejected")

        arm_a_config_path = root / "arm_a_config.json"
        arm_a_manifest_path = root / "arm_a_manifest.csv"
        arm_a_config_path.write_text(
            json.dumps(_fixture_arm_a_config(root), indent=2), encoding="utf-8"
        )
        with arm_a_manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(REQUIRED_MANIFEST_COLUMNS))
            writer.writeheader()
            writer.writerows(_fixture_arm_a_rows())
        arm_a = run_checks(arm_a_config_path, arm_a_manifest_path)
        if arm_a["status"] != "PASS":
            raise AssertionError(f"Arm A passing fixture failed: {arm_a['findings'][:5]}")

        # When run inside the project, also validate the actual outcome-free
        # nested lock and its 180-entry payload manifest.  No score file is read.
        project_root = Path(__file__).resolve().parent
        locked_config = project_root / "locked_replication_config.json"
        locked_manifest = project_root / "data" / "prnu_bench_20" / "manifest.json"
        if locked_config.is_file() and locked_manifest.is_file():
            locked = run_checks(locked_config, locked_manifest, verify_files=False)
            if locked["status"] != "PASS":
                raise AssertionError(
                    f"actual locked Arm A structure failed: {locked['findings'][:5]}"
                )
    print("protocol_checks.py self-test: PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-draft", action="store_true")
    parser.add_argument("--verify-files", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.config is None or args.manifest is None:
        parser.error("--config and --manifest are required unless --self-test is used")
    report = run_checks(
        args.config,
        args.manifest,
        allow_draft=args.allow_draft,
        verify_files=args.verify_files,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
