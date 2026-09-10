#!/usr/bin/env python3
"""Create and fail-closed audit the physical-island inventory."""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
ISLANDS = tuple(f"I{i:02d}" for i in range(1, 11))
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DISPLAY_REQUIRED_FIELDS = (
    "manufacturer",
    "model",
    "serial",
    "panel_technology",
    "physical_width_mm",
    "physical_height_mm",
    "native_resolution",
    "refresh_rate_hz",
    "color_mode",
    "brightness_setting_percent",
    "playback_app_and_version",
)
GEOMETRY_REQUIRED_FIELDS = (
    "camera_face_distance_cm",
    "camera_height_cm",
    "camera_yaw_pitch_roll_tolerance_deg",
    "display_camera_distance_cm",
    "display_viewing_angle_deg",
    "replay_scaling_letterbox_policy",
    "face_framing_target_sha256",
    "motion_metronome_spec_sha256",
)


class InventoryError(ValueError):
    pass


def generate_inventory_template() -> dict[str, Any]:
    islands = []
    for island in ISLANDS:
        islands.append(
            {
                "island_id": island,
                "capture_units": [
                    {
                        "capture_unit_id": f"{island}-C{position:02d}",
                        "manufacturer": None,
                        "model": None,
                        "serial": None,
                        "camera_module": None,
                        "native_mode": "1920x1080_30fps",
                        "firmware": None,
                        "os": None,
                        "camera_app_and_version": None,
                        "native_eis_off_on_verified": False,
                        "fixed_ois_policy": None,
                    }
                    for position in (1, 2)
                ],
                "displays": [
                    {
                        "display_id": f"{island}-DP{position:02d}",
                        "manufacturer": None,
                        "model": None,
                        "serial": None,
                        "panel_technology": None,
                        "physical_width_mm": None,
                        "physical_height_mm": None,
                        "native_resolution": None,
                        "refresh_rate_hz": None,
                        "color_mode": None,
                        "brightness_setting_percent": None,
                        "playback_app_and_version": None,
                        "white_luminance_target_cdm2": 150,
                        "scale_percent": 100,
                        "native_resolution_verified": False,
                        "frame_interpolation_disabled": False,
                        "dynamic_contrast_disabled": False,
                        "automatic_brightness_disabled": False,
                    }
                    for position in (1, 2)
                ],
                "source_unit": {
                    "source_unit_id": f"{island}-SRC01",
                    "manufacturer": None,
                    "model": None,
                    "serial": None,
                    "capture_policy_sha256": None,
                },
                "subject_ids": [f"{island}-P{position:02d}" for position in range(1, 6)],
                "operators": [
                    {"operator_id": f"{island}-O{position:02d}", "pseudonym": None}
                    for position in (1, 2)
                ],
                "room_id": f"{island}-ROOM01",
                "room_or_bay_description": None,
                "exclusive_platform_account_id": None,
                "exclusive_mounting_kit_id": None,
                "exclusive_media_store_id": None,
                "lux_meter": {
                    "manufacturer": None,
                    "model": None,
                    "serial": None,
                    "calibration_certificate_sha256": None,
                    "calibration_date": None,
                    "calibration_due_date": None,
                },
                "capture_geometry": {
                    "camera_face_distance_cm": None,
                    "camera_height_cm": None,
                    "camera_yaw_pitch_roll_tolerance_deg": None,
                    "display_camera_distance_cm": None,
                    "display_viewing_angle_deg": None,
                    "replay_scaling_letterbox_policy": None,
                    "face_framing_target_sha256": None,
                    "motion_metronome_spec_sha256": None,
                },
            }
        )
    return {
        "status": "TEMPLATE_NOT_VERIFIED",
        "protocol_revision": "PHYSRES5-ARM-B-10I-R3-DRAFT",
        "islands": islands,
    }


def _require(condition: bool, message: str, blockers: list[str]) -> None:
    if not condition:
        blockers.append(message)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def audit_inventory(
    value: Mapping[str, Any], *, as_of_date: date | None = None
) -> dict[str, Any]:
    """Audit inventory topology and facts as of a concrete calendar date."""

    effective_date = date.today() if as_of_date is None else as_of_date
    if not isinstance(effective_date, date):
        raise TypeError("as_of_date must be a datetime.date")
    blockers: list[str] = []
    _require(
        value.get("status") == "VERIFIED_BEFORE_E",
        "inventory status is not VERIFIED_BEFORE_E",
        blockers,
    )
    islands = list(value.get("islands", []))
    _require(len(islands) == 10, "exactly ten islands required", blockers)
    observed_ids = [item.get("island_id") for item in islands]
    _require(observed_ids == list(ISLANDS), "islands must be ordered I01..I10", blockers)

    global_serials: list[str] = []
    global_operators: list[str] = []
    global_subjects: list[str] = []
    global_rooms: list[str] = []
    global_accounts: list[str] = []
    global_mounts: list[str] = []
    global_stores: list[str] = []
    for entry in islands:
        island = str(entry.get("island_id"))
        units = list(entry.get("capture_units", []))
        displays = list(entry.get("displays", []))
        operators = list(entry.get("operators", []))
        subjects = list(entry.get("subject_ids", []))
        _require(len(units) == 2, f"{island}: two capture units required", blockers)
        _require(len(displays) == 2, f"{island}: two displays required", blockers)
        _require(len(operators) == 2, f"{island}: two operators required", blockers)
        _require(len(subjects) == 5 and len(set(subjects)) == 5, f"{island}: five subjects required", blockers)
        _require(
            subjects == [f"{island}-P{position:02d}" for position in range(1, 6)],
            f"{island}: subject IDs do not match protocol positions",
            blockers,
        )
        _require(
            [item.get("operator_id") for item in operators]
            == [f"{island}-O01", f"{island}-O02"],
            f"{island}: operator IDs do not match protocol positions",
            blockers,
        )
        _require(
            all(bool(item.get("pseudonym")) for item in operators),
            f"{island}: operator pseudonym missing",
            blockers,
        )
        _require(entry.get("room_id") == f"{island}-ROOM01", f"{island}: room ID mismatch", blockers)
        _require(bool(entry.get("room_or_bay_description")), f"{island}: room description missing", blockers)
        global_subjects.extend(subjects)
        global_operators.extend(str(item.get("operator_id") or "") for item in operators)
        global_rooms.append(str(entry.get("room_id") or ""))
        global_accounts.append(str(entry.get("exclusive_platform_account_id") or ""))
        global_mounts.append(str(entry.get("exclusive_mounting_kit_id") or ""))
        global_stores.append(str(entry.get("exclusive_media_store_id") or ""))

        if len(units) == 2:
            _require(
                [item.get("capture_unit_id") for item in units]
                == [f"{island}-C01", f"{island}-C02"],
                f"{island}: capture-unit IDs mismatch",
                blockers,
            )
            same_fields = (
                "manufacturer", "model", "camera_module", "native_mode",
                "firmware", "os", "camera_app_and_version", "fixed_ois_policy",
            )
            for field in same_fields:
                values = [item.get(field) for item in units]
                _require(all(values) and values[0] == values[1], f"{island}: capture units differ/miss {field}", blockers)
            serials = [str(item.get("serial") or "") for item in units]
            _require(all(serials) and len(set(serials)) == 2, f"{island}: distinct unit serials required", blockers)
            _require(all(item.get("native_eis_off_on_verified") is True for item in units), f"{island}: EIS off/on unverified", blockers)
            global_serials.extend(serials)
        if len(displays) == 2:
            _require(
                [item.get("display_id") for item in displays]
                == [f"{island}-DP01", f"{island}-DP02"],
                f"{island}: display IDs mismatch",
                blockers,
            )
        for display in displays:
            for field in DISPLAY_REQUIRED_FIELDS:
                _require(bool(display.get(field)), f"{island}: display {field} missing", blockers)
            for field in ("physical_width_mm", "physical_height_mm", "refresh_rate_hz"):
                _require(
                    _positive_number(display.get(field)),
                    f"{island}: display {field} must be positive",
                    blockers,
                )
            brightness = display.get("brightness_setting_percent")
            _require(
                _positive_number(brightness) and float(brightness) <= 100,
                f"{island}: display brightness setting must be in (0, 100] percent",
                blockers,
            )
            _require(
                display.get("white_luminance_target_cdm2") == 150,
                f"{island}: display luminance target must be 150 cd/m2",
                blockers,
            )
            _require(display.get("scale_percent") == 100, f"{island}: display scale must be 100%", blockers)
            for field in (
                "native_resolution_verified",
                "frame_interpolation_disabled",
                "dynamic_contrast_disabled",
                "automatic_brightness_disabled",
            ):
                _require(display.get(field) is True, f"{island}: display {field} is not true", blockers)
            serial = str(display.get("serial") or "")
            global_serials.append(serial)
        source = entry.get("source_unit", {})
        _require(source.get("source_unit_id") == f"{island}-SRC01", f"{island}: source-unit ID mismatch", blockers)
        for field in ("manufacturer", "model", "serial", "capture_policy_sha256"):
            _require(bool(source.get(field)), f"{island}: source {field} missing", blockers)
        _require(
            _is_sha256(source.get("capture_policy_sha256")),
            f"{island}: source capture_policy_sha256 invalid",
            blockers,
        )
        source_serial = str(source.get("serial") or "")
        global_serials.append(source_serial)
        meter = entry.get("lux_meter", {})
        for field in (
            "manufacturer", "model", "serial", "calibration_certificate_sha256",
            "calibration_date", "calibration_due_date",
        ):
            _require(bool(meter.get(field)), f"{island}: lux meter {field} missing", blockers)
        _require(
            _is_sha256(meter.get("calibration_certificate_sha256")),
            f"{island}: lux meter calibration certificate SHA-256 invalid",
            blockers,
        )
        try:
            calibration_date = date.fromisoformat(str(meter.get("calibration_date")))
            due_date = date.fromisoformat(str(meter.get("calibration_due_date")))
            _require(due_date > calibration_date, f"{island}: lux meter calibration dates invalid", blockers)
            _require(
                calibration_date <= effective_date <= due_date,
                f"{island}: lux meter calibration is not valid on {effective_date.isoformat()}",
                blockers,
            )
        except ValueError:
            blockers.append(f"{island}: lux meter calibration dates must be ISO dates")
        global_serials.append(str(meter.get("serial") or ""))
        geometry = entry.get("capture_geometry", {})
        _require(isinstance(geometry, Mapping), f"{island}: capture_geometry must be an object", blockers)
        for field in GEOMETRY_REQUIRED_FIELDS:
            _require(geometry.get(field) not in (None, ""), f"{island}: geometry {field} missing", blockers)
        for field in (
            "camera_face_distance_cm",
            "camera_height_cm",
            "display_camera_distance_cm",
        ):
            _require(_positive_number(geometry.get(field)), f"{island}: geometry {field} must be positive", blockers)
        angle = geometry.get("display_viewing_angle_deg")
        _require(
            isinstance(angle, (int, float)) and not isinstance(angle, bool) and 0 <= angle <= 90,
            f"{island}: display viewing angle must be in [0, 90] degrees",
            blockers,
        )
        tolerance = geometry.get("camera_yaw_pitch_roll_tolerance_deg")
        _require(
            isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool) and 0 <= tolerance <= 45,
            f"{island}: camera orientation tolerance must be in [0, 45] degrees",
            blockers,
        )
        for field in ("face_framing_target_sha256", "motion_metronome_spec_sha256"):
            _require(_is_sha256(geometry.get(field)), f"{island}: geometry {field} invalid", blockers)

    for label, values in (
        ("hardware serial", global_serials),
        ("operator", global_operators),
        ("subject", global_subjects),
        ("room", global_rooms),
        ("account", global_accounts),
        ("mount", global_mounts),
        ("media store", global_stores),
    ):
        nonempty = [value for value in values if value]
        _require(len(nonempty) == len(values), f"one or more {label} IDs missing", blockers)
        _require(len(set(nonempty)) == len(nonempty), f"{label} crosses islands or is duplicated", blockers)
    return {
        "ready": not blockers,
        "blocker_count": len(blockers),
        "blockers": blockers,
        "counts": {
            "islands": len(islands),
            "capture_units": sum(len(item.get("capture_units", [])) for item in islands),
            "displays": sum(len(item.get("displays", [])) for item in islands),
            "subjects": sum(len(item.get("subject_ids", [])) for item in islands),
            "operators": sum(len(item.get("operators", [])) for item in islands),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-template", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.write_template:
        args.write_template.write_text(json.dumps(generate_inventory_template(), indent=2) + "\n", encoding="utf-8")
        print(args.write_template)
    elif args.audit:
        value = json.loads(args.audit.read_text(encoding="utf-8"))
        print(json.dumps(audit_inventory(value), indent=2))
    else:
        print(json.dumps(audit_inventory(generate_inventory_template()), indent=2))


if __name__ == "__main__":
    main()
