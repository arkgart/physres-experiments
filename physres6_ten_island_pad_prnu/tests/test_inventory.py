import copy
from datetime import date, timedelta

from inventory import audit_inventory, generate_inventory_template


def verified_fixture():
    value = generate_inventory_template()
    value["status"] = "VERIFIED_BEFORE_E"
    today = date(2026, 8, 21)
    for island_index, island in enumerate(value["islands"], start=1):
        island["room_or_bay_description"] = f"isolated bay {island_index}"
        island["exclusive_platform_account_id"] = f"ACCOUNT-{island_index}"
        island["exclusive_mounting_kit_id"] = f"MOUNT-{island_index}"
        island["exclusive_media_store_id"] = f"STORE-{island_index}"
        for operator_index, operator in enumerate(island["operators"], start=1):
            operator["pseudonym"] = f"operator-{island_index}-{operator_index}"
        for unit_index, unit in enumerate(island["capture_units"], start=1):
            unit.update({
                "manufacturer": "CameraCo",
                "model": "ModelA",
                "serial": f"CAM-{island_index}-{unit_index}",
                "camera_module": "rear-wide",
                "firmware": "1.0",
                "os": "OS 1.0",
                "camera_app_and_version": "NativeCam 1.0",
                "native_eis_off_on_verified": True,
                "fixed_ois_policy": "native-fixed",
            })
        for display_index, display in enumerate(island["displays"], start=1):
            display.update({
                "manufacturer": f"DisplayCo{display_index}",
                "model": f"Panel{display_index}",
                "serial": f"DISPLAY-{island_index}-{display_index}",
                "panel_technology": "OLED" if display_index == 1 else "LCD",
                "physical_width_mm": 600,
                "physical_height_mm": 340,
                "native_resolution": "3840x2160",
                "refresh_rate_hz": 60,
                "color_mode": "sRGB",
                "brightness_setting_percent": 50,
                "playback_app_and_version": "Player 1.0",
                "native_resolution_verified": True,
                "frame_interpolation_disabled": True,
                "dynamic_contrast_disabled": True,
                "automatic_brightness_disabled": True,
            })
        island["source_unit"].update({
            "manufacturer": "SourceCo",
            "model": "SourceA",
            "serial": f"SOURCE-{island_index}",
            "capture_policy_sha256": "a" * 64,
        })
        island["lux_meter"].update({
            "manufacturer": "MeterCo",
            "model": "LuxA",
            "serial": f"METER-{island_index}",
            "calibration_certificate_sha256": "b" * 64,
            "calibration_date": today.isoformat(),
            "calibration_due_date": (today + timedelta(days=365)).isoformat(),
        })
        island["capture_geometry"].update({
            "camera_face_distance_cm": 60,
            "camera_height_cm": 140,
            "camera_yaw_pitch_roll_tolerance_deg": 3,
            "display_camera_distance_cm": 90,
            "display_viewing_angle_deg": 0,
            "replay_scaling_letterbox_policy": "native 100% scale, letterbox only",
            "face_framing_target_sha256": "c" * 64,
            "motion_metronome_spec_sha256": "d" * 64,
        })
    return value


def test_template_has_exact_scope_and_fails_closed():
    template = generate_inventory_template()
    result = audit_inventory(template)
    assert result["ready"] is False
    assert result["counts"] == {
        "islands": 10,
        "capture_units": 20,
        "displays": 20,
        "subjects": 50,
        "operators": 20,
    }
    assert result["blocker_count"] > 0


def test_cross_island_duplicate_is_detected():
    template = generate_inventory_template()
    value = copy.deepcopy(template)
    value["islands"][0]["capture_units"][0]["serial"] = "DUPLICATE"
    value["islands"][1]["capture_units"][0]["serial"] = "DUPLICATE"
    result = audit_inventory(value)
    assert any("serial" in blocker for blocker in result["blockers"])


def test_complete_verified_fixture_can_pass():
    result = audit_inventory(verified_fixture(), as_of_date=date(2026, 8, 21))
    assert result["ready"] is True, result["blockers"]


def test_empty_geometry_and_missing_display_controls_fail_closed():
    value = verified_fixture()
    value["islands"][0]["capture_geometry"] = {}
    value["islands"][0]["displays"][0].pop("color_mode")
    result = audit_inventory(value, as_of_date=date(2026, 8, 21))
    assert result["ready"] is False
    assert any("geometry camera_face_distance_cm missing" in item for item in result["blockers"])
    assert any("display color_mode missing" in item for item in result["blockers"])


def test_expired_meter_calibration_fails():
    value = verified_fixture()
    for island in value["islands"]:
        island["lux_meter"]["calibration_date"] = "2000-01-01"
        island["lux_meter"]["calibration_due_date"] = "2001-01-01"
    result = audit_inventory(value, as_of_date=date(2026, 8, 21))
    assert result["ready"] is False
    assert any("calibration is not valid" in item for item in result["blockers"])
