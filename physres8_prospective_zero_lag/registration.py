#!/usr/bin/env python3
"""Frozen RGB-only still/video registration and zero-lag PRNU scoring.

No PRNU values or class labels enter registration.  Four colored fiducials are
detected in a calibration still and a calibration-video frame, and a single
orientation-preserving similarity transform is estimated from still pixels to
video pixels.  The transform is then applied without query-specific search.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


PROTOCOL_VERSION = "PHYSRES8-REGISTRATION-R1"
MARKER_ORDER = ("red_tl", "green_tr", "blue_br", "magenta_bl")
ROI_SIZE = 320
ROI_BORDER = 16
SHIFT_CONTROL = (73, 101)
MIN_MARKER_AREA_FRACTION = 2.5e-4
MAX_MARKER_AREA_FRACTION = 0.08
MAX_FIDUCIAL_RMS_PX = 3.0
MIN_SCALE = 0.10
MAX_SCALE = 1.25
MAX_ABS_ROTATION_DEG = 3.0
MIN_ROI_OVERLAP = 0.95
MAX_REPLICATE_RELATIVE_SCALE_MAD = 0.003
MAX_REPLICATE_ROTATION_MAD_DEG = 0.08
MAX_REPLICATE_TRANSLATION_MAD_PX = 1.5


@dataclass(frozen=True)
class RegistrationDiagnostics:
    protocol_version: str
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    scale: float
    rotation_deg: float
    fiducial_rms_px: float
    determinant: float
    roi_overlap_fraction: float | None
    passed_geometry_gate: bool
    passed_overlap_gate: bool | None


def _as_rgb_array(image: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected RGB image; got shape {array.shape}")
    if array.dtype != np.uint8:
        array = np.uint8(np.clip(array, 0, 255))
    return array


def _marker_masks(image: np.ndarray) -> dict[str, np.ndarray]:
    rgb = image.astype(np.float32) / 255.0
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    saturation = (maximum - minimum) / np.maximum(maximum, 1e-6)
    bright = maximum >= 0.28
    saturated = saturation >= 0.36
    return {
        "red_tl": bright & saturated & (red >= 1.42 * green) & (red >= 1.42 * blue),
        "green_tr": bright & saturated & (green >= 1.32 * red) & (green >= 1.32 * blue),
        "blue_br": bright & saturated & (blue >= 1.38 * red) & (blue >= 1.38 * green),
        "magenta_bl": (
            bright
            & saturated
            & (red >= 1.30 * green)
            & (blue >= 1.30 * green)
            & (np.minimum(red, blue) >= 0.40)
        ),
    }


def _quadrant_mask(height: int, width: int, marker: str) -> np.ndarray:
    yy, xx = np.indices((height, width))
    if marker == "red_tl":
        return (yy < 0.58 * height) & (xx < 0.58 * width)
    if marker == "green_tr":
        return (yy < 0.58 * height) & (xx > 0.42 * width)
    if marker == "blue_br":
        return (yy > 0.42 * height) & (xx > 0.42 * width)
    if marker == "magenta_bl":
        return (yy > 0.42 * height) & (xx < 0.58 * width)
    raise KeyError(marker)


def _largest_valid_component(mask: np.ndarray, marker: str) -> tuple[float, float, int]:
    height, width = mask.shape
    mask = mask & _quadrant_mask(height, width, marker)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5), dtype=bool))
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError(f"No connected component for fiducial {marker}")
    areas = np.bincount(labels.ravel())[1:]
    image_area = height * width
    candidates = [
        index + 1
        for index, area in enumerate(areas)
        if MIN_MARKER_AREA_FRACTION * image_area
        <= area
        <= MAX_MARKER_AREA_FRACTION * image_area
    ]
    if not candidates:
        largest = int(areas.max()) if len(areas) else 0
        raise ValueError(
            f"No size-valid component for {marker}; largest area={largest}, image={width}x{height}"
        )
    selected = max(candidates, key=lambda label: areas[label - 1])
    center_y, center_x = ndimage.center_of_mass(labels == selected)
    return float(center_x), float(center_y), int(areas[selected - 1])


def detect_color_fiducials(image: np.ndarray | Image.Image) -> dict[str, dict[str, float]]:
    """Detect four target markers without feature matching or PRNU evidence."""

    array = _as_rgb_array(image)
    masks = _marker_masks(array)
    detections: dict[str, dict[str, float]] = {}
    for marker in MARKER_ORDER:
        x, y, area = _largest_valid_component(masks[marker], marker)
        detections[marker] = {"x": x, "y": y, "area_px": area}
    return detections


def detections_to_points(detections: dict[str, dict[str, float]]) -> np.ndarray:
    missing = set(MARKER_ORDER) - set(detections)
    if missing:
        raise ValueError(f"Missing fiducials: {sorted(missing)}")
    return np.asarray(
        [[detections[name]["x"], detections[name]["y"]] for name in MARKER_ORDER],
        dtype=np.float64,
    )


def estimate_similarity_transform(
    source_xy: np.ndarray, target_xy: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    """Least-squares orientation-preserving similarity transform, source→target."""

    source = np.asarray(source_xy, dtype=np.float64)
    target = np.asarray(target_xy, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source_xy and target_xy must have equal shape (n,2)")
    if len(source) < 3:
        raise ValueError("At least three correspondences are required")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(2)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1
    rotation = u @ correction @ vt
    source_variance = float(np.mean(np.sum(source_centered**2, axis=1)))
    if source_variance <= np.finfo(float).eps:
        raise ValueError("Degenerate source fiducials")
    scale = float(np.sum(singular * np.diag(correction)) / source_variance)
    linear = scale * rotation
    translation = target_mean - linear @ source_mean
    matrix = np.c_[linear, translation]
    predicted = transform_points(source, matrix)
    rms = float(np.sqrt(np.mean(np.sum((predicted - target) ** 2, axis=1))))
    angle = float(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])))
    details = {
        "scale": scale,
        "rotation_deg": angle,
        "fiducial_rms_px": rms,
        "determinant": float(np.linalg.det(linear)),
    }
    return matrix, details


def transform_points(points_xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    affine = np.asarray(matrix, dtype=np.float64)
    if affine.shape != (2, 3):
        raise ValueError("matrix must have shape (2,3)")
    return points @ affine[:, :2].T + affine[:, 2]


def estimate_rgb_registration(
    still_image: np.ndarray | Image.Image,
    video_frame: np.ndarray | Image.Image,
) -> tuple[np.ndarray, RegistrationDiagnostics, dict[str, Any]]:
    still = _as_rgb_array(still_image)
    video = _as_rgb_array(video_frame)
    source_detections = detect_color_fiducials(still)
    target_detections = detect_color_fiducials(video)
    matrix, details = estimate_similarity_transform(
        detections_to_points(source_detections), detections_to_points(target_detections)
    )
    geometry_passed = bool(
        MIN_SCALE <= details["scale"] <= MAX_SCALE
        and abs(details["rotation_deg"]) <= MAX_ABS_ROTATION_DEG
        and details["fiducial_rms_px"] <= MAX_FIDUCIAL_RMS_PX
        and details["determinant"] > 0
    )
    diagnostics = RegistrationDiagnostics(
        protocol_version=PROTOCOL_VERSION,
        source_width=still.shape[1],
        source_height=still.shape[0],
        target_width=video.shape[1],
        target_height=video.shape[0],
        scale=details["scale"],
        rotation_deg=details["rotation_deg"],
        fiducial_rms_px=details["fiducial_rms_px"],
        determinant=details["determinant"],
        roi_overlap_fraction=None,
        passed_geometry_gate=geometry_passed,
        passed_overlap_gate=None,
    )
    evidence = {
        "still_fiducials": source_detections,
        "video_fiducials": target_detections,
        "matrix_still_to_video": matrix.tolist(),
    }
    return matrix, diagnostics, evidence


def estimate_rgb_registration_replicates(
    still_images: list[np.ndarray | Image.Image],
    video_frames: list[np.ndarray | Image.Image],
) -> tuple[np.ndarray, RegistrationDiagnostics, dict[str, Any]]:
    """Median three Session-A replicate transforms with frozen stability gates.

    Each item is a visible-target still paired with the fixed center frame from
    its calibration video.  Every replicate must pass the ordinary geometry
    gate; no RANSAC, score-based removal, or PRNU-guided choice is allowed.
    """

    if len(still_images) != 3 or len(video_frames) != 3:
        raise ValueError("Exactly three Session-A calibration replicates are required")
    matrices: list[np.ndarray] = []
    diagnostics_list: list[RegistrationDiagnostics] = []
    evidence_list: list[dict[str, Any]] = []
    parameters: list[tuple[float, float, float, float]] = []
    for still, video in zip(still_images, video_frames, strict=True):
        matrix, diagnostics, evidence = estimate_rgb_registration(still, video)
        matrices.append(matrix)
        diagnostics_list.append(diagnostics)
        evidence_list.append(evidence)
        scale = float(math.sqrt(np.linalg.det(matrix[:, :2])))
        angle = float(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
        parameters.append((math.log(scale), angle, float(matrix[0, 2]), float(matrix[1, 2])))
    parameter_array = np.asarray(parameters, dtype=np.float64)
    median = np.median(parameter_array, axis=0)
    mad = np.median(np.abs(parameter_array - median), axis=0)
    scale = float(math.exp(median[0]))
    angle_rad = math.radians(float(median[1]))
    rotation = np.asarray(
        [[math.cos(angle_rad), -math.sin(angle_rad)], [math.sin(angle_rad), math.cos(angle_rad)]],
        dtype=np.float64,
    )
    matrix = np.c_[scale * rotation, np.asarray([[median[2]], [median[3]]])]
    squared_errors: list[float] = []
    for evidence in evidence_list:
        source_points = detections_to_points(evidence["still_fiducials"])
        target_points = detections_to_points(evidence["video_fiducials"])
        error = transform_points(source_points, matrix) - target_points
        squared_errors.extend(np.sum(error**2, axis=1).tolist())
    rms = float(np.sqrt(np.mean(squared_errors)))
    relative_scale_mad = float(math.expm1(mad[0]))
    stability_passed = bool(
        relative_scale_mad <= MAX_REPLICATE_RELATIVE_SCALE_MAD
        and mad[1] <= MAX_REPLICATE_ROTATION_MAD_DEG
        and max(mad[2], mad[3]) <= MAX_REPLICATE_TRANSLATION_MAD_PX
    )
    first = diagnostics_list[0]
    geometry_passed = bool(
        all(item.passed_geometry_gate for item in diagnostics_list)
        and stability_passed
        and MIN_SCALE <= scale <= MAX_SCALE
        and abs(median[1]) <= MAX_ABS_ROTATION_DEG
        and rms <= MAX_FIDUCIAL_RMS_PX
        and np.linalg.det(matrix[:, :2]) > 0
    )
    diagnostics = RegistrationDiagnostics(
        protocol_version=PROTOCOL_VERSION,
        source_width=first.source_width,
        source_height=first.source_height,
        target_width=first.target_width,
        target_height=first.target_height,
        scale=scale,
        rotation_deg=float(median[1]),
        fiducial_rms_px=rms,
        determinant=float(np.linalg.det(matrix[:, :2])),
        roi_overlap_fraction=None,
        passed_geometry_gate=geometry_passed,
        passed_overlap_gate=None,
    )
    evidence = {
        "replicates": evidence_list,
        "replicate_matrices": [item.tolist() for item in matrices],
        "median_matrix_still_to_video": matrix.tolist(),
        "stability": {
            "relative_scale_mad": relative_scale_mad,
            "rotation_mad_deg": float(mad[1]),
            "translation_x_mad_px": float(mad[2]),
            "translation_y_mad_px": float(mad[3]),
            "passed": stability_passed,
        },
    }
    return matrix, diagnostics, evidence


def warp_source_to_target(
    source: np.ndarray,
    matrix_source_to_target: np.ndarray,
    target_shape: tuple[int, int],
    *,
    order: int = 1,
) -> np.ndarray:
    """Warp a 2-D source array onto a target grid using inverse sampling."""

    source_array = np.asarray(source, dtype=np.float64)
    if source_array.ndim != 2:
        raise ValueError("source must be 2-D")
    matrix = np.asarray(matrix_source_to_target, dtype=np.float64)
    if matrix.shape != (2, 3):
        raise ValueError("matrix_source_to_target must have shape (2,3)")
    target_height, target_width = map(int, target_shape)
    yy, xx = np.indices((target_height, target_width), dtype=np.float64)
    target_xy = np.stack([xx.ravel(), yy.ravel()])
    inverse = np.linalg.inv(matrix[:, :2])
    source_xy = inverse @ (target_xy - matrix[:, 2:3])
    sampled = ndimage.map_coordinates(
        source_array,
        [source_xy[1], source_xy[0]],
        order=order,
        mode="constant",
        cval=np.nan,
        prefilter=order > 1,
    )
    return sampled.reshape(target_height, target_width)


def central_roi_slices(shape: tuple[int, int], size: int = ROI_SIZE) -> tuple[slice, slice]:
    height, width = map(int, shape)
    if min(height, width) < size:
        raise ValueError(f"Grid {width}x{height} is smaller than ROI {size}")
    y0 = (height - size) // 2
    x0 = (width - size) // 2
    return slice(y0, y0 + size), slice(x0, x0 + size)


def registered_fingerprint_rois(
    still_fingerprint: np.ndarray,
    video_fingerprint: np.ndarray,
    matrix_still_to_video: np.ndarray,
    *,
    roi_size: int = ROI_SIZE,
    border: int = ROI_BORDER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    video = np.asarray(video_fingerprint, dtype=np.float64)
    if video.ndim != 2:
        raise ValueError("video_fingerprint must be 2-D")
    registered = warp_source_to_target(
        still_fingerprint, matrix_still_to_video, video.shape, order=1
    )
    ys, xs = central_roi_slices(video.shape, roi_size)
    registered_roi = registered[ys, xs]
    video_roi = video[ys, xs]
    if border:
        if 2 * border >= roi_size:
            raise ValueError("border removes the complete ROI")
        registered_roi = registered_roi[border:-border, border:-border]
        video_roi = video_roi[border:-border, border:-border]
    valid = np.isfinite(registered_roi) & np.isfinite(video_roi)
    overlap = float(valid.mean())
    return registered_roi, video_roi, valid, overlap


def sample_source_on_central_target_roi(
    source: np.ndarray,
    matrix_source_to_target: np.ndarray,
    target_shape: tuple[int, int],
    *,
    roi_size: int = ROI_SIZE,
    border: int = ROI_BORDER,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Inverse-sample a source fingerprint only at the fixed native target ROI."""

    source_array = np.asarray(source, dtype=np.float64)
    if source_array.ndim != 2:
        raise ValueError("source must be 2-D")
    matrix = np.asarray(matrix_source_to_target, dtype=np.float64)
    if matrix.shape != (2, 3):
        raise ValueError("matrix_source_to_target must have shape (2,3)")
    ys, xs = central_roi_slices(target_shape, roi_size)
    target_y, target_x = np.indices((roi_size, roi_size), dtype=np.float64)
    target_x += int(xs.start)
    target_y += int(ys.start)
    inverse = np.linalg.inv(matrix[:, :2])
    target_xy = np.stack([target_x.ravel(), target_y.ravel()])
    source_xy = inverse @ (target_xy - matrix[:, 2:3])
    sampled = ndimage.map_coordinates(
        source_array,
        [source_xy[1], source_xy[0]],
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    ).reshape(roi_size, roi_size)
    if border:
        sampled = sampled[border:-border, border:-border]
    valid = np.isfinite(sampled)
    return sampled, valid, float(valid.mean())


def zero_lag_ncc(
    first: np.ndarray, second: np.ndarray, valid: np.ndarray | None = None
) -> float:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("NCC arrays must be equal-size 2-D arrays")
    mask = np.isfinite(a) & np.isfinite(b)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    if int(mask.sum()) < 1024:
        return float("nan")
    av = a[mask]
    bv = b[mask]
    av = av - av.mean()
    bv = bv - bv.mean()
    denominator = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / max(denominator, 1e-20))


def equal_support_shift_control(
    reference: np.ndarray,
    probe: np.ndarray,
    *,
    shift: tuple[int, int] = SHIFT_CONTROL,
) -> tuple[float, float]:
    """Return zero-lag and nonwrapping shift NCC on identical support sizes."""

    ref = np.asarray(reference, dtype=np.float64)
    qry = np.asarray(probe, dtype=np.float64)
    if ref.shape != qry.shape or ref.ndim != 2:
        raise ValueError("reference and probe must have equal 2-D shapes")
    dy, dx = map(int, shift)
    if dy <= 0 or dx <= 0 or dy >= ref.shape[0] or dx >= ref.shape[1]:
        raise ValueError("shift must be positive and smaller than both dimensions")
    ref_support = ref[: ref.shape[0] - dy, : ref.shape[1] - dx]
    aligned_support = qry[: qry.shape[0] - dy, : qry.shape[1] - dx]
    shifted_support = qry[dy:, dx:]
    return (
        zero_lag_ncc(ref_support, aligned_support),
        zero_lag_ncc(ref_support, shifted_support),
    )


def score_registered_zero_lag(
    still_fingerprint: np.ndarray,
    video_fingerprint: np.ndarray,
    matrix_still_to_video: np.ndarray,
    diagnostics: RegistrationDiagnostics,
) -> dict[str, Any]:
    reference, probe, valid, overlap = registered_fingerprint_rois(
        still_fingerprint, video_fingerprint, matrix_still_to_video
    )
    overlap_passed = overlap >= MIN_ROI_OVERLAP
    updated = RegistrationDiagnostics(
        **{
            **asdict(diagnostics),
            "roi_overlap_fraction": overlap,
            "passed_overlap_gate": overlap_passed,
        }
    )
    if not updated.passed_geometry_gate or not overlap_passed:
        return {
            "score_status": "REGISTRATION_GATE_FAILED",
            "registered_zero_lag_ncc": float("nan"),
            "equal_support_zero_lag_ncc": float("nan"),
            "fixed_nonwrapping_shift_ncc": float("nan"),
            "diagnostics": asdict(updated),
        }
    primary = zero_lag_ncc(reference, probe, valid)
    aligned_support, shifted = equal_support_shift_control(reference, probe)
    return {
        "score_status": "PASS",
        "registered_zero_lag_ncc": primary,
        "equal_support_zero_lag_ncc": aligned_support,
        "fixed_nonwrapping_shift_ncc": shifted,
        "diagnostics": asdict(updated),
    }


def fisher_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0 or not np.all(np.isfinite(array)):
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(np.clip(array, -0.999999, 0.999999)))))


def score_registered_frame_sequence(
    still_fingerprint: np.ndarray,
    video_residuals: np.ndarray,
    matrix_still_to_video: np.ndarray,
    diagnostics: RegistrationDiagnostics,
    *,
    video_native_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Score all 16 frozen video times without frame selection or alignment search."""

    residuals = np.asarray(video_residuals)
    if residuals.ndim != 3 or residuals.shape[0] != 16:
        raise ValueError("video_residuals must have shape (16,height,width)")
    if video_native_shape is None:
        # Construct the registered gallery ROI once.  A zero-valued probe is
        # used only to establish target geometry/finite support, never to fit T.
        dummy = np.zeros(residuals.shape[1:], dtype=np.float64)
        reference, _, valid, overlap = registered_fingerprint_rois(
            still_fingerprint, dummy, matrix_still_to_video
        )
        ys, xs = central_roi_slices(residuals.shape[1:], ROI_SIZE)
        probe_rois = residuals[:, ys, xs]
    else:
        if residuals.shape[1:] != (ROI_SIZE, ROI_SIZE):
            raise ValueError("Cropped residual sequences must be exactly ROI_SIZE square")
        reference, valid, overlap = sample_source_on_central_target_roi(
            still_fingerprint, matrix_still_to_video, video_native_shape
        )
        probe_rois = residuals
    updated = RegistrationDiagnostics(
        **{
            **asdict(diagnostics),
            "roi_overlap_fraction": overlap,
            "passed_overlap_gate": overlap >= MIN_ROI_OVERLAP,
        }
    )
    if not updated.passed_geometry_gate or not updated.passed_overlap_gate:
        return {
            "score_status": "REGISTRATION_GATE_FAILED",
            "registered_zero_lag_ncc": float("nan"),
            "fixed_nonwrapping_shift_ncc": float("nan"),
            "per_frame_registered_ncc": [],
            "per_frame_shift_ncc": [],
            "diagnostics": asdict(updated),
        }
    if ROI_BORDER:
        # The direct native-ROI sampler already removed the reference border.
        probe_rois = probe_rois[:, ROI_BORDER:-ROI_BORDER, ROI_BORDER:-ROI_BORDER]
    if not np.all(valid) or not np.all(np.isfinite(probe_rois)):
        return {
            "score_status": "NONFINITE_FIXED_ROI",
            "registered_zero_lag_ncc": float("nan"),
            "fixed_nonwrapping_shift_ncc": float("nan"),
            "per_frame_registered_ncc": [],
            "per_frame_shift_ncc": [],
            "diagnostics": asdict(updated),
        }
    aligned_values: list[float] = []
    shift_values: list[float] = []
    for probe in probe_rois:
        aligned, shifted = equal_support_shift_control(reference, probe)
        aligned_values.append(aligned)
        shift_values.append(shifted)
    return {
        "score_status": "PASS",
        "registered_zero_lag_ncc": fisher_mean(aligned_values),
        "fixed_nonwrapping_shift_ncc": fisher_mean(shift_values),
        "per_frame_registered_ncc": aligned_values,
        "per_frame_shift_ncc": shift_values,
        "frames_scored": 16,
        "diagnostics": asdict(updated),
    }


def score_unregistered_frame_sequence(
    still_fingerprint: np.ndarray,
    video_residuals: np.ndarray,
) -> dict[str, Any]:
    """Frozen center-crop control: identical scorer with no still/video transform."""

    still = np.asarray(still_fingerprint, dtype=np.float64)
    residuals = np.asarray(video_residuals, dtype=np.float64)
    if still.ndim != 2 or residuals.ndim != 3 or residuals.shape[0] != 16:
        raise ValueError("Expected a 2-D still fingerprint and 16 video residuals")
    ys_still, xs_still = central_roi_slices(still.shape, ROI_SIZE)
    ys_video, xs_video = central_roi_slices(residuals.shape[1:], ROI_SIZE)
    reference = still[ys_still, xs_still]
    probes = residuals[:, ys_video, xs_video]
    if ROI_BORDER:
        reference = reference[ROI_BORDER:-ROI_BORDER, ROI_BORDER:-ROI_BORDER]
        probes = probes[:, ROI_BORDER:-ROI_BORDER, ROI_BORDER:-ROI_BORDER]
    values = [equal_support_shift_control(reference, probe)[0] for probe in probes]
    return {
        "score_status": "PASS" if np.all(np.isfinite(values)) else "NONFINITE_FIXED_ROI",
        "unregistered_zero_lag_ncc": fisher_mean(values),
        "per_frame_unregistered_ncc": values,
        "frames_scored": 16,
    }


def make_synthetic_target(width: int = 1200, height: int = 900) -> np.ndarray:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    radius = int(min(width, height) * 0.07)
    centers = {
        "red_tl": (int(0.15 * width), int(0.15 * height)),
        "green_tr": (int(0.85 * width), int(0.15 * height)),
        "blue_br": (int(0.85 * width), int(0.85 * height)),
        "magenta_bl": (int(0.15 * width), int(0.85 * height)),
    }
    colors = {
        "red_tl": (235, 35, 35),
        "green_tr": (20, 190, 45),
        "blue_br": (35, 65, 235),
        "magenta_bl": (220, 30, 210),
    }
    for name, (cx, cy) in centers.items():
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=colors[name])
    for row in range(6):
        for column in range(8):
            if (row + column) % 2 == 0:
                x0 = int((0.30 + column * 0.05) * width)
                y0 = int((0.32 + row * 0.06) * height)
                draw.rectangle(
                    (x0, y0, x0 + int(0.05 * width), y0 + int(0.06 * height)),
                    fill=(35, 35, 35),
                )
    return np.asarray(image, dtype=np.uint8)


def synthetic_self_test(seed: int = 20260825) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    still_target = make_synthetic_target(960, 720)
    angle = math.radians(1.2)
    scale = 0.72
    rotation = np.asarray(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    true_matrix = np.c_[scale * rotation, np.asarray([[-20.0], [-7.0]])]
    # Warp each color channel, filling outside support with white.
    channels = [
        warp_source_to_target(still_target[..., channel], true_matrix, (500, 640))
        for channel in range(3)
    ]
    video_target = np.stack(channels, axis=2)
    video_target = np.where(np.isfinite(video_target), video_target, 255.0)
    video_target += rng.normal(0, 1.2, video_target.shape)
    video_target = np.uint8(np.clip(video_target, 0, 255))
    estimated, diagnostics, _ = estimate_rgb_registration(still_target, video_target)

    replicate_stills = [still_target.copy() for _ in range(3)]
    replicate_videos = [video_target.copy() for _ in range(3)]
    replicated_matrix, replicated_diagnostics, replicated_evidence = estimate_rgb_registration_replicates(
        replicate_stills, replicate_videos
    )

    base = rng.normal(0, 1, (720, 960))
    base = base - ndimage.gaussian_filter(base, 1.2)
    video_fingerprint = warp_source_to_target(base, true_matrix, (500, 640))
    video_fingerprint = np.nan_to_num(video_fingerprint) + rng.normal(
        0, 0.45, (500, 640)
    )
    score = score_registered_zero_lag(base, video_fingerprint, estimated, diagnostics)
    sequence = np.stack(
        [
            warp_source_to_target(base, true_matrix, (500, 640))
            + rng.normal(0, 0.55, (500, 640))
            for _ in range(16)
        ]
    )
    sequence = np.nan_to_num(sequence)
    sequence_score = score_registered_frame_sequence(base, sequence, estimated, diagnostics)
    unregistered_sequence_score = score_unregistered_frame_sequence(base, sequence)
    ys_still, xs_still = central_roi_slices(base.shape, ROI_SIZE - 2 * ROI_BORDER)
    ys_video, xs_video = central_roi_slices(video_fingerprint.shape, ROI_SIZE - 2 * ROI_BORDER)
    unregistered = zero_lag_ncc(base[ys_still, xs_still], video_fingerprint[ys_video, xs_video])
    if score["score_status"] != "PASS":
        raise AssertionError(score)
    if score["registered_zero_lag_ncc"] <= 0.50:
        raise AssertionError("Synthetic registered score is unexpectedly weak")
    if score["registered_zero_lag_ncc"] <= unregistered + 0.35:
        raise AssertionError("Registration did not materially improve synthetic NCC")
    if abs(score["fixed_nonwrapping_shift_ncc"]) >= 0.10:
        raise AssertionError("Synthetic shift control is unexpectedly correlated")
    if sequence_score["score_status"] != "PASS" or sequence_score["registered_zero_lag_ncc"] <= 0.50:
        raise AssertionError("Synthetic 16-frame scoring self-test failed")
    matrix_error = float(np.max(np.abs(estimated - true_matrix)))
    if matrix_error >= 0.8:
        raise AssertionError(f"Estimated transform error too large: {matrix_error}")
    missing_marker_rejected = False
    missing = still_target.copy()
    missing[: int(0.30 * missing.shape[0]), : int(0.30 * missing.shape[1])] = 255
    try:
        detect_color_fiducials(missing)
    except ValueError:
        missing_marker_rejected = True
    if not missing_marker_rejected:
        raise AssertionError("Missing-marker negative control was not rejected")
    replicate_error = float(np.max(np.abs(replicated_matrix - true_matrix)))
    if not replicated_diagnostics.passed_geometry_gate or replicate_error >= 0.8:
        raise AssertionError("Replicate registration self-test failed")
    return {
        "status": "PASS",
        "protocol_version": PROTOCOL_VERSION,
        "true_matrix": true_matrix.tolist(),
        "estimated_matrix": estimated.tolist(),
        "max_abs_matrix_error": matrix_error,
        "replicate_max_abs_matrix_error": replicate_error,
        "missing_marker_rejected": missing_marker_rejected,
        "replicate_stability": replicated_evidence["stability"],
        "registered_zero_lag_ncc": score["registered_zero_lag_ncc"],
        "registered_16_frame_fisher_mean_ncc": sequence_score["registered_zero_lag_ncc"],
        "shift_16_frame_fisher_mean_ncc": sequence_score["fixed_nonwrapping_shift_ncc"],
        "unregistered_16_frame_fisher_mean_ncc": unregistered_sequence_score["unregistered_zero_lag_ncc"],
        "unregistered_center_crop_ncc": unregistered,
        "fixed_nonwrapping_shift_ncc": score["fixed_nonwrapping_shift_ncc"],
        "diagnostics": score["diagnostics"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    if not args.self_test:
        parser.error("Only --self-test is available until physical manifests are populated")
    result = synthetic_self_test()
    encoded = json.dumps(result, indent=2, sort_keys=True)
    print(encoded)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
