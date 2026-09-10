#!/usr/bin/env python3
"""Native-resolution PRNU device-continuity feasibility experiment.

This is an exploratory, leakage-aware diagnostic over the 30 paired
UniqueData genuine/replay videos already present under ``physres2_real_pad``.
The single 176x144 live source is excluded by the predeclared 320x320 native
crop requirement, leaving 29 source groups.

Protocol
--------
* 12 native-resolution center-crop frames from the first 30% of each genuine
  video estimate an enrollment fingerprint.
* 12 frames from the final 30% of the genuine video form the bona-fide probe.
* 12 frames from the final 30% of the paired replay form the attack probe.
* The middle 40% of the genuine video is an explicit temporal guard region.
* No frame is resized.  The default crop is exactly 320x320 pixels.
* Residual extraction is the vendored Politecnico di Milano/Binghamton-style
  db4 wavelet implementation used by the prior PHYSRES pilot (MIT license).
* Constrained PCE is reported with a deterministic large spatial-shift null.
* Five source-group outer folds use a separate development fold for threshold
  selection.  Frames are never treated as independent evaluation samples.
* Temporal-transfer features are compared with a deterministic shuffled-order
  control using the same aggregate evidence and model protocol.

Security boundary
-----------------
This can test same-video, same-session device continuity.  It cannot establish
session-disjoint camera authentication, and camera identity alone does not
prove that a live person is present.  A trusted camera can honestly record a
screen replay.  Results must therefore be described as feasibility evidence,
not deployment validation or cryptographic provenance.

Examples
--------
    python3 video_continuity.py --self-test
    python3 video_continuity.py --dry-run
    python3 video_continuity.py

All caches and outputs are written below this project's ``artifacts`` folder;
the earlier PHYSRES experiments are read-only inputs and dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 20260813
DEFAULT_FRAMES = 12
DEFAULT_CROP = 320
DEFAULT_FOLDS = 5
SHUFFLE_ENSEMBLE_REPLICATES = 64
EARLY_SEGMENT = (0.0, 0.30)
LATE_SEGMENT = (0.70, 1.0)
MAX_PCE_SHIFT = 16
NULL_SHIFT = (73, 101)
DURATION_FALLBACKS: list[dict[str, Any]] = []
DURATION_FALLBACK_COLUMNS = (
    "source_id",
    "path",
    "container_duration",
    "measured_video_duration",
    "measured_video_frames",
    "initial_decoded_frames",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_ROOT = Path("/Users/rick/Downloads/physres2_real_pad")
DEFAULT_PRNU_VENDOR = Path("/Users/rick/Downloads/physres1_pilot/vendor/prnu-python")
DEFAULT_PYTHON_VENDOR = Path("/Users/rick/Downloads/physres1_pilot/vendor/python")
DEFAULT_MEDIA_VENDOR = DEFAULT_SOURCE_ROOT / "vendor"
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "video_continuity"


def _prepend_import_path(path: Path) -> None:
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)


_prepend_import_path(DEFAULT_PYTHON_VENDOR)
_prepend_import_path(DEFAULT_PRNU_VENDOR)
_prepend_import_path(DEFAULT_MEDIA_VENDOR)

try:
    import imageio_ffmpeg
    import prnu
except ImportError as exc:  # pragma: no cover - exercised by environment failure
    raise RuntimeError(
        "Required vendored runtimes were not found. Expected PyWavelets and "
        f"prnu-python below {DEFAULT_PYTHON_VENDOR.parent}, and imageio-ffmpeg "
        f"below {DEFAULT_MEDIA_VENDOR}."
    ) from exc

from temporal_transfer import FEATURE_NAMES as TEMPORAL_FEATURE_NAMES
from temporal_transfer import feature_vector as temporal_feature_vector


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    width: int
    height: int
    fps: float
    codec: str


@dataclass(frozen=True)
class PairRecord:
    source_id: str
    source_key: str
    fold: int
    recorder_component: str
    recorder_component_size: int
    live_worker_id: str
    live_device_model: str
    replay_worker_id: str
    replay_recorder_model: str
    replay_playback_model: str
    live_path: str
    replay_path: str
    live_duration: float
    replay_duration: float
    live_width: int
    live_height: int
    replay_width: int
    replay_height: int
    live_fps: float
    replay_fps: float
    live_codec: str
    replay_codec: str
    eligible: bool
    exclusion_reason: str


@dataclass(frozen=True)
class RunConfig:
    source_root: str
    artifact_root: str
    frames_per_segment: int = DEFAULT_FRAMES
    crop_size: int = DEFAULT_CROP
    folds: int = DEFAULT_FOLDS
    seed: int = SEED
    early_start: float = EARLY_SEGMENT[0]
    early_end: float = EARLY_SEGMENT[1]
    late_start: float = LATE_SEGMENT[0]
    late_end: float = LATE_SEGMENT[1]
    wavelet: str = "db4"
    wavelet_levels: int = 4
    wavelet_sigma: float = 5.0
    max_pce_shift: int = MAX_PCE_SHIFT
    null_shift_y: int = NULL_SHIFT[0]
    null_shift_x: int = NULL_SHIFT[1]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _ffmpeg_executable() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_video(path: Path) -> VideoInfo:
    process = subprocess.run(
        [_ffmpeg_executable(), "-hide_banner", "-i", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    text = process.stderr
    duration_match = re.search(r"Duration: (\d+):(\d+):([0-9.]+)", text)
    video_match = re.search(
        r"Video:.*?(\d{2,5})x(\d{2,5}).*?([0-9.]+) fps", text
    )
    codec_match = re.search(r"Video:\s*([^,\s]+)", text)
    if duration_match is None or video_match is None:
        raise RuntimeError(f"Unable to probe {path}:\n{text[:1200]}")
    duration = (
        int(duration_match.group(1)) * 3600
        + int(duration_match.group(2)) * 60
        + float(duration_match.group(3))
    )
    return VideoInfo(
        duration=duration,
        width=int(video_match.group(1)),
        height=int(video_match.group(2)),
        fps=float(video_match.group(3)),
        codec=codec_match.group(1) if codec_match else "unknown",
    )


def _read_semicolon(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", dtype=str).fillna("")


def _identity_value(value: object) -> str:
    """Normalize an acquisition identity without fuzzy model matching."""

    return re.sub(r"\s+", " ", str(value).strip().casefold())


def _connected_recorder_components(
    source_keys: list[str],
    live_row_by_source: dict[str, pd.Series],
    replay_row_by_source: dict[str, pd.Series],
) -> dict[str, tuple[str, ...]]:
    """Connect sources sharing a worker or declared acquisition device.

    A fold must contain an entire connected component.  This prevents the
    repeated replay recorder in UniqueData from contributing a recorder trace
    to both model fitting and held-out evaluation.  Exact normalized metadata
    values are used; no inferred or fuzzy identities are introduced.
    """

    parent = {source_key: source_key for source_key in source_keys}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(first: str, second: str) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[max(root_first, root_second)] = min(root_first, root_second)

    first_source_for_identity: dict[tuple[str, str], str] = {}
    for source_key in sorted(source_keys):
        live_row = live_row_by_source[source_key]
        replay_row = replay_row_by_source[source_key]
        identities = (
            ("live_worker", _identity_value(live_row["worker_id"])),
            ("live_device_model", _identity_value(live_row["phone"])),
            ("replay_worker", _identity_value(replay_row["worker_id"])),
            ("replay_recorder_model", _identity_value(replay_row["phone"])),
            (
                "replay_playback_model",
                _identity_value(replay_row["phone_video_playback"]),
            ),
        )
        for identity_type, identity in identities:
            if not identity:
                continue
            token = (identity_type, identity)
            previous = first_source_for_identity.setdefault(token, source_key)
            union(source_key, previous)

    members_by_root: dict[str, list[str]] = {}
    for source_key in source_keys:
        members_by_root.setdefault(find(source_key), []).append(source_key)
    component_by_source: dict[str, tuple[str, ...]] = {}
    for members in members_by_root.values():
        component = tuple(sorted(members))
        for source_key in component:
            component_by_source[source_key] = component
    return component_by_source


def _balanced_component_folds(
    components: Iterable[tuple[str, ...]], *, folds: int, seed: int
) -> dict[str, int]:
    """Assign intact identity components to deterministically balanced folds."""

    unique_components = sorted(set(components))
    if len(unique_components) < folds:
        raise ValueError("Fewer recorder components than requested folds")
    ordered = sorted(
        unique_components,
        key=lambda component: (
            -len(component),
            stable_seed(seed, "component-order", *component),
        ),
    )
    fold_load = [0] * folds
    assignment: dict[str, int] = {}
    for component in ordered:
        minimum_load = min(fold_load)
        candidates = [
            fold for fold, load in enumerate(fold_load) if load == minimum_load
        ]
        selected_fold = min(
            candidates,
            key=lambda fold: stable_seed(seed, "fold-tie", *component, fold),
        )
        for source_key in component:
            assignment[source_key] = selected_fold
        fold_load[selected_fold] += len(component)
    return assignment


def build_pair_manifest(
    source_root: Path,
    *,
    crop_size: int = DEFAULT_CROP,
    folds: int = DEFAULT_FOLDS,
    seed: int = SEED,
) -> list[PairRecord]:
    """Build the paired-video manifest without importing prior experiment code."""

    data_root = source_root / "data"
    live_meta = _read_semicolon(data_root / "live_metadata.csv")
    replay_meta = _read_semicolon(data_root / "replay_metadata.csv")
    live_files = {
        path.parent.name: path
        for path in sorted((data_root / "live").glob("*/*video*"))
    }
    replay_files = {
        path.parent.name: path
        for path in sorted((data_root / "replay").glob("*/*video*"))
    }
    live_row_by_source = {
        Path(row["video_link"]).parts[0]: row for _, row in live_meta.iterrows()
    }
    replay_row_by_key = {
        Path(row["link"]).parts[0]: row for _, row in replay_meta.iterrows()
    }
    replay_key_by_source: dict[str, str] = {}
    replay_row_by_source: dict[str, pd.Series] = {}
    for replay_key, row in replay_row_by_key.items():
        source_key = str(row["live_video_id"])
        if source_key in replay_key_by_source:
            raise AssertionError(f"Duplicate replay pairing for {source_key}")
        replay_key_by_source[source_key] = replay_key
        replay_row_by_source[source_key] = row

    expected_sources = {Path(value).parts[0] for value in live_meta["video_link"]}
    if set(live_files) != expected_sources:
        raise AssertionError("Live metadata and extracted live-video folders disagree")
    if set(replay_files) != set(replay_row_by_key):
        raise AssertionError("Replay metadata and extracted replay-video folders disagree")

    probed: list[tuple[str, Path, Path, VideoInfo, VideoInfo, bool, str]] = []
    for source_key in sorted(expected_sources):
        if source_key not in replay_key_by_source:
            raise AssertionError(f"No paired replay for live source {source_key}")
        live_path = live_files[source_key]
        replay_path = replay_files[replay_key_by_source[source_key]]
        live_info = probe_video(live_path)
        replay_info = probe_video(replay_path)
        eligible = min(
            live_info.width,
            live_info.height,
            replay_info.width,
            replay_info.height,
        ) >= crop_size
        reason = "" if eligible else f"one or more dimensions below {crop_size}"
        probed.append(
            (
                source_key,
                live_path,
                replay_path,
                live_info,
                replay_info,
                eligible,
                reason,
            )
        )

    eligible_source_keys = sorted(
        source_key for source_key, *_, ok, __ in probed if ok
    )
    component_by_source = _connected_recorder_components(
        eligible_source_keys, live_row_by_source, replay_row_by_source
    )
    source_key_fold_map = _balanced_component_folds(
        component_by_source.values(), folds=folds, seed=seed
    )
    fold_map = {
        f"U_{source_key}": fold for source_key, fold in source_key_fold_map.items()
    }

    records: list[PairRecord] = []
    for source_key, live_path, replay_path, live, replay, eligible, reason in probed:
        source_id = f"U_{source_key}"
        live_row = live_row_by_source[source_key]
        replay_row = replay_row_by_source[source_key]
        component = component_by_source.get(source_key, (source_key,))
        component_name = "RC_" + hashlib.sha256(
            "|".join(component).encode("utf-8")
        ).hexdigest()[:12]
        records.append(
            PairRecord(
                source_id=source_id,
                source_key=source_key,
                fold=fold_map[source_id] if eligible else -1,
                recorder_component=component_name,
                recorder_component_size=len(component),
                live_worker_id=str(live_row["worker_id"]).strip(),
                live_device_model=str(live_row["phone"]).strip(),
                replay_worker_id=str(replay_row["worker_id"]).strip(),
                replay_recorder_model=str(replay_row["phone"]).strip(),
                replay_playback_model=str(
                    replay_row["phone_video_playback"]
                ).strip(),
                live_path=str(live_path),
                replay_path=str(replay_path),
                live_duration=live.duration,
                replay_duration=replay.duration,
                live_width=live.width,
                live_height=live.height,
                replay_width=replay.width,
                replay_height=replay.height,
                live_fps=live.fps,
                replay_fps=replay.fps,
                live_codec=live.codec,
                replay_codec=replay.codec,
                eligible=eligible,
                exclusion_reason=reason,
            )
        )

    if crop_size == DEFAULT_CROP and len(records) == 30:
        eligible_count = sum(record.eligible for record in records)
        if eligible_count != 29:
            raise AssertionError(
                f"Expected 29 of 30 sources at 320x320; observed {eligible_count}"
            )
    eligible_records = [record for record in records if record.eligible]
    if any(
        group["fold"].nunique() != 1
        for _, group in manifest_frame(eligible_records).groupby("recorder_component")
    ):
        raise AssertionError("A recorder-identity component crosses folds")
    return records


def manifest_frame(records: Iterable[PairRecord]) -> pd.DataFrame:
    return pd.DataFrame([asdict(record) for record in records])


def decode_native_segment(
    path: Path,
    info: VideoInfo,
    segment: tuple[float, float],
    *,
    frames: int,
    crop_size: int,
    _allow_duration_fallback: bool = True,
) -> np.ndarray:
    """Decode exactly ``frames`` native-grid center crops; no resize filter."""

    start_fraction, end_fraction = segment
    if not 0.0 <= start_fraction < end_fraction <= 1.0:
        raise ValueError("segment fractions must satisfy 0 <= start < end <= 1")
    if min(info.width, info.height) < crop_size:
        raise ValueError(f"{path} is too small for a {crop_size}x{crop_size} crop")
    start = info.duration * start_fraction
    span = max(info.duration * (end_fraction - start_fraction), 0.1)
    sample_fps = frames / span
    filter_graph = (
        f"fps={sample_fps:.12f},"
        f"crop={crop_size}:{crop_size}:(iw-{crop_size})/2:(ih-{crop_size})/2"
    )
    command = [
        _ffmpeg_executable(),
        "-v",
        "error",
        "-threads",
        "1",
        "-ss",
        f"{start:.8f}",
        "-i",
        str(path),
        "-t",
        f"{span:.8f}",
        "-vf",
        filter_graph,
        "-frames:v",
        str(frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    process = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    frame_bytes = crop_size * crop_size * 3
    count = len(process.stdout) // frame_bytes
    if count != frames and _allow_duration_fallback:
        # Some MP4 containers advertise the audio/container duration rather
        # than the shorter decodable video stream.  Count the video once only
        # on this exceptional path, then repeat the same fractional sampling
        # protocol against the measured stream duration.
        measured_frames, measured_seconds = imageio_ffmpeg.count_frames_and_secs(path)
        if measured_seconds > 0 and measured_frames >= frames:
            DURATION_FALLBACKS.append(
                {
                    "path": str(path),
                    "container_duration": float(info.duration),
                    "measured_video_duration": float(measured_seconds),
                    "measured_video_frames": int(measured_frames),
                    "initial_decoded_frames": int(count),
                }
            )
            print(
                f"duration fallback {path.name}: {info.duration:.3f}s -> "
                f"{measured_seconds:.3f}s",
                flush=True,
            )
            measured_info = VideoInfo(
                duration=float(measured_seconds),
                width=info.width,
                height=info.height,
                fps=float(measured_frames / measured_seconds),
                codec=info.codec,
            )
            return decode_native_segment(
                path,
                measured_info,
                segment,
                frames=frames,
                crop_size=crop_size,
                _allow_duration_fallback=False,
            )
    if count != frames:
        error = process.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Expected {frames} decoded frames from {path}, got {count}. {error[:500]}"
        )
    return np.frombuffer(process.stdout, dtype=np.uint8).reshape(
        frames, crop_size, crop_size, 3
    ).copy()


def _postprocess_residual(raw_residual: np.ndarray) -> np.ndarray:
    gray = prnu.rgb2gray(raw_residual)
    gray = prnu.zero_mean_total(gray.copy())
    sigma = float(gray.std(ddof=1))
    if sigma <= np.finfo(np.float32).eps:
        return np.zeros_like(gray, dtype=np.float32)
    return prnu.wiener_dft(gray, sigma).astype(np.float32)


def extract_standard_prnu(
    frames: np.ndarray,
    *,
    levels: int = 4,
    sigma: float = 5.0,
    keep_residuals: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Replicate vendored ``extract_multiple_aligned`` in one residual pass.

    The implementation uses the vendor's db4 wavelet decomposition, adaptive
    coefficient Wiener filter, intensity/saturation weighting, zero-mean-total
    suppression, and Fourier-domain Wiener cleanup.  Keeping the single-frame
    residuals lets the same extraction support ordered temporal evidence
    without performing wavelet decomposition twice.
    """

    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("frames must have shape (n,h,w,3) and dtype uint8")
    height, width = frames.shape[1:3]
    numerator = np.zeros((height, width, 3), dtype=np.float32)
    denominator = np.zeros_like(numerator)
    residuals: list[np.ndarray] = []
    for frame in frames:
        raw = prnu.noise_extract(frame, levels=levels, sigma=sigma)
        numerator += raw * frame.astype(np.float32) / 255.0
        denominator += (prnu.inten_scale(frame) * prnu.saturation(frame)) ** 2
        if keep_residuals:
            residuals.append(_postprocess_residual(raw))

    fingerprint = numerator / (denominator + 1.0)
    fingerprint = prnu.rgb2gray(fingerprint)
    fingerprint = prnu.zero_mean_total(fingerprint.copy())
    fingerprint_sigma = float(fingerprint.std(ddof=1))
    if fingerprint_sigma > np.finfo(np.float32).eps:
        fingerprint = prnu.wiener_dft(fingerprint, fingerprint_sigma)
    else:
        fingerprint = np.zeros_like(fingerprint)
    residual_array = np.stack(residuals) if keep_residuals else None
    return fingerprint.astype(np.float32), residual_array


def _centered_vendor_crosscorr(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    correlation = prnu.crosscorr_2d(first.copy(), second.copy())
    # For equal-size arrays the vendored correlation puts zero displacement at
    # (H-1,W-1).  Roll once and fftshift so zero displacement is at the center.
    correlation = np.roll(correlation, shift=(1, 1), axis=(0, 1))
    return np.fft.fftshift(correlation)


def constrained_pce(
    first: np.ndarray,
    second: np.ndarray,
    *,
    max_shift: int = MAX_PCE_SHIFT,
    exclusion_radius: int = 2,
) -> tuple[float, float, int, int]:
    """Return signed PCE/NCC for the best peak within a fixed shift window."""

    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("PCE inputs must be equal-size 2-D arrays")
    cc = _centered_vendor_crosscorr(first, second)
    center_y, center_x = np.asarray(cc.shape) // 2
    y0, y1 = center_y - max_shift, center_y + max_shift + 1
    x0, x1 = center_x - max_shift, center_x + max_shift + 1
    local = cc[y0:y1, x0:x1]
    local_index = int(np.argmax(local))
    local_y, local_x = np.unravel_index(local_index, local.shape)
    peak_y, peak_x = y0 + local_y, x0 + local_x
    peak = float(cc[peak_y, peak_x])
    floor = cc.copy()
    floor[
        max(0, peak_y - exclusion_radius) : peak_y + exclusion_radius + 1,
        max(0, peak_x - exclusion_radius) : peak_x + exclusion_radius + 1,
    ] = 0.0
    energy = float(np.mean(np.square(floor, dtype=np.float64)))
    pce = math.copysign(peak * peak / max(energy, 1e-20), peak)
    norm = float(np.linalg.norm(first) * np.linalg.norm(second))
    ncc = peak / max(norm, 1e-20)
    return float(pce), float(ncc), int(peak_y - center_y), int(peak_x - center_x)


def _signed_log(value: float | np.ndarray) -> float | np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    result = np.sign(array) * np.log1p(np.abs(array))
    return float(result) if result.ndim == 0 else result


def _motion_trace(frames: np.ndarray) -> np.ndarray:
    rgb = frames.astype(np.float32) / 255.0
    gray = 0.29893602 * rgb[..., 0] + 0.58704307 * rgb[..., 1] + 0.11402090 * rgb[..., 2]
    if len(gray) == 1:
        return np.zeros(1, dtype=np.float64)
    differences = np.mean(np.abs(np.diff(gray, axis=0)), axis=(1, 2))
    return np.r_[differences[0], differences].astype(np.float64)


def _zero_lag_ncc(first: np.ndarray, second: np.ndarray) -> float:
    """Boundary-safe normalized correlation at one declared alignment."""

    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("NCC inputs must be equal-size 2-D arrays")
    first_centered = first.astype(np.float64, copy=False).ravel()
    second_centered = second.astype(np.float64, copy=False).ravel()
    first_centered = first_centered - first_centered.mean()
    second_centered = second_centered - second_centered.mean()
    denominator = float(
        np.linalg.norm(first_centered) * np.linalg.norm(second_centered)
    )
    return float(np.dot(first_centered, second_centered) / max(denominator, 1e-20))


def _score_probe(
    enrollment: np.ndarray,
    probe: np.ndarray,
    residuals: np.ndarray,
    frames: np.ndarray,
    *,
    max_shift: int,
    null_shift: tuple[int, int],
) -> dict[str, np.ndarray | float | int]:
    pce, ncc, dy, dx = constrained_pce(
        enrollment, probe, max_shift=max_shift
    )
    aligned_ncc = _zero_lag_ncc(enrollment, probe)
    shifted = np.roll(probe, shift=null_shift, axis=(0, 1))
    shifted_aligned_ncc = _zero_lag_ncc(enrollment, shifted)
    frame_pce = np.asarray(
        [constrained_pce(enrollment, residual, max_shift=max_shift)[0] for residual in residuals],
        dtype=np.float64,
    )
    return {
        "pce": pce,
        "ncc": ncc,
        "peak_dy": dy,
        "peak_dx": dx,
        "aligned_ncc": aligned_ncc,
        "shifted_aligned_ncc": shifted_aligned_ncc,
        "frame_pce": frame_pce,
        "motion": _motion_trace(frames),
    }


def _record_cache_signature(record: PairRecord, config: RunConfig) -> dict[str, Any]:
    vendor_functions = DEFAULT_PRNU_VENDOR / "prnu" / "functions.py"
    temporal_path = PROJECT_ROOT / "temporal_transfer.py"
    signature: dict[str, Any] = {
        "schema": 1,
        "config": asdict(config),
        "analysis_sha256": sha256_file(Path(__file__)),
        "temporal_transfer_sha256": sha256_file(temporal_path),
        "prnu_vendor_sha256": sha256_file(vendor_functions),
        "source_id": record.source_id,
        "inputs": {},
    }
    for label, path_text in [("live", record.live_path), ("replay", record.replay_path)]:
        path = Path(path_text)
        stat = path.stat()
        signature["inputs"][label] = {
            "path": str(path),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return signature


def _cache_path(record: PairRecord, artifact_root: Path) -> Path:
    digest = hashlib.sha256(record.source_id.encode("utf-8")).hexdigest()[:16]
    return artifact_root / "cache" / f"{digest}.npz"


def _load_source_cache(path: Path, signature: dict[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as stored:
        actual_signature = json.loads(str(stored["signature"].item()))
        if actual_signature != signature:
            return None
        return {key: stored[key].copy() for key in stored.files if key != "signature"}


def _save_source_cache(path: Path, signature: dict[str, Any], result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: np.asarray(value) for key, value in result.items()}
    payload["signature"] = np.asarray(json.dumps(signature, sort_keys=True))
    np.savez_compressed(path, **payload)


def _duration_fallbacks_from_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    encoded = result.get("duration_fallbacks_json")
    if encoded is None:
        return []
    if isinstance(encoded, np.ndarray):
        encoded = encoded.item()
    decoded = json.loads(str(encoded))
    if not isinstance(decoded, list) or not all(isinstance(row, dict) for row in decoded):
        raise ValueError("Invalid duration fallback metadata in source cache")
    return decoded


def process_source(
    record: PairRecord,
    config: RunConfig,
    *,
    artifact_root: Path,
    force: bool = False,
) -> dict[str, Any]:
    signature = _record_cache_signature(record, config)
    cache_path = _cache_path(record, artifact_root)
    if not force:
        cached = _load_source_cache(cache_path, signature)
        if cached is not None:
            return cached

    fallback_start = len(DURATION_FALLBACKS)
    live_path = Path(record.live_path)
    replay_path = Path(record.replay_path)
    live_info = VideoInfo(
        record.live_duration,
        record.live_width,
        record.live_height,
        record.live_fps,
        record.live_codec,
    )
    replay_info = VideoInfo(
        record.replay_duration,
        record.replay_width,
        record.replay_height,
        record.replay_fps,
        record.replay_codec,
    )
    enrollment_frames = decode_native_segment(
        live_path,
        live_info,
        (config.early_start, config.early_end),
        frames=config.frames_per_segment,
        crop_size=config.crop_size,
    )
    live_probe_frames = decode_native_segment(
        live_path,
        live_info,
        (config.late_start, config.late_end),
        frames=config.frames_per_segment,
        crop_size=config.crop_size,
    )
    replay_probe_frames = decode_native_segment(
        replay_path,
        replay_info,
        (config.late_start, config.late_end),
        frames=config.frames_per_segment,
        crop_size=config.crop_size,
    )

    enrollment, _ = extract_standard_prnu(
        enrollment_frames,
        levels=config.wavelet_levels,
        sigma=config.wavelet_sigma,
        keep_residuals=False,
    )
    live_probe, live_residuals = extract_standard_prnu(
        live_probe_frames,
        levels=config.wavelet_levels,
        sigma=config.wavelet_sigma,
        keep_residuals=True,
    )
    replay_probe, replay_residuals = extract_standard_prnu(
        replay_probe_frames,
        levels=config.wavelet_levels,
        sigma=config.wavelet_sigma,
        keep_residuals=True,
    )
    assert live_residuals is not None and replay_residuals is not None

    live_score = _score_probe(
        enrollment,
        live_probe,
        live_residuals,
        live_probe_frames,
        max_shift=config.max_pce_shift,
        null_shift=(config.null_shift_y, config.null_shift_x),
    )
    replay_score = _score_probe(
        enrollment,
        replay_probe,
        replay_residuals,
        replay_probe_frames,
        max_shift=config.max_pce_shift,
        null_shift=(config.null_shift_y, config.null_shift_x),
    )
    result: dict[str, Any] = {
        "enrollment": enrollment,
        "live_probe": live_probe,
        "replay_probe": replay_probe,
    }
    for probe_name, scores in [("live", live_score), ("replay", replay_score)]:
        for name, value in scores.items():
            result[f"{probe_name}_{name}"] = value
    source_fallbacks = [
        {"source_id": record.source_id, **row}
        for row in DURATION_FALLBACKS[fallback_start:]
    ]
    result["duration_fallbacks_json"] = np.asarray(
        json.dumps(source_fallbacks, sort_keys=True)
    )
    _save_source_cache(cache_path, signature, result)
    return result


def _fit_frame_calibrator(
    source_ids: list[str], results: dict[str, dict[str, Any]]
) -> LogisticRegression:
    values: list[float] = []
    labels: list[int] = []
    weights: list[float] = []
    for source_id in source_ids:
        for probe_name, label in [("live", 1), ("replay", 0)]:
            sequence = np.asarray(results[source_id][f"{probe_name}_frame_pce"])
            values.extend(np.asarray(_signed_log(sequence)).tolist())
            labels.extend([label] * len(sequence))
            weights.extend([1.0 / len(sequence)] * len(sequence))
    model = LogisticRegression(C=0.1, solver="liblinear", random_state=SEED)
    model.fit(np.asarray(values)[:, None], np.asarray(labels), sample_weight=np.asarray(weights))
    return model


def _training_temporal_thresholds(
    source_ids: list[str],
    results: dict[str, dict[str, Any]],
    calibrator: LogisticRegression,
) -> tuple[float, float, float, float]:
    """Freeze nondegenerate motif cutoffs using outer-training frames only."""

    sequences: list[np.ndarray] = []
    for source_id in source_ids:
        for probe_name in ("live", "replay"):
            raw = np.asarray(
                _signed_log(results[source_id][f"{probe_name}_frame_pce"]),
                dtype=np.float64,
            )
            sequences.append(calibrator.predict_proba(raw[:, None])[:, 1])
    evidence = np.concatenate(sequences)
    low_threshold = float(np.quantile(evidence, 0.25, method="linear"))
    high_threshold = float(np.quantile(evidence, 0.75, method="linear"))
    if not 0.0 <= low_threshold < high_threshold <= 1.0:
        raise RuntimeError(
            "Training evidence is degenerate; hard temporal motifs are undefined"
        )
    low_fraction = float(np.mean(evidence <= low_threshold))
    high_fraction = float(np.mean(evidence >= high_threshold))
    return low_threshold, high_threshold, low_fraction, high_fraction


def _shuffle_sequence(
    evidence: np.ndarray,
    coupling: np.ndarray,
    source_id: str,
    probe_name: str,
    replicate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Destroy evidence order and evidence/coupling alignment deterministically.

    The coupling trace deliberately stays in chronological order.  Permuting
    both arrays by the same indices would preserve their instantaneous
    cross-modal pairing and would therefore not be a valid null for the
    circular-shift coupling feature.
    """

    rng = np.random.default_rng(
        stable_seed(SEED, source_id, probe_name, "shuffle", replicate)
    )
    permutation = rng.permutation(len(evidence))
    return evidence[permutation], coupling.copy()


def _clip_feature_row(
    source_id: str,
    fold: int,
    probe_name: str,
    result: dict[str, Any],
    calibrator: LogisticRegression,
    *,
    temporal: bool,
    shuffled: bool,
    low_threshold: float,
    high_threshold: float,
    shuffle_replicates: int = SHUFFLE_ENSEMBLE_REPLICATES,
) -> tuple[dict[str, Any], list[str]]:
    pce = float(result[f"{probe_name}_pce"])
    aggregate = np.asarray(
        [
            _signed_log(pce),
            float(result[f"{probe_name}_ncc"]),
            math.hypot(
                float(result[f"{probe_name}_peak_dy"]),
                float(result[f"{probe_name}_peak_dx"]),
            ),
        ],
        dtype=np.float64,
    )
    names = [
        "signed_log_local_pce",
        "local_ncc",
        "peak_displacement",
    ]
    vector = aggregate
    if temporal:
        raw_sequence = np.asarray(
            _signed_log(result[f"{probe_name}_frame_pce"]), dtype=np.float64
        )
        evidence = calibrator.predict_proba(raw_sequence[:, None])[:, 1]
        coupling = np.asarray(result[f"{probe_name}_motion"], dtype=np.float64)
        if shuffled:
            if shuffle_replicates < 2:
                raise ValueError("shuffle_replicates must be at least 2")
            shuffled_vectors = []
            temporal_names: tuple[str, ...] | None = None
            for replicate in range(shuffle_replicates):
                shuffled_evidence, chronological_coupling = _shuffle_sequence(
                    evidence, coupling, source_id, probe_name, replicate
                )
                shuffled_vector, these_names = temporal_feature_vector(
                    shuffled_evidence,
                    chronological_coupling,
                    high_threshold=high_threshold,
                    low_threshold=low_threshold,
                    max_gap=5,
                    minimum_circular_shift=2,
                )
                shuffled_vectors.append(shuffled_vector)
                temporal_names = these_names
            assert temporal_names is not None
            temporal_vector = np.mean(np.stack(shuffled_vectors), axis=0)
        else:
            temporal_vector, temporal_names = temporal_feature_vector(
                evidence,
                coupling,
                high_threshold=high_threshold,
                low_threshold=low_threshold,
                max_gap=5,
                minimum_circular_shift=2,
            )
        vector = np.r_[aggregate, temporal_vector]
        names += [f"temporal_{name}" for name in temporal_names]
    row: dict[str, Any] = {
        "source_id": source_id,
        "fold": fold,
        "probe": probe_name,
        "label": int(probe_name == "replay"),
    }
    row.update({name: float(value) for name, value in zip(names, vector, strict=True)})
    return row, names


def _make_clip_model() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "logit",
                LogisticRegression(
                    C=0.1,
                    solver="liblinear",
                    max_iter=3000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def _quantile_higher(values: np.ndarray, probability: float) -> float:
    return float(np.quantile(values, probability, method="higher"))


def cross_validated_predictions(
    records: list[PairRecord],
    results: dict[str, dict[str, Any]],
    *,
    model_name: str,
    temporal: bool,
    shuffled: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = [record for record in records if record.eligible]
    folds = sorted({record.fold for record in eligible})
    fold_rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    for outer_fold in folds:
        dev_fold = (outer_fold + 1) % len(folds)
        train_records = [r for r in eligible if r.fold not in {outer_fold, dev_fold}]
        dev_records = [r for r in eligible if r.fold == dev_fold]
        test_records = [r for r in eligible if r.fold == outer_fold]
        calibrator = _fit_frame_calibrator(
            [record.source_id for record in train_records], results
        )
        (
            low_threshold,
            high_threshold,
            train_low_fraction,
            train_high_fraction,
        ) = _training_temporal_thresholds(
            [record.source_id for record in train_records], results, calibrator
        )

        rows: list[dict[str, Any]] = []
        feature_names: list[str] | None = None
        for record in eligible:
            for probe_name in ["live", "replay"]:
                row, these_names = _clip_feature_row(
                    record.source_id,
                    record.fold,
                    probe_name,
                    results[record.source_id],
                    calibrator,
                    temporal=temporal,
                    shuffled=shuffled,
                    low_threshold=low_threshold,
                    high_threshold=high_threshold,
                )
                rows.append(row)
                feature_names = these_names
        assert feature_names is not None
        features = pd.DataFrame(rows)
        train_ids = {record.source_id for record in train_records}
        dev_ids = {record.source_id for record in dev_records}
        test_ids = {record.source_id for record in test_records}
        train = features[features["source_id"].isin(train_ids)]
        dev = features[features["source_id"].isin(dev_ids)]
        test = features[features["source_id"].isin(test_ids)].copy()

        model = _make_clip_model()
        model.fit(train[feature_names].to_numpy(), train["label"].to_numpy())
        dev_scores = model.decision_function(dev[feature_names].to_numpy())
        live_dev_scores = dev_scores[dev["label"].to_numpy() == 0]
        threshold = _quantile_higher(live_dev_scores, 0.95)
        score_scale = max(float(np.std(dev_scores)), 1e-8)
        test_scores = model.decision_function(test[feature_names].to_numpy())
        test["score"] = test_scores
        test["threshold"] = threshold
        test["margin"] = (test_scores - threshold) / score_scale
        test["pred_attack"] = test_scores > threshold
        test["outer_fold"] = outer_fold
        test["dev_fold"] = dev_fold
        test["model"] = model_name
        predictions.append(
            test[
                [
                    "source_id",
                    "probe",
                    "label",
                    "outer_fold",
                    "dev_fold",
                    "model",
                    "score",
                    "threshold",
                    "margin",
                    "pred_attack",
                ]
            ]
        )
        fold_rows.append(
            {
                "model": model_name,
                "outer_fold": outer_fold,
                "dev_fold": dev_fold,
                "n_train_sources": len(train_records),
                "n_dev_sources": len(dev_records),
                "n_test_sources": len(test_records),
                "threshold": threshold,
                "threshold_policy": "nominal_live_dev_p95_higher",
                "operating_point_status": (
                    "exploratory_unstable_dev_n_5_to_6_threshold_equals_max"
                ),
                "dev_live_n": int(np.sum(dev["label"].to_numpy() == 0)),
                "threshold_equals_dev_live_max": bool(
                    np.isclose(threshold, np.max(live_dev_scores))
                ),
                "dev_score_sd": score_scale,
                "frame_calibrator_coef": float(calibrator.coef_[0, 0]),
                "frame_calibrator_intercept": float(calibrator.intercept_[0]),
                "temporal_low_threshold_train_q25": low_threshold,
                "temporal_high_threshold_train_q75": high_threshold,
                "temporal_train_low_activation_fraction": train_low_fraction,
                "temporal_train_high_activation_fraction": train_high_fraction,
                "shuffle_ensemble_replicates": (
                    SHUFFLE_ENSEMBLE_REPLICATES if shuffled else 0
                ),
            }
        )
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(fold_rows)


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else float("nan")


def summarize_predictions(predictions: pd.DataFrame) -> dict[str, float]:
    labels = predictions["label"].astype(int).to_numpy()
    margins = predictions["margin"].astype(float).to_numpy()
    fpr, tpr, _ = roc_curve(labels, margins)
    eer_index = int(np.argmin(np.abs(fpr - (1.0 - tpr))))
    live = predictions[predictions["label"].eq(0)]
    attack = predictions[predictions["label"].eq(1)]
    fold_attack = attack.groupby("outer_fold")["pred_attack"].mean()
    return {
        "AUC_primary": safe_auc(labels, margins),
        "EER_descriptive": float(0.5 * (fpr[eer_index] + 1.0 - tpr[eer_index])),
        "BPCER_at_dev_p95_exploratory": float(live["pred_attack"].mean()),
        "replay_TPR_at_dev_p95_exploratory": float(attack["pred_attack"].mean()),
        "worst_fold_replay_TPR_at_dev_p95_exploratory": float(
            fold_attack.min()
        ),
        "n_sources": float(predictions["source_id"].nunique()),
        "n_clips": float(len(predictions)),
    }


def source_cluster_bootstrap(
    predictions: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    source_ids = np.asarray(sorted(predictions["source_id"].unique()))
    by_source = {
        source_id: predictions[predictions["source_id"].eq(source_id)]
        for source_id in source_ids
    }
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    for replicate in range(replicates):
        sampled = rng.choice(source_ids, size=len(source_ids), replace=True)
        parts = []
        for draw_index, source_id in enumerate(sampled):
            part = by_source[source_id].copy()
            part["source_id"] = f"bootstrap_{draw_index}_{source_id}"
            parts.append(part)
        summary = summarize_predictions(pd.concat(parts, ignore_index=True))
        rows.append({"replicate": float(replicate), **summary})
    return pd.DataFrame(rows)


def _interval(values: pd.Series) -> tuple[float, float]:
    return (
        float(values.quantile(0.025, interpolation="linear")),
        float(values.quantile(0.975, interpolation="linear")),
    )


def model_metric_table(
    prediction_sets: dict[str, pd.DataFrame],
    *,
    bootstrap_replicates: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    bootstrap_parts: list[pd.DataFrame] = []
    for index, (model_name, predictions) in enumerate(prediction_sets.items()):
        summary = summarize_predictions(predictions)
        bootstrap = source_cluster_bootstrap(
            predictions,
            replicates=bootstrap_replicates,
            seed=stable_seed(SEED, model_name, index),
        )
        bootstrap["model"] = model_name
        bootstrap_parts.append(bootstrap)
        row: dict[str, Any] = {
            "model": model_name,
            "primary_metric": "AUC_primary",
            "operating_point_status": (
                "exploratory_unstable_dev_n_5_to_6_threshold_equals_max"
            ),
            **summary,
        }
        for metric in [
            "AUC_primary",
            "BPCER_at_dev_p95_exploratory",
            "replay_TPR_at_dev_p95_exploratory",
        ]:
            low, high = _interval(bootstrap[metric])
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        metric_rows.append(row)
    return pd.DataFrame(metric_rows), pd.concat(bootstrap_parts, ignore_index=True)


def paired_order_bootstrap(
    ordered: pd.DataFrame,
    shuffled: pd.DataFrame,
    *,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    key = ["source_id", "probe"]
    merged = ordered.merge(
        shuffled,
        on=key,
        suffixes=("_ordered", "_shuffled"),
        validate="one_to_one",
    )
    sources = np.asarray(sorted(merged["source_id"].unique()))
    by_source = {source: merged[merged["source_id"].eq(source)] for source in sources}
    rng = np.random.default_rng(stable_seed(SEED, "paired_order_bootstrap"))
    rows: list[dict[str, float]] = []
    for replicate in range(replicates):
        sampled = rng.choice(sources, size=len(sources), replace=True)
        sample = pd.concat([by_source[source] for source in sampled], ignore_index=True)
        labels = sample["label_ordered"].to_numpy()
        ordered_auc = safe_auc(labels, sample["margin_ordered"].to_numpy())
        shuffled_auc = safe_auc(labels, sample["margin_shuffled"].to_numpy())
        ordered_tpr = float(
            sample.loc[sample["label_ordered"].eq(1), "pred_attack_ordered"].mean()
        )
        shuffled_tpr = float(
            sample.loc[sample["label_ordered"].eq(1), "pred_attack_shuffled"].mean()
        )
        rows.append(
            {
                "replicate": float(replicate),
                "delta_AUC": ordered_auc - shuffled_auc,
                "delta_replay_TPR_at_dev_p95_exploratory": (
                    ordered_tpr - shuffled_tpr
                ),
            }
        )
    table = pd.DataFrame(rows)
    auc_low, auc_high = _interval(table["delta_AUC"])
    tpr_low, tpr_high = _interval(
        table["delta_replay_TPR_at_dev_p95_exploratory"]
    )
    summary = {
        "comparison_status": (
            "descriptive_ordered_vs_64_permutation_ensemble_not_a_p_value"
        ),
        "shuffle_ensemble_replicates": SHUFFLE_ENSEMBLE_REPLICATES,
        "delta_AUC": safe_auc(
            ordered["label"].to_numpy(), ordered["margin"].to_numpy()
        )
        - safe_auc(shuffled["label"].to_numpy(), shuffled["margin"].to_numpy()),
        "delta_AUC_ci_low": auc_low,
        "delta_AUC_ci_high": auc_high,
        "delta_replay_TPR_at_dev_p95_exploratory": float(
            ordered.loc[ordered["label"].eq(1), "pred_attack"].mean()
            - shuffled.loc[shuffled["label"].eq(1), "pred_attack"].mean()
        ),
        "delta_replay_TPR_at_dev_p95_exploratory_ci_low": tpr_low,
        "delta_replay_TPR_at_dev_p95_exploratory_ci_high": tpr_high,
    }
    return table, summary


def raw_score_table(
    records: list[PairRecord], results: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in records:
        if not record.eligible:
            continue
        result = results[record.source_id]
        for probe_name in ["live", "replay"]:
            rows.append(
                {
                    "source_id": record.source_id,
                    "fold": record.fold,
                    "probe": probe_name,
                    "label": int(probe_name == "replay"),
                    "pce": float(result[f"{probe_name}_pce"]),
                    "local_peak_ncc": float(result[f"{probe_name}_ncc"]),
                    "aligned_zero_lag_ncc": float(
                        result[f"{probe_name}_aligned_ncc"]
                    ),
                    "shifted_zero_lag_ncc": float(
                        result[f"{probe_name}_shifted_aligned_ncc"]
                    ),
                    "aligned_minus_shifted_ncc": float(
                        result[f"{probe_name}_aligned_ncc"]
                        - result[f"{probe_name}_shifted_aligned_ncc"]
                    ),
                    "peak_dy": int(result[f"{probe_name}_peak_dy"]),
                    "peak_dx": int(result[f"{probe_name}_peak_dx"]),
                }
            )
    return pd.DataFrame(rows)


def spatial_null_summary(raw_scores: pd.DataFrame) -> pd.DataFrame:
    """Summarize a denominator-free, fixed-alignment spatial control."""

    rows = []
    for probe_name, group in raw_scores.groupby("probe"):
        delta = group["aligned_minus_shifted_ncc"].astype(float)
        rows.append(
            {
                "probe": probe_name,
                "n_clips": len(group),
                "control_metric": "zero_lag_normalized_correlation",
                "median_aligned_ncc": float(group["aligned_zero_lag_ncc"].median()),
                "median_shifted_ncc": float(group["shifted_zero_lag_ncc"].median()),
                "median_aligned_minus_shifted_ncc": float(delta.median()),
                "fraction_aligned_above_shifted": float((delta > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def run_experiment(
    config: RunConfig,
    records: list[PairRecord],
    *,
    artifact_root: Path,
    force: bool,
    bootstrap_replicates: int,
    max_sources: int | None,
) -> dict[str, Any]:
    DURATION_FALLBACKS.clear()
    eligible = [record for record in records if record.eligible]
    if max_sources is not None:
        eligible = eligible[:max_sources]
        if max_sources < 10:
            raise ValueError("--max-sources must be at least 10 for five-fold evaluation")
        selected = {record.source_id for record in eligible}
        records = [record for record in records if record.source_id in selected]
        # Rebalance intact recorder components for an explicit smoke subset.
        members_by_component: dict[str, list[str]] = {}
        for record in records:
            members_by_component.setdefault(record.recorder_component, []).append(
                record.source_id
            )
        subset_fold_map = _balanced_component_folds(
            [tuple(sorted(members)) for members in members_by_component.values()],
            folds=DEFAULT_FOLDS,
            seed=config.seed,
        )
        records = [
            PairRecord(**{**asdict(record), "fold": subset_fold_map[record.source_id]})
            for record in records
        ]
        eligible = records

    artifact_root.mkdir(parents=True, exist_ok=True)
    manifest_frame(records).to_csv(artifact_root / "manifest.csv", index=False)
    results: dict[str, dict[str, Any]] = {}
    started = time.monotonic()
    for index, record in enumerate(eligible, start=1):
        item_started = time.monotonic()
        results[record.source_id] = process_source(
            record,
            config,
            artifact_root=artifact_root,
            force=force,
        )
        elapsed = time.monotonic() - item_started
        print(f"source {index:02d}/{len(eligible):02d} {record.source_id}: {elapsed:.1f}s")

    variants = {
        "prnu_aggregate": (False, False),
        "prnu_temporal_ordered": (True, False),
        "prnu_temporal_shuffle64_mean": (True, True),
    }
    prediction_sets: dict[str, pd.DataFrame] = {}
    fold_tables: list[pd.DataFrame] = []
    for model_name, (temporal, shuffled) in variants.items():
        predictions, fold_table = cross_validated_predictions(
            records,
            results,
            model_name=model_name,
            temporal=temporal,
            shuffled=shuffled,
        )
        prediction_sets[model_name] = predictions
        fold_tables.append(fold_table)

    metrics, bootstrap = model_metric_table(
        prediction_sets, bootstrap_replicates=bootstrap_replicates
    )
    order_bootstrap, order_summary = paired_order_bootstrap(
        prediction_sets["prnu_temporal_ordered"],
        prediction_sets["prnu_temporal_shuffle64_mean"],
        replicates=bootstrap_replicates,
    )
    raw_scores = raw_score_table(records, results)
    null_summary = spatial_null_summary(raw_scores)
    predictions = pd.concat(prediction_sets.values(), ignore_index=True)
    fold_table = pd.concat(fold_tables, ignore_index=True)
    fallback_rows = [
        row
        for source_result in results.values()
        for row in _duration_fallbacks_from_result(source_result)
    ]
    fallback_frame = pd.DataFrame(fallback_rows, columns=DURATION_FALLBACK_COLUMNS)
    if not fallback_frame.empty:
        fallback_frame = fallback_frame.drop_duplicates().reset_index(drop=True)

    raw_scores.to_csv(artifact_root / "raw_clip_scores.csv", index=False)
    null_summary.to_csv(artifact_root / "spatial_shift_null.csv", index=False)
    fallback_frame.to_csv(artifact_root / "duration_fallbacks.csv", index=False)
    predictions.to_csv(artifact_root / "cv_predictions.csv", index=False)
    fold_table.to_csv(artifact_root / "fold_calibration.csv", index=False)
    metrics.to_csv(artifact_root / "model_metrics.csv", index=False)
    bootstrap.to_csv(artifact_root / "source_cluster_bootstrap.csv", index=False)
    order_bootstrap.to_csv(artifact_root / "shuffled_order_bootstrap.csv", index=False)
    (artifact_root / "shuffled_order_summary.json").write_text(
        json.dumps(_json_ready(order_summary), indent=2) + "\n"
    )

    provenance = {
        "status": "exploratory_same_video_same_session_feasibility",
        "claim_boundary": (
            "Camera continuity is not liveness or cryptographic provenance; "
            "one video per enrolled device prevents session-disjoint validation."
        ),
        "protocol_note": (
            "Resource-bounded protocol: 12 native-grid frames per early/late "
            "segment, chosen before this corrected rerun."
        ),
        "primary_metric": "AUC_primary",
        "operating_point_status": (
            "BPCER/TPR at the nominal 95th-percentile live-development threshold "
            "are exploratory and unstable because each development fold has only "
            "5-6 live clips and method='higher' selects the maximum."
        ),
        "temporal_control": (
            "Mean temporal feature vector across 64 deterministic within-clip "
            "evidence permutations; descriptive comparison, not a permutation p-value."
        ),
        "spatial_control": (
            "Fixed-alignment zero-lag NCC compared with one deterministic circular "
            "shift; no PCE floor is used for this control."
        ),
        "excluded_unsafe_features": [
            "vendor_global_pce_with_boundary_unsafe_peak_exclusion",
            "shifted_pce_with_displaced_match_in_floor",
        ],
        "config": asdict(config),
        "n_eligible_sources": len(eligible),
        "n_clips": 2 * len(eligible),
        "n_recorder_components": len(
            {record.recorder_component for record in eligible}
        ),
        "n_multi_source_recorder_components": sum(
            1
            for component in {record.recorder_component for record in eligible}
            if sum(record.recorder_component == component for record in eligible) > 1
        ),
        "runtime_seconds": time.monotonic() - started,
        "analysis_sha256": sha256_file(Path(__file__)),
        "temporal_transfer_sha256": sha256_file(PROJECT_ROOT / "temporal_transfer.py"),
        "prnu_vendor_sha256": sha256_file(
            DEFAULT_PRNU_VENDOR / "prnu" / "functions.py"
        ),
        "prnu_vendor_license": "MIT",
        "pywavelets_version": getattr(sys.modules.get("pywt"), "__version__", "unknown"),
        "ffmpeg_executable": _ffmpeg_executable(),
        "duration_handling": (
            "Container duration, with deterministic full-video frame/time count "
            "fallback when a requested segment undershoots."
        ),
        "duration_fallback_count": len(fallback_frame),
        "outputs": sorted(
            path.name for path in artifact_root.iterdir() if path.is_file()
        ),
    }
    (artifact_root / "provenance.json").write_text(
        json.dumps(_json_ready(provenance), indent=2) + "\n"
    )
    print("\nModel metrics")
    print(metrics.to_string(index=False))
    print("\nAligned-vs-shifted NCC control")
    print(null_summary.to_string(index=False))
    print("\nOrdered-minus-shuffled")
    print(json.dumps(_json_ready(order_summary), indent=2))
    return {
        "metrics": metrics,
        "spatial_null": null_summary,
        "order_summary": order_summary,
        "provenance": provenance,
    }


def self_test() -> None:
    """Fast deterministic unit/synthetic test; it writes no cache or artifact."""

    rng = np.random.default_rng(SEED)
    image = rng.integers(12, 244, size=(64, 64, 3), dtype=np.uint8)
    fingerprint, residuals = extract_standard_prnu(
        np.stack([image, np.roll(image, 1, axis=0)]),
        levels=2,
        sigma=5.0,
        keep_residuals=True,
    )
    assert fingerprint.shape == (64, 64)
    assert residuals is not None and residuals.shape == (2, 64, 64)
    assert np.all(np.isfinite(fingerprint)) and np.all(np.isfinite(residuals))
    vendor_fingerprint = prnu.extract_multiple_aligned(
        [image, np.roll(image, 1, axis=0)],
        levels=2,
        sigma=5.0,
        processes=1,
        tqdm_str=None,
    )
    assert np.allclose(fingerprint, vendor_fingerprint, atol=1e-6)

    pattern = rng.normal(size=(96, 96)).astype(np.float32)
    matched_pce, matched_ncc, dy, dx = constrained_pce(
        pattern, pattern.copy(), max_shift=8
    )
    shifted_pce, _, _, _ = constrained_pce(
        pattern, np.roll(pattern, (23, 31), axis=(0, 1)), max_shift=8
    )
    assert matched_pce > shifted_pce
    assert matched_ncc > 0.99 and (dy, dx) == (0, 0)
    translated_pce, translated_ncc, translated_dy, translated_dx = constrained_pce(
        pattern, np.roll(pattern, (5, -7), axis=(0, 1)), max_shift=8
    )
    assert translated_pce > shifted_pce and translated_ncc > 0.99
    # Returned displacement is the correction that aligns the second input.
    assert (translated_dy, translated_dx) == (-5, 7)
    assert _zero_lag_ncc(pattern, pattern.copy()) > 0.999
    assert _zero_lag_ncc(pattern, np.roll(pattern, (23, 31), axis=(0, 1))) < 0.1

    evidence = np.r_[np.full(6, 0.9), np.full(6, 0.1)]
    motion = np.linspace(0.0, 1.0, 12)
    ordered, names = temporal_feature_vector(evidence, motion)
    shuffled_evidence, shuffled_motion = _shuffle_sequence(
        evidence, motion, "synthetic_source", "live", 0
    )
    shuffled, shuffled_names = temporal_feature_vector(
        shuffled_evidence, shuffled_motion
    )
    assert names == shuffled_names == TEMPORAL_FEATURE_NAMES
    order_index = names.index("shuffle_sensitive_order_statistic")
    assert ordered[order_index] > shuffled[order_index]

    synthetic_records: list[PairRecord] = []
    synthetic_results: dict[str, dict[str, Any]] = {}
    for index in range(15):
        source_id = f"synthetic_{index:02d}"
        synthetic_records.append(
            PairRecord(
                source_id=source_id,
                source_key=source_id,
                fold=index % 5,
                recorder_component=f"synthetic_component_{index:02d}",
                recorder_component_size=1,
                live_worker_id=f"live_worker_{index:02d}",
                live_device_model=f"live_device_{index:02d}",
                replay_worker_id=f"replay_worker_{index:02d}",
                replay_recorder_model=f"replay_device_{index:02d}",
                replay_playback_model=f"display_{index:02d}",
                live_path="unused_live",
                replay_path="unused_replay",
                live_duration=10.0,
                replay_duration=10.0,
                live_width=320,
                live_height=320,
                replay_width=320,
                replay_height=320,
                live_fps=30.0,
                replay_fps=30.0,
                live_codec="h264",
                replay_codec="h264",
                eligible=True,
                exclusion_reason="",
            )
        )
        jitter = 0.02 * ((index % 3) - 1)
        live_sequence = np.linspace(15.0 + jitter, 18.0 + jitter, 12)
        replay_sequence = np.linspace(0.5 + jitter, 1.2 + jitter, 12)
        synthetic_results[source_id] = {
            "live_pce": 30.0 + jitter,
            "live_ncc": 0.08 + jitter / 100.0,
            "live_peak_dy": 0,
            "live_peak_dx": 0,
            "live_frame_pce": live_sequence,
            "live_motion": np.linspace(0.1, 0.2, 12),
            "replay_pce": 1.0 + jitter,
            "replay_ncc": 0.001 + jitter / 100.0,
            "replay_peak_dy": 8,
            "replay_peak_dx": -7,
            "replay_frame_pce": replay_sequence,
            "replay_motion": np.linspace(0.2, 0.1, 12),
        }
    synthetic_predictions, synthetic_folds = cross_validated_predictions(
        synthetic_records,
        synthetic_results,
        model_name="synthetic_temporal",
        temporal=True,
        shuffled=False,
    )
    assert len(synthetic_predictions) == 30
    assert synthetic_predictions.groupby("source_id")["probe"].nunique().eq(2).all()
    assert len(synthetic_folds) == 5
    assert summarize_predictions(synthetic_predictions)["AUC_primary"] > 0.99
    assert ARTIFACT_ROOT.is_relative_to(PROJECT_ROOT)
    print("video_continuity self-test: PASS")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the native-resolution UniqueData PRNU continuity feasibility test."
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--artifact-root", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--crop", type=int, default=DEFAULT_CROP)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--force", action="store_true", help="Ignore valid per-source caches.")
    parser.add_argument(
        "--max-sources",
        type=int,
        default=None,
        help="Optional >=10 deterministic smoke subset; default uses all 29 eligible sources.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe inputs and print the manifest without extracting residuals.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic unit/synthetic tests and exit without writing artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.frames < 3:
        raise ValueError("--frames must be at least 3 for temporal features")
    if args.crop < 64:
        raise ValueError("--crop must be at least 64 pixels")
    if args.bootstrap < 100:
        raise ValueError("--bootstrap must be at least 100")
    source_root = args.source_root.resolve()
    artifact_root = args.artifact_root.resolve()
    if not artifact_root.is_relative_to(PROJECT_ROOT):
        raise ValueError(
            f"Artifact root must stay inside the new project: {PROJECT_ROOT}"
        )
    config = RunConfig(
        source_root=str(source_root),
        artifact_root=str(artifact_root),
        frames_per_segment=args.frames,
        crop_size=args.crop,
    )
    records = build_pair_manifest(source_root, crop_size=args.crop)
    table = manifest_frame(records)
    print(
        table.groupby(["eligible", "exclusion_reason"], dropna=False)
        .size()
        .rename("sources")
        .to_string()
    )
    print("\nFold balance (eligible sources)")
    print(table[table["eligible"]].groupby("fold").size().to_string())
    if args.dry_run:
        print("\nDry run: no artifacts or caches written.")
        return 0
    run_experiment(
        config,
        records,
        artifact_root=artifact_root,
        force=args.force,
        bootstrap_replicates=args.bootstrap,
        max_sources=args.max_sources,
    )
    print(f"\nArtifacts: {artifact_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
