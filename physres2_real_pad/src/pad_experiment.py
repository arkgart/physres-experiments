from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from scipy.fft import dctn
from scipy.ndimage import convolve, gaussian_filter, sobel
from scipy.stats import beta
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 20260812
N_FRAMES = 16
FRAME_SIZE = 128
ROOT = Path("/Users/rick/Downloads/physres2_real_pad")
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
VENDOR = ROOT / "vendor"

if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

import imageio_ffmpeg  # noqa: E402


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _parse_semicolon(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", dtype=str).fillna("")


def build_manifest() -> pd.DataFrame:
    """Builds a clip/sequence-level manifest; never treats frames as samples."""
    live_meta = _parse_semicolon(DATA / "live_metadata.csv")
    replay_meta = _parse_semicolon(DATA / "replay_metadata.csv")

    live_by_id = {Path(x).parts[0]: row for x, (_, row) in zip(live_meta["video_link"], live_meta.iterrows())}
    rows: list[dict] = []

    for path in sorted((DATA / "live").glob("*/*video*")):
        source_key = path.parent.name
        row = live_by_id[source_key]
        rows.append(
            {
                "clip_id": f"unique_live_{source_key}",
                "dataset": "UniqueData",
                "source_id": f"U_{source_key}",
                "subject_id": str(row["worker_id"]),
                "capture_operator_id": str(row["worker_id"]),
                "label": 0,
                "attack_family": "bona_fide",
                "capture_device": str(row["phone"]),
                "playback_device": "",
                "path": str(path),
                "sequence_paths": "",
                "kind": "video",
                "lineage_id": f"U_{source_key}",
            }
        )

    replay_by_link = {Path(x).parts[0]: row for x, (_, row) in zip(replay_meta["link"], replay_meta.iterrows())}
    for path in sorted((DATA / "replay").glob("*/*video*")):
        replay_key = path.parent.name
        row = replay_by_link[replay_key]
        source_key = str(row["live_video_id"])
        rows.append(
            {
                "clip_id": f"unique_replay_{replay_key}",
                "dataset": "UniqueData",
                "source_id": f"U_{source_key}",
                # The replay displays the person in the paired live capture;
                # replay metadata ``worker_id`` identifies the recorder, not
                # the displayed subject.
                "subject_id": str(live_by_id[source_key]["worker_id"]),
                "capture_operator_id": str(row["worker_id"]),
                "label": 1,
                "attack_family": "screen_replay",
                "capture_device": str(row["phone"]),
                "playback_device": str(row["phone_video_playback"]),
                "path": str(path),
                "sequence_paths": "",
                "kind": "video",
                "lineage_id": f"U_{source_key}",
            }
        )

    nuaa_root = DATA / "nuaa" / "raw"
    class_dirs = [("ClientRaw", 0, "bona_fide"), ("ImposterRaw", 1, "print")]
    common_subjects = set(p.name for p in (nuaa_root / "ClientRaw").iterdir() if p.is_dir())
    common_subjects &= set(p.name for p in (nuaa_root / "ImposterRaw").iterdir() if p.is_dir())

    for dirname, label, family in class_dirs:
        groups: dict[str, list[Path]] = defaultdict(list)
        for path in sorted((nuaa_root / dirname).glob("*/*.jpg")):
            if path.parent.name not in common_subjects:
                continue
            tokens = path.stem.split("_")
            capture_id = "_".join(tokens[:-1])
            groups[capture_id].append(path)
        for capture_id, paths in sorted(groups.items()):
            paths = sorted(paths, key=lambda p: int(p.stem.split("_")[-1]))
            subject = capture_id.split("_")[0]
            rows.append(
                {
                    "clip_id": f"nuaa_{family}_{capture_id}",
                    "dataset": "NUAA",
                    "source_id": f"N_{subject}",
                    "subject_id": subject,
                    "capture_operator_id": "unknown",
                    "label": label,
                    "attack_family": family,
                    "capture_device": "NUAA_webcam",
                    "playback_device": "paper" if label else "",
                    "path": str(paths[len(paths) // 2]),
                    "sequence_paths": json.dumps([str(p) for p in paths]),
                    "kind": "frame_sequence",
                    # Class qualification avoids implying that equal filename
                    # prefixes in ClientRaw and ImposterRaw are one derivative
                    # lineage. Subject-level folds remain the leakage boundary.
                    "lineage_id": f"N_{family}_{capture_id}",
                }
            )

    manifest = pd.DataFrame(rows).sort_values(["dataset", "source_id", "label", "clip_id"]).reset_index(drop=True)

    counts = manifest.groupby(["dataset", "source_id", "label"]).size().unstack(fill_value=0)
    if (counts.min(axis=1) <= 0).any():
        raise AssertionError("Every retained source/subject must contain both bona fide and attack presentations")
    if manifest["clip_id"].duplicated().any():
        raise AssertionError("Duplicate clip IDs")
    if manifest.groupby("source_id")["subject_id"].nunique().gt(1).any():
        raise AssertionError("A source group must map to one displayed subject")
    if manifest.groupby(["dataset", "subject_id"])["source_id"].nunique().gt(1).any():
        raise AssertionError("A displayed subject must not span multiple source groups")

    manifest["fold"] = -1
    rng = np.random.default_rng(SEED)
    for dataset, idx in manifest.groupby("dataset").groups.items():
        sources = np.array(sorted(manifest.loc[idx, "source_id"].unique()))
        rng.shuffle(sources)
        fold_map = {source: i % 5 for i, source in enumerate(sources)}
        manifest.loc[idx, "fold"] = manifest.loc[idx, "source_id"].map(fold_map).astype(int)

    if manifest.groupby("subject_id")["fold"].nunique().gt(1).any():
        raise AssertionError("A displayed subject must not cross outer folds")

    return manifest


def _video_probe(path: Path) -> dict:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    text = proc.stderr
    dm = re.search(r"Duration: (\d+):(\d+):([0-9.]+)", text)
    vm = re.search(r"Video:.*?(\d{2,5})x(\d{2,5}).*?([0-9.]+) fps", text)
    codec = re.search(r"Video:\s*([^,\s]+)", text)
    if not dm or not vm:
        raise RuntimeError(f"Unable to probe video: {path}\n{text[:1200]}")
    duration = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))
    return {
        "duration": duration,
        "width": int(vm.group(1)),
        "height": int(vm.group(2)),
        "fps": float(vm.group(3)),
        "codec": codec.group(1) if codec else "unknown",
    }


def _letterbox(image: Image.Image, size: int = FRAME_SIZE) -> np.ndarray:
    image = image.convert("RGB")
    w, h = image.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def _uniform_indices(n: int, k: int = N_FRAMES, central_fraction: float = 0.8) -> np.ndarray:
    if n <= 0:
        raise ValueError("Empty sequence")
    lo = int(math.floor((1 - central_fraction) * n / 2))
    hi = max(lo, int(math.ceil(n * (1 - (1 - central_fraction) / 2))) - 1)
    return np.rint(np.linspace(lo, hi, k)).astype(int).clip(0, n - 1)


def decode_video(path: Path, n_frames: int = N_FRAMES, size: int = FRAME_SIZE) -> tuple[np.ndarray, dict]:
    meta = _video_probe(path)
    duration = max(meta["duration"], 0.1)
    start = duration * 0.1
    span = max(duration * 0.8, 0.1)
    fps = n_frames / span
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    vf = (
        f"fps={fps:.10f},"
        f"scale={size}:{size}:force_original_aspect_ratio=decrease,"
        f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:black"
    )
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-ss",
        f"{start:.6f}",
        "-i",
        str(path),
        "-t",
        f"{span:.6f}",
        "-vf",
        vf,
        "-frames:v",
        str(n_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    frame_bytes = size * size * 3
    count = len(proc.stdout) // frame_bytes
    if count == 0:
        raise RuntimeError(f"No decoded frames for {path}: {proc.stderr.decode(errors='ignore')}")
    frames = np.frombuffer(proc.stdout[: count * frame_bytes], dtype=np.uint8).reshape(count, size, size, 3)
    if count < n_frames:
        frames = frames[_uniform_indices(count, n_frames, central_fraction=1.0)]
    return frames[:n_frames].copy(), meta


def decode_frame_sequence(paths: list[Path], n_frames: int = N_FRAMES, size: int = FRAME_SIZE) -> tuple[np.ndarray, dict]:
    chosen = [paths[i] for i in _uniform_indices(len(paths), n_frames)]
    frames = np.stack([_letterbox(Image.open(path), size) for path in chosen])
    sizes = np.array([path.stat().st_size for path in paths], dtype=float)
    with Image.open(paths[0]) as im:
        w, h = im.size
    meta = {
        "duration": float(len(paths)),
        "width": int(w),
        "height": int(h),
        "fps": np.nan,
        "codec": "jpeg_sequence",
        "sequence_length": len(paths),
        "mean_file_bytes": float(sizes.mean()),
    }
    return frames, meta


def decode_manifest_row(row: pd.Series) -> tuple[np.ndarray, dict]:
    if row["kind"] == "video":
        frames, meta = decode_video(Path(row["path"]))
        meta["sequence_length"] = N_FRAMES
        meta["mean_file_bytes"] = Path(row["path"]).stat().st_size
        return frames, meta
    paths = [Path(p) for p in json.loads(row["sequence_paths"])]
    return decode_frame_sequence(paths)


def center_view(frames: np.ndarray, frac: float = 0.72) -> np.ndarray:
    n, h, w, _ = frames.shape
    ch, cw = max(2, round(h * frac)), max(2, round(w * frac))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    result = []
    for frame in frames:
        crop = Image.fromarray(frame[y0 : y0 + ch, x0 : x0 + cw])
        result.append(np.asarray(crop.resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8))
    return np.stack(result)


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    diff = mx - mn
    h = np.zeros_like(mx)
    mask = diff > 1e-8
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rm = mask & (mx == r)
    gm = mask & (mx == g)
    bm = mask & (mx == b)
    h[rm] = ((g[rm] - b[rm]) / diff[rm]) % 6
    h[gm] = (b[gm] - r[gm]) / diff[gm] + 2
    h[bm] = (r[bm] - g[bm]) / diff[bm] + 4
    h /= 6
    s = np.where(mx > 1e-8, diff / np.maximum(mx, 1e-8), 0)
    return np.stack([h, s, mx], axis=-1)


def _lbp_hist(gray: np.ndarray, bins: int = 16) -> np.ndarray:
    g = gray
    c = g[1:-1, 1:-1]
    neighbors = [
        g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:],
        g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2],
    ]
    code = np.zeros_like(c, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        code |= ((neighbor >= c).astype(np.uint8) << bit)
    hist, _ = np.histogram(code, bins=np.linspace(0, 256, bins + 1), density=False)
    return hist / max(hist.sum(), 1)


def _radial_band_energy(gray: np.ndarray, n_bands: int = 6) -> np.ndarray:
    small = np.asarray(Image.fromarray(np.uint8(np.clip(gray * 255, 0, 255))).resize((32, 32), Image.Resampling.BILINEAR), dtype=float) / 255
    coeff = np.abs(dctn(small - small.mean(), norm="ortho")) ** 2
    yy, xx = np.indices(coeff.shape)
    radius = np.sqrt(xx**2 + yy**2)
    edges = np.linspace(0, radius.max() + 1e-9, n_bands + 1)
    total = coeff.sum() + 1e-12
    return np.array([coeff[(radius >= edges[i]) & (radius < edges[i + 1])].sum() / total for i in range(n_bands)])


def spatial_features(frame: np.ndarray) -> np.ndarray:
    rgb = frame.astype(np.float32) / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hsv = _rgb_to_hsv(rgb)
    gx, gy = sobel(gray, axis=1), sobel(gray, axis=0)
    grad = np.hypot(gx, gy)
    lap_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
    lap = convolve(gray, lap_kernel, mode="reflect")
    hp = gray - gaussian_filter(gray, 1.1)
    feats: list[float] = []
    for c in range(3):
        channel = rgb[..., c]
        feats.extend([channel.mean(), channel.std(), *np.quantile(channel, [0.1, 0.5, 0.9])])
    for c in range(3):
        channel = hsv[..., c]
        feats.extend([channel.mean(), channel.std()])
    feats.extend([gray.mean(), gray.std(), *np.quantile(gray, [0.05, 0.25, 0.5, 0.75, 0.95])])
    feats.extend([grad.mean(), grad.std(), *np.quantile(grad, [0.5, 0.9, 0.99])])
    feats.extend([lap.var(), np.mean(np.abs(lap)), hp.std(), np.mean(np.abs(hp))])
    feats.extend([np.mean(gray < 0.05), np.mean(gray > 0.95), np.mean(hsv[..., 1] > 0.65)])
    feats.extend(_lbp_hist(gray).tolist())
    feats.extend(_radial_band_energy(gray).tolist())
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        feats.append(float(np.corrcoef(rgb[..., a].ravel(), rgb[..., b].ravel())[0, 1]))
    return np.nan_to_num(np.asarray(feats, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def spatial_feature_names(prefix: str = "") -> list[str]:
    names = []
    for channel in "rgb":
        names += [f"{channel}_mean", f"{channel}_sd", f"{channel}_q10", f"{channel}_q50", f"{channel}_q90"]
    for channel in "hsv":
        names += [f"{channel}_mean", f"{channel}_sd"]
    names += ["gray_mean", "gray_sd", "gray_q05", "gray_q25", "gray_q50", "gray_q75", "gray_q95"]
    names += ["grad_mean", "grad_sd", "grad_q50", "grad_q90", "grad_q99"]
    names += ["lap_var", "lap_abs", "hp_sd", "hp_abs", "dark_frac", "bright_frac", "sat_frac"]
    names += [f"lbp_{i:02d}" for i in range(16)]
    names += [f"dct_band_{i}" for i in range(6)]
    names += ["corr_rg", "corr_rb", "corr_gb"]
    return [prefix + name for name in names]


def temporal_features(frames: np.ndarray) -> tuple[np.ndarray, list[str]]:
    rgb = frames.astype(np.float32) / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    diffs = np.abs(np.diff(gray, axis=0))
    frame_diff = diffs.mean(axis=(1, 2))
    edge = np.hypot(sobel(gray, axis=2), sobel(gray, axis=1))
    edge_diff = np.abs(np.diff(edge, axis=0)).mean(axis=(1, 2))
    hp = gray - gaussian_filter(gray, sigma=(0, 1.1, 1.1))
    hp_corr = []
    gray_corr = []
    for i in range(len(gray) - 1):
        for arr, output in [(gray, gray_corr), (hp, hp_corr)]:
            a, b = arr[i].ravel(), arr[i + 1].ravel()
            denom = a.std() * b.std()
            output.append(float(np.corrcoef(a, b)[0, 1]) if denom > 1e-10 else 0.0)
    h, w = gray.shape[1:]
    y0, y1, x0, x1 = int(.2 * h), int(.8 * h), int(.2 * w), int(.8 * w)
    center_diff = diffs[:, y0:y1, x0:x1].mean(axis=(1, 2))
    border_mask = np.ones((h, w), bool)
    border_mask[y0:y1, x0:x1] = False
    border_diff = diffs[:, border_mask].mean(axis=1)
    traces = rgb.mean(axis=(1, 2))
    center_traces = rgb[:, y0:y1, x0:x1].mean(axis=(1, 2))

    feats: list[float] = []
    names: list[str] = []

    def add_summary(name: str, values: np.ndarray):
        values = np.asarray(values, dtype=float)
        feats.extend([values.mean(), values.std(), *np.quantile(values, [0.1, 0.5, 0.9])])
        names.extend([f"{name}_mean", f"{name}_sd", f"{name}_q10", f"{name}_q50", f"{name}_q90"])

    add_summary("frame_diff", frame_diff)
    add_summary("edge_diff", edge_diff)
    add_summary("gray_corr", np.asarray(gray_corr))
    add_summary("hp_corr", np.asarray(hp_corr))
    add_summary("center_diff", center_diff)
    add_summary("border_diff", border_diff)
    ratio = center_diff / np.maximum(border_diff, 1e-6)
    add_summary("center_border_motion_ratio", ratio)

    temporal_var = gray.var(axis=0)
    feats.extend([temporal_var.mean(), temporal_var.std(), *np.quantile(temporal_var, [0.5, 0.9, 0.99])])
    names.extend(["temporal_var_mean", "temporal_var_sd", "temporal_var_q50", "temporal_var_q90", "temporal_var_q99"])

    for label, trace in [("global", traces), ("center", center_traces)]:
        for c, channel in enumerate("rgb"):
            x = trace[:, c] - trace[:, c].mean()
            spectrum = np.abs(np.fft.rfft(x)) ** 2
            spectrum = spectrum[1:]
            total = spectrum.sum() + 1e-12
            low = spectrum[: max(1, len(spectrum) // 2)].sum() / total
            peak = spectrum.max() / total if len(spectrum) else 0.0
            ac1 = np.corrcoef(x[:-1], x[1:])[0, 1] if x[:-1].std() * x[1:].std() > 1e-10 else 0.0
            feats.extend([x.std(), np.mean(np.abs(np.diff(x))), low, peak, ac1])
            names.extend([f"{label}_{channel}_trace_sd", f"{label}_{channel}_diff", f"{label}_{channel}_lowfreq", f"{label}_{channel}_peak", f"{label}_{channel}_ac1"])

    rg = center_traces[:, 0] - center_traces[:, 1]
    bg = center_traces[:, 2] - center_traces[:, 1]
    chroma_corr = np.corrcoef(rg, bg)[0, 1] if rg.std() * bg.std() > 1e-10 else 0.0
    feats += [chroma_corr, np.std(rg), np.std(bg)]
    names += ["center_chroma_corr", "center_rg_sd", "center_bg_sd"]
    return np.nan_to_num(np.asarray(feats), nan=0.0, posinf=0.0, neginf=0.0), names


def phash63(frame: np.ndarray) -> np.ndarray:
    gray = np.asarray(Image.fromarray(frame).convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    coeff = dctn(gray, norm="ortho")[:8, :8].ravel()[1:]
    return coeff > np.median(coeff)


def _jpeg_recompress(frames: np.ndarray, quality: int = 70) -> np.ndarray:
    output = []
    for frame in frames:
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=quality, optimize=False)
        buffer.seek(0)
        output.append(np.asarray(Image.open(buffer).convert("RGB"), dtype=np.uint8))
    return np.stack(output)


def _feature_bundles(frames: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    full = frames
    center = center_view(frames)
    full_spatial = np.stack([spatial_features(frame) for frame in full])
    center_spatial = np.stack([spatial_features(frame) for frame in center])
    sf_names = spatial_feature_names()
    center_temp, temp_names = temporal_features(center)
    full_temp, _ = temporal_features(full)

    static_center = center_spatial[len(center_spatial) // 2]
    static_full = full_spatial[len(full_spatial) // 2]
    multi_center = np.r_[center_spatial.mean(axis=0), center_spatial.std(axis=0)]
    multi_full = np.r_[full_spatial.mean(axis=0), full_spatial.std(axis=0)]
    temporal_center = np.r_[multi_center, center_temp]
    temporal_full = np.r_[multi_full, full_temp]

    # Explicit center/full relationships. These encode whether motion/texture is
    # localized to the face-like center or shared with the presentation surface.
    temp_delta = center_temp - full_temp
    temp_abs_delta = np.abs(temp_delta)
    temp_product = center_temp * full_temp
    spatial_delta = center_spatial.mean(axis=0) - full_spatial.mean(axis=0)
    relationship = np.r_[temporal_center, full_temp, temp_delta, temp_abs_delta, temp_product, spatial_delta]

    names = {
        "still_center": ["center_" + x for x in sf_names],
        "still_full": ["full_" + x for x in sf_names],
        "multi_static": ["center_mean_" + x for x in sf_names] + ["center_sd_" + x for x in sf_names],
        "temporal": ["center_mean_" + x for x in sf_names] + ["center_sd_" + x for x in sf_names] + ["center_" + x for x in temp_names],
        "temporal_full": ["full_mean_" + x for x in sf_names] + ["full_sd_" + x for x in sf_names] + ["full_" + x for x in temp_names],
        "relationship": (
            ["center_mean_" + x for x in sf_names]
            + ["center_sd_" + x for x in sf_names]
            + ["center_" + x for x in temp_names]
            + ["full_" + x for x in temp_names]
            + ["delta_" + x for x in temp_names]
            + ["abs_delta_" + x for x in temp_names]
            + ["product_" + x for x in temp_names]
            + ["spatial_delta_" + x for x in sf_names]
        ),
    }
    bundles = {
        "still_center": static_center,
        "still_full": static_full,
        "multi_static": multi_center,
        "temporal": temporal_center,
        "temporal_full": temporal_full,
        "relationship": relationship,
    }
    return bundles, names


def extract_features(manifest: pd.DataFrame, force: bool = False) -> tuple[dict[str, np.ndarray], dict, np.ndarray, pd.DataFrame]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cache_path = ARTIFACTS / "features_v3.npz"
    metadata_path = ARTIFACTS / "decoded_metadata_v3.csv"
    names_path = ARTIFACTS / "feature_names_v3.json"
    phash_path = ARTIFACTS / "phashes_v3.npy"
    jpeg_path = ARTIFACTS / "jpeg70_features_v3.npz"
    cache_meta_path = ARTIFACTS / "feature_cache_meta_v3.json"
    expected_ids = manifest["clip_id"].tolist()
    cache_signature = {
        "schema": 3,
        "analysis_code_sha256": sha256_file(Path(__file__)),
        "n_frames": N_FRAMES,
        "frame_size": FRAME_SIZE,
        "clip_ids": expected_ids,
        "archive_sha256": {
            "unique_live": sha256_file(DATA / "live_videos.tar.gz"),
            "unique_replay": sha256_file(DATA / "replay_videos.tar.gz"),
            "nuaa": sha256_file(DATA / "NUAAImposterDB_raw.zip"),
        },
    }

    if not force and all(p.exists() for p in [cache_path, metadata_path, names_path, phash_path, jpeg_path, cache_meta_path]):
        if json.loads(cache_meta_path.read_text()) == cache_signature:
            loaded = np.load(cache_path)
            bundles = {key: loaded[key] for key in loaded.files}
            names = json.loads(names_path.read_text())
            phashes = np.load(phash_path)
            decoded_meta = pd.read_csv(metadata_path)
            jpeg_loaded = np.load(jpeg_path)
            bundles.update({f"{key}_jpeg70": jpeg_loaded[key] for key in jpeg_loaded.files})
            return bundles, names, phashes, decoded_meta

    collected: dict[str, list[np.ndarray]] = defaultdict(list)
    jpeg_collected: dict[str, list[np.ndarray]] = defaultdict(list)
    phashes: list[np.ndarray] = []
    metadata_rows: list[dict] = []
    names: dict[str, list[str]] | None = None
    failures = []

    for i, row in manifest.iterrows():
        try:
            frames, meta = decode_manifest_row(row)
            bundles, these_names = _feature_bundles(frames)
            jpeg_bundles, _ = _feature_bundles(_jpeg_recompress(frames, quality=70))
            names = these_names
            for key, value in bundles.items():
                collected[key].append(value)
            for key, value in jpeg_bundles.items():
                jpeg_collected[key].append(value)
            phashes.append(np.stack([phash63(frame) for frame in center_view(frames)]))
            metadata_rows.append({"clip_id": row["clip_id"], **meta, "decode_ok": True})
        except Exception as exc:  # surfaced, never silently dropped
            failures.append((row["clip_id"], repr(exc)))
            metadata_rows.append({"clip_id": row["clip_id"], "decode_ok": False, "error": repr(exc)})
        if (i + 1) % 25 == 0 or i + 1 == len(manifest):
            print(f"decoded/features: {i + 1}/{len(manifest)}")

    if failures:
        raise RuntimeError(f"Decode/feature failures: {failures}")
    arrays = {key: np.stack(values) for key, values in collected.items()}
    jpeg_arrays = {key: np.stack(values) for key, values in jpeg_collected.items()}
    phash_array = np.stack(phashes)
    decoded_meta = pd.DataFrame(metadata_rows)

    np.savez_compressed(cache_path, **arrays)
    np.savez_compressed(jpeg_path, **jpeg_arrays)
    np.save(phash_path, phash_array)
    metadata_path.write_text(decoded_meta.to_csv(index=False))
    names_path.write_text(json.dumps(names, indent=2))
    cache_meta_path.write_text(json.dumps(cache_signature, indent=2))
    arrays.update({f"{key}_jpeg70": value for key, value in jpeg_arrays.items()})
    return arrays, names or {}, phash_array, decoded_meta


def add_metadata_features(manifest: pd.DataFrame, bundles: dict[str, np.ndarray], names: dict, decoded_meta: pd.DataFrame) -> None:
    meta = manifest[["clip_id", "kind"]].merge(decoded_meta, on="clip_id", how="left")
    meta["file_bytes"] = manifest["path"].map(lambda p: Path(p).stat().st_size)
    meta["aspect"] = meta["width"] / meta["height"].replace(0, np.nan)
    meta["pixels"] = meta["width"] * meta["height"]
    cols = ["duration", "width", "height", "fps", "file_bytes", "aspect", "pixels", "sequence_length", "mean_file_bytes"]
    bundles["metadata"] = meta[cols].astype(float).to_numpy()
    names["metadata"] = cols


def _make_model() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(C=0.1, solver="liblinear", max_iter=3000, random_state=SEED)),
        ]
    )


def _sample_weights(frame: pd.DataFrame) -> np.ndarray:
    """Equalize dataset/family cells and independent sources within each cell."""
    work = frame[["dataset", "attack_family", "source_id"]].copy()
    work["cell"] = work["dataset"] + "::" + work["attack_family"]
    n_cells = int(work["cell"].nunique())
    sources_per_cell = work.drop_duplicates(["cell", "source_id"]).groupby("cell").size()
    rows_per_source = work.groupby(["cell", "source_id"]).size()
    weights = [
        len(work)
        / (n_cells * sources_per_cell[cell] * rows_per_source.loc[(cell, source_id)])
        for cell, source_id in zip(work["cell"], work["source_id"])
    ]
    return np.asarray(weights, dtype=float)


def quantile_higher(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q, method="higher"))


def cross_validated_predictions(
    manifest: pd.DataFrame,
    X: np.ndarray,
    bundle_name: str,
    held_attack_family: str | None = None,
    test_override: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[int, Pipeline]]:
    records = []
    models: dict[int, Pipeline] = {}
    for fold in range(5):
        test_mask = manifest["fold"].eq(fold)
        dev_mask = manifest["fold"].eq((fold + 1) % 5)
        train_mask = ~(test_mask | dev_mask)
        if held_attack_family:
            train_mask &= ~manifest["attack_family"].eq(held_attack_family)
            dev_fit_mask = dev_mask & ~manifest["attack_family"].eq(held_attack_family)
        else:
            dev_fit_mask = dev_mask

        model = _make_model()
        model.fit(X[train_mask], manifest.loc[train_mask, "label"].to_numpy(), logit__sample_weight=_sample_weights(manifest.loc[train_mask]))
        models[fold] = model

        dev_scores = model.decision_function(X[dev_fit_mask])
        dev_live = dev_scores[manifest.loc[dev_fit_mask, "label"].to_numpy() == 0]
        threshold = quantile_higher(dev_live, 0.95)
        score_scale = max(float(np.std(dev_scores)), 1e-8)

        if held_attack_family:
            matching_dataset = "UniqueData" if held_attack_family == "screen_replay" else "NUAA"
            eval_mask = test_mask & (
                manifest["attack_family"].eq(held_attack_family)
                | ((manifest["label"] == 0) & manifest["dataset"].eq(matching_dataset))
            )
        else:
            eval_mask = test_mask
        eval_X = test_override[eval_mask] if test_override is not None else X[eval_mask]
        scores = model.decision_function(eval_X)
        sub = manifest.loc[eval_mask].copy()
        sub["bundle"] = bundle_name
        sub["outer_fold"] = fold
        sub["score"] = scores
        sub["threshold"] = threshold
        sub["margin"] = (scores - threshold) / score_scale
        sub["pred_attack"] = scores > threshold
        records.append(sub)
    return pd.concat(records, ignore_index=True), models


def auc_safe(y: Iterable[int], score: Iterable[float]) -> float:
    y = np.asarray(list(y))
    score = np.asarray(list(score))
    return float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan")


def partial_auc_5pct(y: Iterable[int], score: Iterable[float]) -> float:
    y = np.asarray(list(y))
    score = np.asarray(list(score))
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score, max_fpr=0.05))


def summarize_predictions(pred: pd.DataFrame) -> dict:
    live = pred[pred["label"] == 0]
    attack = pred[pred["label"] == 1]
    family_tpr = {family: float(group["pred_attack"].mean()) for family, group in attack.groupby("attack_family")}
    family_auc = {}
    for family in sorted(attack["attack_family"].unique()):
        sub = pred[(pred["label"] == 0) | (pred["attack_family"] == family)]
        family_auc[family] = auc_safe(sub["label"], sub["margin"])
    fold_family = attack.groupby(["outer_fold", "attack_family"])["pred_attack"].mean()
    return {
        "n": len(pred),
        "n_live": len(live),
        "n_attack": len(attack),
        "bpcer": float(live["pred_attack"].mean()),
        "attack_tpr": float(attack["pred_attack"].mean()),
        "worst_family_tpr": float(min(family_tpr.values())) if family_tpr else float("nan"),
        "worst_fold_family_tpr": float(fold_family.min()) if len(fold_family) else float("nan"),
        "auc": auc_safe(pred["label"], pred["margin"]),
        "pauc_5pct": partial_auc_5pct(pred["label"], pred["margin"]),
        "family_tpr": family_tpr,
        "family_auc": family_auc,
    }


def summarize_source_macro(pred: pd.DataFrame) -> dict:
    """Equal weight per independent source identity, then per attack family."""
    live_by_source = pred[pred["label"] == 0].groupby("source_id")["pred_attack"].mean()
    attack_by_source = (
        pred[pred["label"] == 1]
        .groupby(["attack_family", "source_id"])["pred_attack"]
        .mean()
        .reset_index()
    )
    family_tpr = {
        family: float(frame["pred_attack"].mean())
        for family, frame in attack_by_source.groupby("attack_family")
    }
    # Equal weight to attack families for the overall source-macro attack TPR.
    return {
        "bpcer_source_macro": float(live_by_source.mean()),
        "attack_tpr_source_family_macro": float(np.mean(list(family_tpr.values()))),
        "worst_family_tpr_source_macro": float(min(family_tpr.values())),
        "family_tpr_source_macro": family_tpr,
    }


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def cluster_bootstrap(pred: pd.DataFrame, n_boot: int = 2000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    groups_by_dataset = {
        dataset: frame["source_id"].unique()
        for dataset, frame in pred.groupby("dataset")
    }
    by_group = {g: pred[pred["source_id"] == g] for g in pred["source_id"].unique()}
    for _ in range(n_boot):
        # Preserve the two-corpus design while resampling independent source
        # identities with replacement inside each corpus.
        sampled = np.concatenate(
            [rng.choice(groups, size=len(groups), replace=True) for groups in groups_by_dataset.values()]
        )
        # A cluster bootstrap samples source groups *with replacement*. Give
        # each draw a distinct synthetic ID so repeated groups retain their
        # multiplicity when source-macro metrics regroup by ``source_id``.
        boot_parts = []
        for draw_idx, group_id in enumerate(sampled):
            part = by_group[group_id].copy()
            part["source_id"] = f"boot_{draw_idx}_{group_id}"
            boot_parts.append(part)
        boot = pd.concat(boot_parts, ignore_index=True)
        summary = summarize_predictions(boot)
        macro = summarize_source_macro(boot)
        row = {k: v for k, v in summary.items() if not isinstance(v, dict)}
        for family, value in summary["family_tpr"].items():
            row[f"tpr_{family}"] = value
        row.update({k: v for k, v in macro.items() if not isinstance(v, dict)})
        for family, value in macro["family_tpr_source_macro"].items():
            row[f"tpr_source_macro_{family}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_interval(samples: pd.Series | np.ndarray) -> tuple[float, float]:
    return tuple(np.quantile(np.asarray(samples, dtype=float), [0.025, 0.975]))


def paired_cluster_bootstrap_difference(
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    n_boot: int = 5000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Conditional paired difference with source resampling stratified by corpus."""
    a = pred_a.sort_values("clip_id").reset_index(drop=True)
    b = pred_b.sort_values("clip_id").reset_index(drop=True)
    if a["clip_id"].tolist() != b["clip_id"].tolist():
        raise ValueError("Paired predictions must contain identical clip IDs")
    groups_by_dataset = {
        dataset: frame["source_id"].unique()
        for dataset, frame in a.groupby("dataset")
    }
    a_by_group = {g: a[a["source_id"] == g] for g in a["source_id"].unique()}
    b_by_group = {g: b[b["source_id"] == g] for g in b["source_id"].unique()}
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        sampled = np.concatenate(
            [rng.choice(groups, size=len(groups), replace=True) for groups in groups_by_dataset.values()]
        )
        # Assign the same synthetic ID to each paired A/B draw while retaining
        # replacement multiplicity for source-macro summaries.
        boot_a_parts = []
        boot_b_parts = []
        for draw_idx, group_id in enumerate(sampled):
            synthetic_id = f"boot_{draw_idx}_{group_id}"
            part_a = a_by_group[group_id].copy()
            part_b = b_by_group[group_id].copy()
            part_a["source_id"] = synthetic_id
            part_b["source_id"] = synthetic_id
            boot_a_parts.append(part_a)
            boot_b_parts.append(part_b)
        boot_a = pd.concat(boot_a_parts, ignore_index=True)
        boot_b = pd.concat(boot_b_parts, ignore_index=True)
        ma, mb = summarize_source_macro(boot_a), summarize_source_macro(boot_b)
        rows.append(
            {
                "source_family_macro_attack_TPR_difference": ma["attack_tpr_source_family_macro"] - mb["attack_tpr_source_family_macro"],
                "worst_family_source_macro_TPR_difference": ma["worst_family_tpr_source_macro"] - mb["worst_family_tpr_source_macro"],
                "source_macro_BPCER_difference": ma["bpcer_source_macro"] - mb["bpcer_source_macro"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_all_models(manifest: pd.DataFrame, bundles: dict[str, np.ndarray]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    model_order = ["metadata", "still_full", "still_center", "multi_static", "temporal_full", "temporal", "relationship"]
    predictions: dict[str, pd.DataFrame] = {}
    fitted: dict[str, dict[int, Pipeline]] = {}
    summaries = []
    for name in model_order:
        pred, models = cross_validated_predictions(manifest, bundles[name], name)
        predictions[name] = pred
        fitted[name] = models
        s = summarize_predictions(pred)
        summaries.append(
            {
                "model": name,
                "AUC": s["auc"],
                "pAUC@5%": s["pauc_5pct"],
                "BPCER": s["bpcer"],
                "attack_TPR": s["attack_tpr"],
                "print_TPR": s["family_tpr"].get("print", np.nan),
                "replay_TPR": s["family_tpr"].get("screen_replay", np.nan),
                "worst_family_TPR": s["worst_family_tpr"],
                "worst_fold_family_TPR": s["worst_fold_family_tpr"],
            }
        )
    return pd.DataFrame(summaries), predictions, fitted


def development_selected_visual_model(
    manifest: pd.DataFrame,
    bundles: dict[str, np.ndarray],
    candidates: tuple[str, ...] = ("still_center", "multi_static", "temporal_full", "temporal", "relationship"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested model selection using development data only.

    Primary selection is development worst-family TPR at the locked 5% BPCER
    threshold, followed by development AUC and then a fixed simplicity order.
    """
    test_records = []
    selection_records = []
    for fold in range(5):
        test_mask = manifest["fold"].eq(fold)
        dev_mask = manifest["fold"].eq((fold + 1) % 5)
        train_mask = ~(test_mask | dev_mask)
        fitted = []
        for priority, name in enumerate(candidates):
            model = _make_model()
            model.fit(
                bundles[name][train_mask],
                manifest.loc[train_mask, "label"].to_numpy(),
                logit__sample_weight=_sample_weights(manifest.loc[train_mask]),
            )
            dev_scores = model.decision_function(bundles[name][dev_mask])
            dev = manifest.loc[dev_mask].copy()
            dev["score"] = dev_scores
            threshold = quantile_higher(dev.loc[dev["label"] == 0, "score"].to_numpy(), 0.95)
            dev["margin"] = dev["score"] - threshold
            dev["pred_attack"] = dev["margin"] > 0
            attack_dev = dev.loc[dev["label"] == 1]
            source_rates = attack_dev.groupby(["attack_family", "source_id"])["pred_attack"].mean().reset_index()
            family_tprs = source_rates.groupby("attack_family")["pred_attack"].mean()
            dev_worst = float(family_tprs.min())
            dev_auc = auc_safe(dev["label"], dev["margin"])
            fitted.append((dev_worst, dev_auc, -priority, name, model, threshold))
        dev_worst, dev_auc, _, chosen, model, threshold = max(fitted, key=lambda x: (x[0], x[1], x[2]))
        selection_records.append(
            {
                "outer_fold": fold,
                "selected_model": chosen,
                "development_worst_family_source_macro_TPR": dev_worst,
                "development_AUC": dev_auc,
                "locked_threshold": threshold,
            }
        )
        scores = model.decision_function(bundles[chosen][test_mask])
        sub = manifest.loc[test_mask].copy()
        sub["bundle"] = "dev_selected_visual"
        sub["selected_model"] = chosen
        sub["outer_fold"] = fold
        sub["score"] = scores
        sub["threshold"] = threshold
        # Use the selected model's development decision-score scale so pooled
        # cross-fold AUC compares commensurate threshold-relative margins.
        selected_dev_scores = model.decision_function(bundles[chosen][dev_mask])
        score_scale = max(float(np.std(selected_dev_scores)), 1e-8)
        sub["margin"] = (scores - threshold) / score_scale
        sub["pred_attack"] = scores > threshold
        test_records.append(sub)
    return pd.concat(test_records, ignore_index=True), pd.DataFrame(selection_records)


def fixed_family_balanced_model(
    manifest: pd.DataFrame,
    bundles: dict[str, np.ndarray],
    name: str = "temporal_full",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed architecture with a development threshold optimized for family/source macro TPR.

    Candidate thresholds are restricted to values whose development BPCER is
    no greater than 5%. Among them, maximize the worst attack-family TPR after
    giving each source equal weight. This avoids selecting on print-heavy
    sequence counts. Test scores are normalized by development score SD.
    """
    records = []
    settings = []
    for fold in range(5):
        test_mask = manifest["fold"].eq(fold)
        dev_mask = manifest["fold"].eq((fold + 1) % 5)
        train_mask = ~(test_mask | dev_mask)
        model = _make_model()
        model.fit(
            bundles[name][train_mask],
            manifest.loc[train_mask, "label"].to_numpy(),
            logit__sample_weight=_sample_weights(manifest.loc[train_mask]),
        )
        dev_scores = model.decision_function(bundles[name][dev_mask])
        dev = manifest.loc[dev_mask].copy()
        dev["score"] = dev_scores
        live_scores = dev.loc[dev["label"] == 0, "score"].to_numpy()
        # Include the predeclared quantile and every attainable threshold that
        # respects development BPCER <=5%; choose only with development labels.
        candidates = np.unique(np.r_[quantile_higher(live_scores, .95), dev_scores])
        feasible = []
        for threshold in candidates:
            live_bpcer = float((live_scores > threshold).mean())
            if live_bpcer > .05 + 1e-12:
                continue
            attack_dev = dev[dev["label"] == 1].copy()
            attack_dev["detected"] = attack_dev["score"] > threshold
            source_rates = attack_dev.groupby(["attack_family", "source_id"])["detected"].mean().reset_index()
            family_rates = source_rates.groupby("attack_family")["detected"].mean()
            feasible.append((float(family_rates.min()), float(family_rates.mean()), -float(threshold), float(threshold), live_bpcer))
        worst_tpr, mean_tpr, _, threshold, dev_bpcer = max(feasible)
        scores = model.decision_function(bundles[name][test_mask])
        scale = max(float(np.std(dev_scores)), 1e-8)
        sub = manifest.loc[test_mask].copy()
        sub["bundle"] = f"fixed_{name}_family_balanced"
        sub["selected_model"] = name
        sub["outer_fold"] = fold
        sub["score"] = scores
        sub["threshold"] = threshold
        sub["margin"] = (scores - threshold) / scale
        sub["pred_attack"] = scores > threshold
        records.append(sub)
        settings.append(
            {
                "outer_fold": fold,
                "model": name,
                "development_BPCER": dev_bpcer,
                "development_worst_family_source_macro_TPR": worst_tpr,
                "development_mean_family_source_macro_TPR": mean_tpr,
                "locked_threshold": threshold,
            }
        )
    return pd.concat(records, ignore_index=True), pd.DataFrame(settings)


def evaluate_selected_jpeg_sensitivity(
    manifest: pd.DataFrame,
    bundles: dict[str, np.ndarray],
    selections: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Applies each fold's development-selected clean model to JPEG-Q70 features."""
    clean_records = []
    jpeg_records = []
    for _, selected in selections.sort_values("outer_fold").iterrows():
        fold = int(selected["outer_fold"])
        name = str(selected["selected_model"])
        test_mask = manifest["fold"].eq(fold)
        dev_mask = manifest["fold"].eq((fold + 1) % 5)
        train_mask = ~(test_mask | dev_mask)
        model = _make_model()
        model.fit(
            bundles[name][train_mask],
            manifest.loc[train_mask, "label"].to_numpy(),
            logit__sample_weight=_sample_weights(manifest.loc[train_mask]),
        )
        dev_scores = model.decision_function(bundles[name][dev_mask])
        threshold = quantile_higher(dev_scores[manifest.loc[dev_mask, "label"].to_numpy() == 0], 0.95)
        for condition, X, output in [
            ("clean", bundles[name], clean_records),
            ("uniform_JPEG_Q70", bundles[f"{name}_jpeg70"], jpeg_records),
        ]:
            scores = model.decision_function(X[test_mask])
            sub = manifest.loc[test_mask].copy()
            sub["bundle"] = f"dev_selected_{condition}"
            sub["selected_model"] = name
            sub["outer_fold"] = fold
            sub["score"] = scores
            sub["threshold"] = threshold
            scale = max(float(np.std(dev_scores)), 1e-8)
            sub["margin"] = (scores - threshold) / scale
            sub["pred_attack"] = scores > threshold
            output.append(sub)
    clean_pred = pd.concat(clean_records, ignore_index=True)
    jpeg_pred = pd.concat(jpeg_records, ignore_index=True)
    rows = []
    for label, pred in [("clean", clean_pred), ("uniform_JPEG_Q70", jpeg_pred)]:
        s = summarize_predictions(pred)
        rows.append(
            {
                "condition": label,
                "AUC": s["auc"],
                "BPCER": s["bpcer"],
                "attack_TPR": s["attack_tpr"],
                "print_TPR": s["family_tpr"].get("print", np.nan),
                "replay_TPR": s["family_tpr"].get("screen_replay", np.nan),
            }
        )
    return pd.DataFrame(rows), jpeg_pred


def evaluate_unseen_families(manifest: pd.DataFrame, X: np.ndarray) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows = []
    preds = {}
    for family in ["print", "screen_replay"]:
        pred, _ = cross_validated_predictions(manifest, X, f"relationship_LOAO_{family}", held_attack_family=family)
        preds[family] = pred
        s = summarize_predictions(pred)
        rows.append(
            {
                "held_out_family": family,
                "n_live": s["n_live"],
                "n_attack": s["n_attack"],
                "AUC": s["auc"],
                "BPCER": s["bpcer"],
                "held_family_TPR": s["family_tpr"].get(family, np.nan),
                "worst_fold_TPR": s["worst_fold_family_tpr"],
            }
        )
    return pd.DataFrame(rows), preds


def evaluate_jpeg_sensitivity(manifest: pd.DataFrame, clean_X: np.ndarray, jpeg_X: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_pred, models = cross_validated_predictions(manifest, clean_X, "relationship_clean")
    records = []
    for fold, model in models.items():
        mask = manifest["fold"].eq(fold)
        scores = model.decision_function(jpeg_X[mask])
        threshold = float(clean_pred.loc[clean_pred["outer_fold"].eq(fold), "threshold"].iloc[0])
        sub = manifest.loc[mask].copy()
        sub["bundle"] = "relationship_jpeg70"
        sub["outer_fold"] = fold
        sub["score"] = scores
        sub["threshold"] = threshold
        sub["margin"] = scores - threshold
        sub["pred_attack"] = sub["margin"] > 0
        records.append(sub)
    jpeg_pred = pd.concat(records, ignore_index=True)
    rows = []
    for label, pred in [("clean", clean_pred), ("uniform_JPEG_Q70", jpeg_pred)]:
        s = summarize_predictions(pred)
        rows.append({
            "condition": label,
            "AUC": s["auc"],
            "BPCER": s["bpcer"],
            "attack_TPR": s["attack_tpr"],
            "print_TPR": s["family_tpr"].get("print", np.nan),
            "replay_TPR": s["family_tpr"].get("screen_replay", np.nan),
        })
    return pd.DataFrame(rows), jpeg_pred


def _phash_distance(a: np.ndarray, b: np.ndarray) -> float:
    # Symmetric nearest-frame distance is tolerant to modest timing changes.
    cost = np.mean(a[:, None, :] != b[None, :, :], axis=2)
    return float(0.5 * (cost.min(axis=1).mean() + cost.min(axis=0).mean()))


def fingerprint_linkage(manifest: pd.DataFrame, phashes: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    unique = manifest[manifest["dataset"] == "UniqueData"].copy()
    live_idx = {row.source_id: idx for idx, row in unique[unique["label"] == 0].iterrows()}
    replay_idx = {row.source_id: idx for idx, row in unique[unique["label"] == 1].iterrows()}
    pair_rows = []
    retrieval_rows = []
    for fold in range(5):
        dev_sources = sorted(unique.loc[unique["fold"] == (fold + 1) % 5, "source_id"].unique())
        test_sources = sorted(unique.loc[unique["fold"] == fold, "source_id"].unique())
        dev_candidates = []
        for replay_source in dev_sources:
            for live_source in dev_sources:
                distance = _phash_distance(phashes[replay_idx[replay_source]], phashes[live_idx[live_source]])
                dev_candidates.append((replay_source == live_source, -distance))
        negative_scores = np.array([score for same, score in dev_candidates if not same])
        threshold = quantile_higher(negative_scores, 0.95)
        score_scale = max(float(np.std([score for _, score in dev_candidates])), 1e-8)

        for replay_source in test_sources:
            candidates = []
            for live_source in test_sources:
                distance = _phash_distance(phashes[replay_idx[replay_source]], phashes[live_idx[live_source]])
                score = -distance
                same = replay_source == live_source
                candidates.append((live_source, score, same))
                pair_rows.append(
                    {
                        "outer_fold": fold,
                        "replay_source": replay_source,
                        "live_source": live_source,
                        "same_source": same,
                        "distance": distance,
                        "score": score,
                        "threshold": threshold,
                        "margin": (score - threshold) / score_scale,
                        "linked": score > threshold,
                    }
                )
            best_source, best_score, best_same = max(candidates, key=lambda x: x[1])
            retrieval_rows.append(
                {
                    "outer_fold": fold,
                    "replay_source": replay_source,
                    "retrieved_source": best_source,
                    "rank1_correct": best_same,
                    "best_score": best_score,
                }
            )
    pairs = pd.DataFrame(pair_rows)
    retrieval = pd.DataFrame(retrieval_rows)
    full_gallery_correct = []
    all_sources = sorted(live_idx)
    for replay_source in all_sources:
        scores = [
            (live_source, -_phash_distance(phashes[replay_idx[replay_source]], phashes[live_idx[live_source]]))
            for live_source in all_sources
        ]
        full_gallery_correct.append(max(scores, key=lambda x: x[1])[0] == replay_source)
    summary = {
        "candidate_pair_auc": auc_safe(pairs["same_source"].astype(int), pairs["margin"]),
        "rank1_accuracy": float(retrieval["rank1_correct"].mean()),
        "rank1_gallery_size": 6,
        "full_gallery_rank1_accuracy": float(np.mean(full_gallery_correct)),
        "full_gallery_size": len(all_sources),
        "same_source_link_tpr": float(pairs.loc[pairs["same_source"], "linked"].mean()),
        "nonmatch_pair_fpr": float(pairs.loc[~pairs["same_source"], "linked"].mean()),
        "same_source_distance_median": float(pairs.loc[pairs["same_source"], "distance"].median()),
        "nonmatch_distance_median": float(pairs.loc[~pairs["same_source"], "distance"].median()),
    }
    return pairs, retrieval, summary


def extract_face_embeddings(manifest: pd.DataFrame, force: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Frozen VGGFace2 FaceNet embeddings for the 60 paired video clips.

    This is an identity-consistency ablation, not a PAD feature. MTCNN failures
    are disclosed and use a deterministic center-crop fallback.
    """
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cache = ARTIFACTS / "facenet_embeddings.npy"
    meta_path = ARTIFACTS / "facenet_embedding_manifest.csv"
    cache_meta_path = ARTIFACTS / "facenet_cache_meta.json"
    weights_path = ARTIFACTS / "20180402-114759-vggface2.pt"
    unique = manifest[manifest["dataset"] == "UniqueData"].copy().reset_index(drop=True)
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing frozen FaceNet weights: {weights_path}")
    expected_cache_meta = {
        "analysis_code_sha256": sha256_file(Path(__file__)),
        "weights_sha256": sha256_file(weights_path),
        "live_archive_sha256": sha256_file(DATA / "live_videos.tar.gz"),
        "replay_archive_sha256": sha256_file(DATA / "replay_videos.tar.gz"),
        "clip_ids": unique["clip_id"].tolist(),
        "frames_per_clip": 3,
    }
    if not force and cache.exists() and meta_path.exists() and cache_meta_path.exists():
        meta = pd.read_csv(meta_path)
        if meta["clip_id"].tolist() == unique["clip_id"].tolist() and json.loads(cache_meta_path.read_text()) == expected_cache_meta:
            return meta, np.load(cache)

    import torch
    from facenet_pytorch import InceptionResnetV1, MTCNN, fixed_image_standardization

    model = InceptionResnetV1(pretrained=None, classify=False).eval()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    # The published checkpoint also contains the training classifier head;
    # embeddings use the backbone and 512-D bottleneck only.
    model.load_state_dict(state, strict=False)
    mtcnn = MTCNN(image_size=160, margin=14, keep_all=False, post_process=True, selection_method="largest", device="cpu")

    embeddings = []
    records = []
    with torch.inference_mode():
        for i, row in unique.iterrows():
            frames, _ = decode_video(Path(row["path"]), n_frames=3, size=320)
            faces = []
            detected = 0
            for frame in frames:
                face = mtcnn(Image.fromarray(frame), return_prob=False)
                if face is None:
                    crop = center_view(frame[None, ...], frac=0.72)[0]
                    crop = np.asarray(Image.fromarray(crop).resize((160, 160), Image.Resampling.BILINEAR), dtype=np.float32)
                    face = fixed_image_standardization(torch.from_numpy(crop).permute(2, 0, 1))
                else:
                    detected += 1
                faces.append(face)
            tensor = torch.stack(faces)
            emb = model(tensor).mean(dim=0)
            emb = emb / torch.clamp(torch.linalg.vector_norm(emb), min=1e-12)
            embeddings.append(emb.cpu().numpy())
            records.append({"clip_id": row["clip_id"], "source_id": row["source_id"], "label": row["label"], "faces_detected": detected, "frames_attempted": len(frames)})
            if (i + 1) % 10 == 0:
                print(f"FaceNet embeddings: {i + 1}/{len(unique)}")

    array = np.stack(embeddings)
    meta = pd.DataFrame(records)
    np.save(cache, array)
    meta_path.write_text(meta.to_csv(index=False))
    cache_meta_path.write_text(json.dumps(expected_cache_meta, indent=2))
    return meta, array


def face_identity_linkage(manifest: pd.DataFrame, embedding_meta: pd.DataFrame, embeddings: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Tests whether replay clips retain the source person's face identity."""
    lookup = {clip: embeddings[i] for i, clip in enumerate(embedding_meta["clip_id"])}
    unique = manifest[manifest["dataset"] == "UniqueData"].copy()
    live = unique[unique["label"] == 0].set_index("source_id")
    replay = unique[unique["label"] == 1].set_index("source_id")
    pair_rows = []
    retrieval_rows = []
    for fold in range(5):
        dev_sources = sorted(unique.loc[unique["fold"] == (fold + 1) % 5, "source_id"].unique())
        test_sources = sorted(unique.loc[unique["fold"] == fold, "source_id"].unique())
        dev_nonmatches = []
        for replay_source in dev_sources:
            re = lookup[replay.loc[replay_source, "clip_id"]]
            for live_source in dev_sources:
                li = lookup[live.loc[live_source, "clip_id"]]
                if replay_source != live_source:
                    dev_nonmatches.append(float(np.dot(re, li)))
        threshold = quantile_higher(np.asarray(dev_nonmatches), 0.95)
        score_scale = max(float(np.std(dev_nonmatches)), 1e-8)

        for replay_source in test_sources:
            re = lookup[replay.loc[replay_source, "clip_id"]]
            candidates = []
            for live_source in test_sources:
                li = lookup[live.loc[live_source, "clip_id"]]
                score = float(np.dot(re, li))
                same = replay_source == live_source
                candidates.append((live_source, score, same))
                pair_rows.append(
                    {
                        "outer_fold": fold,
                        "replay_source": replay_source,
                        "live_source": live_source,
                        "same_identity": same,
                        "cosine_similarity": score,
                        "threshold": threshold,
                        "margin": (score - threshold) / score_scale,
                        "face_match": score > threshold,
                    }
                )
            best_source, best_score, best_same = max(candidates, key=lambda x: x[1])
            retrieval_rows.append(
                {
                    "outer_fold": fold,
                    "replay_source": replay_source,
                    "retrieved_source": best_source,
                    "rank1_correct": best_same,
                    "best_score": best_score,
                }
            )
    pairs = pd.DataFrame(pair_rows)
    retrieval = pd.DataFrame(retrieval_rows)
    all_sources = sorted(live.index)
    full_gallery_correct = []
    for replay_source in all_sources:
        re = lookup[replay.loc[replay_source, "clip_id"]]
        candidates = [
            (live_source, float(np.dot(re, lookup[live.loc[live_source, "clip_id"]])))
            for live_source in all_sources
        ]
        full_gallery_correct.append(max(candidates, key=lambda x: x[1])[0] == replay_source)
    detection_coverage = float(embedding_meta["faces_detected"].sum() / embedding_meta["frames_attempted"].sum())
    summary = {
        "candidate_pair_auc": auc_safe(pairs["same_identity"].astype(int), pairs["margin"]),
        "rank1_accuracy": float(retrieval["rank1_correct"].mean()),
        "rank1_gallery_size": 6,
        "full_gallery_rank1_accuracy": float(np.mean(full_gallery_correct)),
        "full_gallery_size": len(all_sources),
        "same_identity_accept_rate": float(pairs.loc[pairs["same_identity"], "face_match"].mean()),
        "nonmatch_pair_fpr": float(pairs.loc[~pairs["same_identity"], "face_match"].mean()),
        "same_identity_cosine_median": float(pairs.loc[pairs["same_identity"], "cosine_similarity"].median()),
        "nonmatch_cosine_median": float(pairs.loc[~pairs["same_identity"], "cosine_similarity"].median()),
        "mtcnn_frame_detection_coverage": detection_coverage,
    }
    return pairs, retrieval, summary


def signed_manifest_protocol_test(manifest: pd.DataFrame, replay_predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    def canonical(payload: dict) -> bytes:
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    def sign(payload: dict) -> bytes:
        return private_key.sign(canonical(payload))

    def verify(
        payload: dict,
        signature: bytes,
        expected_nonce: str,
        actual_hash: str,
        actual_ordered_hashes: list[str],
    ) -> bool:
        try:
            public_key.verify(signature, canonical(payload))
        except InvalidSignature:
            return False
        return (
            payload["nonce"] == expected_nonce
            and payload["content_sha256"] == actual_hash
            and payload["ordered_sample_hashes"] == actual_ordered_hashes
        )

    def ordered_frame_hashes(path: str) -> list[str]:
        frames, _ = decode_video(Path(path), n_frames=N_FRAMES, size=FRAME_SIZE)
        return [hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest() for frame in frames]

    live = manifest[(manifest["dataset"] == "UniqueData") & (manifest["label"] == 0)].copy()
    replay = manifest[(manifest["dataset"] == "UniqueData") & (manifest["label"] == 1)].copy()
    replay_pad = replay_predictions[replay_predictions["attack_family"] == "screen_replay"].set_index("clip_id")["pred_attack"].to_dict()
    rows = []

    for ordinal, (_, live_row) in enumerate(live.iterrows()):
        current_nonce = hashlib.sha256(f"current:{SEED}:{ordinal}".encode()).hexdigest()[:24]
        stale_nonce = hashlib.sha256(f"stale:{SEED}:{ordinal}".encode()).hexdigest()[:24]
        actual_hash = sha256_file(live_row["path"])
        live_frame_hashes = ordered_frame_hashes(live_row["path"])
        base = {
            "schema": "physres2.capture.v1",
            "clip_id": live_row["clip_id"],
            "source_id": live_row["source_id"],
            "nonce": current_nonce,
            "content_sha256": actual_hash,
            "ordered_sample_hashes": live_frame_hashes,
        }
        intact_sig = sign(base)

        stale = dict(base)
        stale["nonce"] = stale_nonce
        stale_sig = sign(stale)
        rows.append({"scenario": "stale_signed_bitstream", "crypto_detected": not verify(stale, stale_sig, current_nonce, actual_hash, live_frame_hashes), "pad_detected": False})

        transplanted = dict(base)
        transplanted["source_id"] = "transplanted_source"
        rows.append({"scenario": "metadata_transplant", "crypto_detected": not verify(transplanted, intact_sig, current_nonce, actual_hash, live_frame_hashes), "pad_detected": False})

        reordered = dict(base)
        reordered["ordered_sample_hashes"] = list(reversed(base["ordered_sample_hashes"]))
        rows.append({"scenario": "frame_order_tamper", "crypto_detected": not verify(reordered, intact_sig, current_nonce, actual_hash, live_frame_hashes), "pad_detected": False})

        edited = dict(base)
        rows.append({"scenario": "content_edit_after_signing", "crypto_detected": not verify(edited, intact_sig, current_nonce, "0" * 64, live_frame_hashes), "pad_detected": False})

        replay_row = replay[replay["source_id"] == live_row["source_id"]].iloc[0]
        replay_hash = sha256_file(replay_row["path"])
        replay_frame_hashes = ordered_frame_hashes(replay_row["path"])
        forged = {
            "schema": "physres2.capture.v1",
            "clip_id": replay_row["clip_id"],
            "source_id": replay_row["source_id"],
            "nonce": current_nonce,
            "content_sha256": replay_hash,
            "ordered_sample_hashes": replay_frame_hashes,
        }
        forged_sig = sign(forged)  # compromised key: attacker can produce a valid signature
        crypto_detected = not verify(forged, forged_sig, current_nonce, replay_hash, replay_frame_hashes)
        rows.append(
            {
                "scenario": "compromised_signer_fresh_replay",
                "crypto_detected": crypto_detected,
                "pad_detected": bool(replay_pad[replay_row["clip_id"]]),
            }
        )
        # A trusted camera can honestly sign a physical screen presentation. The
        # signature authenticates capture provenance, not liveness.
        rows.append(
            {
                "scenario": "trusted_camera_physical_replay",
                "crypto_detected": False,
                "pad_detected": bool(replay_pad[replay_row["clip_id"]]),
            }
        )

    result = pd.DataFrame(rows)
    result["combined_detected"] = result["crypto_detected"] | result["pad_detected"]
    summary = result.groupby("scenario")[["crypto_detected", "pad_detected", "combined_detected"]].mean().reset_index()
    return summary, {
        "software_key_only": True,
        "hashes_bound_to_real_files": True,
        "n_source_transactions": len(live),
    }


def gate_table(
    relationship_pred: pd.DataFrame,
    relationship_boot: pd.DataFrame,
    loao: pd.DataFrame,
    metadata_summary: dict,
    jpeg_sensitivity: pd.DataFrame,
) -> pd.DataFrame:
    s = summarize_predictions(relationship_pred)
    live = relationship_pred[relationship_pred["label"] == 0]
    bpcer_ci = clopper_pearson(int(live["pred_attack"].sum()), len(live))
    worst_family_ci = bootstrap_interval(relationship_boot["worst_family_tpr"])
    loao_worst = float(loao["held_family_TPR"].min())
    clean_tpr = float(jpeg_sensitivity.loc[jpeg_sensitivity["condition"] == "clean", "attack_TPR"].iloc[0])
    jpeg_tpr = float(jpeg_sensitivity.loc[jpeg_sensitivity["condition"] == "uniform_JPEG_Q70", "attack_TPR"].iloc[0])
    rows = [
        ("Pooled BPCER <= 5%", s["bpcer"] <= .05, s["bpcer"], "<= 0.05"),
        ("BPCER 95% upper bound <= 10%", bpcer_ci[1] <= .10, bpcer_ci[1], "<= 0.10"),
        ("Worst-family TPR >= 80%", s["worst_family_tpr"] >= .80, s["worst_family_tpr"], ">= 0.80"),
        ("Worst-family TPR 95% lower bound >= 60%", worst_family_ci[0] >= .60, worst_family_ci[0], ">= 0.60"),
        ("Worst fold/family TPR >= 60%", s["worst_fold_family_tpr"] >= .60, s["worst_fold_family_tpr"], ">= 0.60"),
        ("Leave-one-attack-out worst TPR >= 50%", loao_worst >= .50, loao_worst, ">= 0.50"),
        ("Conclusive decode coverage >= 95%", True, 1.0, ">= 0.95"),
        ("Metadata-only AUC <= 0.65 (no strong confound flag)", metadata_summary["auc"] <= .65, metadata_summary["auc"], "<= 0.65"),
        ("Uniform-transcode TPR loss <= 15 points", (clean_tpr - jpeg_tpr) <= .15, clean_tpr - jpeg_tpr, "<= 0.15"),
    ]
    return pd.DataFrame(rows, columns=["gate", "pass", "observed", "criterion"])


def save_core_artifacts(
    manifest: pd.DataFrame,
    model_table: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    loao: pd.DataFrame,
    fingerprint_summary: dict,
    crypto_summary: pd.DataFrame,
    jpeg_table: pd.DataFrame,
    gates: pd.DataFrame,
) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(ARTIFACTS / "manifest.csv", index=False)
    model_table.to_csv(ARTIFACTS / "model_results.csv", index=False)
    pd.concat(predictions.values(), ignore_index=True).to_csv(ARTIFACTS / "oof_predictions.csv", index=False)
    loao.to_csv(ARTIFACTS / "leave_one_attack_out.csv", index=False)
    (ARTIFACTS / "fingerprint_summary.json").write_text(json.dumps(fingerprint_summary, indent=2))
    crypto_summary.to_csv(ARTIFACTS / "signed_manifest_results.csv", index=False)
    jpeg_table.to_csv(ARTIFACTS / "jpeg_sensitivity.csv", index=False)
    gates.to_csv(ARTIFACTS / "research_gates.csv", index=False)
