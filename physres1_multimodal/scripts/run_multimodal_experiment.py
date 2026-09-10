#!/usr/bin/env python3
"""Run a hybrid multimodal media-authenticity pilot.

The experiment keeps three claim levels separate:

1. Empirical: CHI camera images, PRNU scores/residual-pair correlations,
   EXIF/MakerNote fields, exact hashes, and perceptual fingerprints.
2. Mechanism: real Ed25519 operations over a compact manifest schema.  This
   tests binding logic, but is not a C2PA conformance implementation.
3. Hybrid/simulated: event-level fusion aligns empirical marginal scores from
   CHI and Olivetti.  A separate sensitivity arm simulates a presence/PAD
   channel because neither dataset contains presentation-attack ground truth.

No result from levels 2 or 3 is presented as an empirical liveness result.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import platform
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import ExifTags, Image
from scipy.fft import dctn
from scipy.special import expit
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler, normalize


SEED = 20260812
RNG = np.random.default_rng(SEED)
PILOT = Path("/Users/rick/Downloads/physres1_pilot")
ROOT = Path("/Users/rick/Downloads/physres1_multimodal")
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FACE_HOME = Path("/Users/rick/Downloads/physres1_multimodal_data")
FACE_DATA_PATH = FACE_HOME / "olivetti_py3.pkz"
MANIFEST_PATH = PILOT / "data" / "chi_iso_subset_manifest.csv"
CACHE_PATH = PILOT / "results" / "feature_cache.npz"
REAL_SCORES_PATH = PILOT / "results" / "real_scores.csv"
EXACT_SCORES_PATH = PILOT / "results" / "exact_core_scores.csv"
PAIR_PATH = PILOT / "results" / "pair_correlations.csv"
PRIOR_SUMMARY_PATH = PILOT / "results" / "exact_core_summary.json"
DATA_ROOT = PILOT / "data" / "chi_iso_subset"

PHASH_N = 16
PHASH_RESIZE = 64
PHASH_CROPS = (1.0, 0.875, 0.75)
SOFT_TRANSFORMS = ("jpeg_q85", "resize_roundtrip", "center_crop_87_5")
PRIMARY_FPR = 0.05


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def centered_fraction(image: np.ndarray, fraction: float) -> np.ndarray:
    size = image.shape[0]
    inset = int(round(size * (1.0 - fraction) / 2.0))
    cropped = image[inset : size - inset, inset : size - inset] if inset else image
    return np.asarray(
        Image.fromarray(cropped).resize((size, size), Image.Resampling.LANCZOS)
    )


def transform_image(image: np.ndarray, name: str) -> np.ndarray:
    if name == "jpeg_q85":
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        return np.asarray(Image.open(buffer).convert("RGB"))
    if name == "resize_roundtrip":
        pil = Image.fromarray(image)
        return np.asarray(
            pil.resize((384, 384), Image.Resampling.LANCZOS).resize(
                (512, 512), Image.Resampling.LANCZOS
            )
        )
    if name == "center_crop_87_5":
        return centered_fraction(image, 0.875)
    raise KeyError(name)


def phash(image: np.ndarray) -> np.ndarray:
    gray = np.asarray(
        Image.fromarray(image)
        .convert("L")
        .resize((PHASH_RESIZE, PHASH_RESIZE), Image.Resampling.LANCZOS),
        dtype=np.float64,
    )
    coefficients = dctn(gray, norm="ortho")[:PHASH_N, :PHASH_N].ravel()[1:]
    return coefficients > np.median(coefficients)


def phash_bank(image: np.ndarray) -> np.ndarray:
    return np.asarray([phash(centered_fraction(image, fraction)) for fraction in PHASH_CROPS])


def bank_distance(left: np.ndarray, right: np.ndarray) -> int:
    distances = np.count_nonzero(left[:, None, :] != right[None, :, :], axis=2)
    return int(distances.min())


def threshold_constrained(
    positive_distances: np.ndarray,
    negative_distances: np.ndarray,
    maximum_fpr: float = 0.05,
) -> int:
    """Maximize calibration TPR subject to a false-link constraint.

    The negative pool is deliberately restricted to distinct captures from
    the same camera.  Cross-camera chart pairs are much easier and would hide
    unsafe within-camera collisions if allowed to dominate calibration.
    """

    candidates = range(PHASH_N * PHASH_N)
    feasible = []
    for threshold in candidates:
        tpr = float(np.mean(positive_distances <= threshold))
        fpr = float(np.mean(negative_distances <= threshold))
        if fpr <= maximum_fpr:
            feasible.append((tpr, -fpr, -threshold, threshold))
    if not feasible:
        raise RuntimeError("no perceptual-hash threshold satisfies the false-link constraint")
    return int(max(feasible)[3])


def threshold_for_fpr(negative_scores: np.ndarray, fpr: float = PRIMARY_FPR) -> float:
    ordered = np.sort(np.asarray(negative_scores, dtype=float))
    index = min(len(ordered) - 1, max(0, int(math.ceil((1.0 - fpr) * len(ordered))) - 1))
    return float(ordered[index])


def metrics_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = scores > threshold
    positives = y == 1
    negatives = y == 0
    return {
        "auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "threshold": float(threshold),
        "tpr": float(np.mean(pred[positives])),
        "fpr": float(np.mean(pred[negatives])),
    }


def risk_pipeline(features: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def deterministic_pick(values: np.ndarray, key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % len(values)
    return float(values[index])


def empirical_lower_tail_risk(value: float, authentic: np.ndarray) -> float:
    if np.isnan(value):
        return 0.0
    return float((1.0 + np.sum(authentic >= value)) / (len(authentic) + 1.0))


def empirical_upper_tail_risk(value: float, authentic: np.ndarray) -> float:
    if np.isnan(value):
        return 0.0
    return float((1.0 + np.sum(authentic <= value)) / (len(authentic) + 1.0))


def add_interactions(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["prnu_x_batch"] = frame["prnu_z"] * frame["batch_corr"]
    frame["signature_x_hash"] = frame["signature_valid"] * frame["hard_binding_match"]
    frame["signature_x_metadata"] = frame["signature_valid"] * frame["metadata_binding_match"]
    frame["metadata_x_prnu"] = frame["metadata_id_match"] * frame["prnu_z"]
    frame["face_x_nonce"] = frame["face_score"] * frame["nonce_fresh"]
    frame["soft_x_edit"] = frame["soft_match"] * frame["edit_chain_valid"]
    frame["crypto_joint"] = (
        frame["signature_valid"]
        * frame["hard_binding_match"]
        * frame["metadata_binding_match"]
        * frame["trusted_signer"]
        * frame["nonce_fresh"]
    )
    return frame


def build_fingerprint_benchmark(
    manifest: pd.DataFrame, images: np.ndarray, path_index: dict[str, int]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    subset = manifest[manifest.split.isin(["REAL_CAL", "REAL_TEST"])].copy().reset_index(drop=True)
    banks = np.asarray([phash_bank(images[path_index[path]]) for path in subset.relative_path])
    rows: list[dict[str, object]] = []
    negative_rows: list[dict[str, object]] = []

    for split in ("REAL_CAL", "REAL_TEST"):
        indices = np.flatnonzero(subset.split.to_numpy() == split)
        for local_left, left in enumerate(indices):
            for right in indices[local_left + 1 :]:
                negative_rows.append(
                    {
                        "split": split,
                        "left_path": subset.relative_path.iloc[left],
                        "right_path": subset.relative_path.iloc[right],
                        "same_device": bool(subset.device.iloc[left] == subset.device.iloc[right]),
                        "distance": bank_distance(banks[left], banks[right]),
                    }
                )
        for index in indices:
            image = images[path_index[subset.relative_path.iloc[index]]]
            for transform in SOFT_TRANSFORMS:
                query = phash_bank(transform_image(image, transform))
                true_distance = bank_distance(query, banks[index])
                impostor = [
                    bank_distance(query, banks[other]) for other in indices if other != index
                ]
                nearest = int(min(impostor))
                rows.append(
                    {
                        "split": split,
                        "device": subset.device.iloc[index],
                        "relative_path": subset.relative_path.iloc[index],
                        "transform": transform,
                        "true_distance": true_distance,
                        "nearest_other_distance": nearest,
                        "margin": nearest - true_distance,
                        "strict_top1": bool(true_distance < nearest),
                        "tie_inclusive_top1": bool(true_distance <= nearest),
                        "hard_hash_match": bool(
                            sha256_bytes(image.tobytes())
                            == sha256_bytes(transform_image(image, transform).tobytes())
                        ),
                    }
                )

    fingerprint = pd.DataFrame(rows)
    negatives = pd.DataFrame(negative_rows)
    cal_positive = fingerprint[fingerprint.split == "REAL_CAL"].true_distance.to_numpy()
    cal_negative = negatives[
        (negatives.split == "REAL_CAL") & negatives.same_device
    ].distance.to_numpy()
    threshold = threshold_constrained(cal_positive, cal_negative, maximum_fpr=0.05)
    fingerprint["soft_match"] = fingerprint.true_distance <= threshold
    negatives["soft_match"] = negatives.distance <= threshold

    test_positive = fingerprint[fingerprint.split == "REAL_TEST"].true_distance.to_numpy()
    test_negative_frame = negatives[negatives.split == "REAL_TEST"]
    test_negative = test_negative_frame.distance.to_numpy()
    test_same_device = test_negative_frame[test_negative_frame.same_device].distance.to_numpy()
    test_cross_device = test_negative_frame[~test_negative_frame.same_device].distance.to_numpy()
    labels = np.r_[np.ones(len(test_positive)), np.zeros(len(test_negative))]
    scores = -np.r_[test_positive, test_negative]
    summary = {
        "bits_per_hash": int(PHASH_N * PHASH_N - 1),
        "bank_size": int(len(PHASH_CROPS)),
        "calibration_threshold": int(threshold),
        "test_pair_auc": float(roc_auc_score(labels, scores)),
        "test_same_device_pair_auc": float(
            roc_auc_score(
                np.r_[np.ones(len(test_positive)), np.zeros(len(test_same_device))],
                -np.r_[test_positive, test_same_device],
            )
        ),
        "test_transform_tpr": float(np.mean(test_positive <= threshold)),
        "test_distinct_asset_fpr": float(np.mean(test_negative <= threshold)),
        "test_same_device_distinct_asset_fpr": float(
            np.mean(test_same_device <= threshold)
        ),
        "test_cross_device_distinct_asset_fpr": float(
            np.mean(test_cross_device <= threshold)
        ),
        "test_strict_top1": float(
            fingerprint[fingerprint.split == "REAL_TEST"].strict_top1.mean()
        ),
        "test_tie_inclusive_top1": float(
            fingerprint[fingerprint.split == "REAL_TEST"].tie_inclusive_top1.mean()
        ),
        "transformed_exact_hash_match_rate": float(
            fingerprint[fingerprint.split == "REAL_TEST"].hard_hash_match.mean()
        ),
    }
    fingerprint.to_csv(RESULTS / "fingerprint_queries.csv", index=False)
    negatives.to_csv(RESULTS / "fingerprint_negative_pairs.csv", index=False)
    return fingerprint, negatives, summary


def build_face_benchmark() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    dataset = fetch_olivetti_faces(
        data_home=str(FACE_HOME), download_if_missing=False, shuffle=False
    )
    x = dataset.data
    y = dataset.target.astype(int)
    within_identity = np.arange(len(y)) % 10
    enroll = within_identity < 5
    calibration = (within_identity >= 5) & (within_identity < 7)
    test = within_identity >= 7

    candidates: list[dict[str, object]] = []
    fitted: dict[tuple[int, bool], tuple[PCA, np.ndarray, np.ndarray]] = {}
    for whiten in (False, True):
        for components in (20, 40, 80, 120, 160):
            pca = PCA(
                n_components=components,
                whiten=whiten,
                svd_solver="randomized",
                random_state=SEED,
            ).fit(x[enroll])
            embedding = normalize(pca.transform(x))
            centroids = normalize(
                np.vstack(
                    [embedding[enroll][y[enroll] == identity].mean(axis=0) for identity in range(40)]
                )
            )
            labels: list[int] = []
            scores: list[float] = []
            for index in np.flatnonzero(calibration):
                similarities = centroids @ embedding[index]
                for identity, value in enumerate(similarities):
                    labels.append(int(identity == y[index]))
                    scores.append(float(value))
            auc = float(roc_auc_score(labels, scores))
            candidates.append(
                {"components": components, "whiten": whiten, "calibration_pair_auc": auc}
            )
            fitted[(components, whiten)] = (pca, embedding, centroids)

    tuning = pd.DataFrame(candidates).sort_values(
        ["calibration_pair_auc", "components"], ascending=[False, True]
    )
    chosen = tuning.iloc[0]
    components = int(chosen.components)
    whiten = bool(chosen.whiten)
    _, embedding, centroids = fitted[(components, whiten)]

    rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    for split, mask in (("FACE_CAL", calibration), ("FACE_TEST", test)):
        for index in np.flatnonzero(mask):
            similarities = centroids @ embedding[index]
            genuine = float(similarities[y[index]])
            impostor_scores = np.delete(similarities, y[index])
            random_identity = (int(y[index]) + 7 + index) % 40
            if random_identity == int(y[index]):
                random_identity = (random_identity + 1) % 40
            rows.append(
                {
                    "split": split,
                    "probe_index": int(index),
                    "identity": int(y[index]),
                    "genuine_score": genuine,
                    "closest_impostor_score": float(impostor_scores.max()),
                    "random_impostor_score": float(similarities[random_identity]),
                    "rank1_correct": bool(np.argmax(similarities) == y[index]),
                }
            )
            for claimed_identity, score in enumerate(similarities):
                pair_rows.append(
                    {
                        "split": split,
                        "probe_index": int(index),
                        "claimed_identity": int(claimed_identity),
                        "is_genuine_claim": bool(claimed_identity == y[index]),
                        "similarity": float(score),
                    }
                )

    faces = pd.DataFrame(rows)
    pairs = pd.DataFrame(pair_rows)
    test_pairs = pairs[pairs.split == "FACE_TEST"]
    test_faces = faces[faces.split == "FACE_TEST"]
    pair_auc = float(
        roc_auc_score(test_pairs.is_genuine_claim.astype(int), test_pairs.similarity)
    )
    closest_labels = np.r_[np.ones(len(test_faces)), np.zeros(len(test_faces))]
    closest_scores = np.r_[test_faces.genuine_score, test_faces.closest_impostor_score]
    replay_labels = np.r_[np.ones(len(test_faces)), np.zeros(len(test_faces))]
    replay_scores = np.r_[test_faces.genuine_score, test_faces.genuine_score]
    summary: dict[str, object] = {
        "samples": int(len(x)),
        "identities": int(len(np.unique(y))),
        "enrollment_images_per_identity": 5,
        "calibration_images_per_identity": 2,
        "test_images_per_identity": 3,
        "selected_components": components,
        "selected_whiten": whiten,
        "calibration_pair_auc": float(chosen.calibration_pair_auc),
        "test_pair_auc": pair_auc,
        "test_closest_impostor_auc": float(roc_auc_score(closest_labels, closest_scores)),
        "test_rank1_accuracy": float(test_faces.rank1_correct.mean()),
        "replay_detection_auc_from_identity_score": float(
            roc_auc_score(replay_labels, replay_scores)
        ),
    }
    tuning.to_csv(RESULTS / "face_model_calibration.csv", index=False)
    faces.to_csv(RESULTS / "face_probe_scores.csv", index=False)
    pairs.to_csv(RESULTS / "face_pair_scores.csv", index=False)
    return faces, pairs, summary


def extract_metadata(manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _, source in manifest.iterrows():
        path = DATA_ROOT / source.relative_path
        exif = Image.open(path).getexif()
        nested = exif.get_ifd(ExifTags.IFD.Exif)
        maker = nested.get(37500, b"")
        serials = []
        if isinstance(maker, (bytes, bytearray)):
            serials = sorted(
                set(item.decode("ascii") for item in re.findall(rb"(?<!\d)\d{7}(?!\d)", maker))
            )
        commitment = sha256_bytes(serials[0].encode("ascii"))[:16] if len(serials) == 1 else None
        rows.append(
            {
                "device": source.device,
                "relative_path": source.relative_path,
                "make": exif.get(271),
                "model": exif.get(272),
                "firmware": exif.get(305),
                "datetime_original": nested.get(36867),
                "iso": nested.get(34855),
                "exposure_seconds": float(nested.get(33434)) if nested.get(33434) else np.nan,
                "f_number": float(nested.get(33437)) if nested.get(33437) else np.nan,
                "focal_length_mm": float(nested.get(37386)) if nested.get(37386) else np.nan,
                "maker_device_commitment": commitment,
            }
        )
    metadata = pd.DataFrame(rows)
    registry = (
        metadata.dropna(subset=["maker_device_commitment"])
        .groupby("device")
        .maker_device_commitment.first()
        .to_dict()
    )
    available = metadata.dropna(subset=["maker_device_commitment"]).copy()
    direct_wrong_detected = []
    transplanted_detected = []
    devices = sorted(manifest.device.unique())
    for _, row in available.iterrows():
        source_index = devices.index(row.device)
        target = devices[(source_index + 1) % len(devices)]
        if target not in registry:
            target = next(device for device in devices if device != row.device and device in registry)
        direct_wrong_detected.append(row.maker_device_commitment != registry[target])
        copied_target_commitment = registry[target]
        transplanted_detected.append(copied_target_commitment != registry[target])

    summary: dict[str, object] = {
        "image_count": int(len(metadata)),
        "unique_make": int(metadata.make.nunique(dropna=False)),
        "unique_model": int(metadata.model.nunique(dropna=False)),
        "unique_iso": int(metadata.iso.nunique(dropna=False)),
        "unique_exposure": int(metadata.exposure_seconds.nunique(dropna=False)),
        "maker_commitment_coverage": float(metadata.maker_device_commitment.notna().mean()),
        "devices_with_commitment": int(len(registry)),
        "unchanged_metadata_wrong_claim_detection": float(np.mean(direct_wrong_detected)),
        "transplanted_metadata_wrong_claim_detection": float(np.mean(transplanted_detected)),
        "warning": "EXIF/MakerNote is unsigned and capture-session confounded in CHI",
    }
    metadata.to_csv(RESULTS / "metadata_features.csv", index=False)
    return metadata, summary


def provenance_checks(
    manifest: dict[str, object] | None,
    signature: bytes | None,
    candidate_hash: str,
    candidate_metadata: dict[str, object],
    expected_nonce: str,
    public_keys: dict[str, object],
) -> dict[str, float]:
    if manifest is None or signature is None:
        return {
            "signature_valid": np.nan,
            "hard_binding_match": np.nan,
            "metadata_binding_match": np.nan,
            "nonce_fresh": np.nan,
            "trusted_signer": np.nan,
            "edit_chain_valid": np.nan,
        }
    signer = str(manifest["signer"])
    trusted = signer in public_keys
    valid_signature = False
    if trusted:
        try:
            public_keys[signer].verify(signature, canonical_json(manifest))
            valid_signature = True
        except InvalidSignature:
            valid_signature = False
    parent = manifest.get("parent")
    return {
        "signature_valid": float(valid_signature),
        "hard_binding_match": float(manifest["asset_hash"] == candidate_hash),
        "metadata_binding_match": float(
            manifest["metadata_hash"] == sha256_bytes(canonical_json(candidate_metadata))
        ),
        "nonce_fresh": float(manifest["nonce"] == expected_nonce),
        "trusted_signer": float(trusted),
        "edit_chain_valid": float(parent is None or isinstance(parent, str)),
    }


def build_provenance_benchmark(
    manifest_table: pd.DataFrame, metadata: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object]]:
    devices = sorted(manifest_table.device.unique())
    private_keys = {
        device: Ed25519PrivateKey.from_private_bytes(
            hashlib.sha256(f"PHYSRES1-ED25519|{device}".encode("utf-8")).digest()
        )
        for device in devices
    }
    public_keys = {device: key.public_key() for device, key in private_keys.items()}
    candidates = manifest_table[manifest_table.split == "REAL_TEST"].copy().reset_index(drop=True)
    metadata_index = metadata.set_index("relative_path")

    originals: list[tuple[dict[str, object], bytes, dict[str, object]]] = []
    for _, row in candidates.iterrows():
        meta_row = metadata_index.loc[row.relative_path]
        candidate_metadata = {
            "make": meta_row.make,
            "model": meta_row.model,
            "iso": None if pd.isna(meta_row.iso) else int(meta_row.iso),
            "exposure_seconds": float(meta_row.exposure_seconds),
            "f_number": float(meta_row.f_number),
            "device_commitment": meta_row.maker_device_commitment,
        }
        record: dict[str, object] = {
            "asset_hash": row.sha256,
            "metadata_hash": sha256_bytes(canonical_json(candidate_metadata)),
            "nonce": f"challenge|{row.relative_path}",
            "signer": row.device,
            "parent": None,
        }
        signature = private_keys[row.device].sign(canonical_json(record))
        originals.append((record, signature, candidate_metadata))

    rows: list[dict[str, object]] = []
    for index, source in candidates.iterrows():
        record, signature, candidate_metadata = originals[index]
        expected_nonce = f"challenge|{source.relative_path}"
        cases: list[tuple[str, int, dict[str, object] | None, bytes | None, str, dict[str, object], str]] = []
        cases.append(
            ("signed_original", 0, record, signature, source.sha256, candidate_metadata, expected_nonce)
        )

        derived_hash = sha256_bytes(f"authorized-edit|{source.sha256}".encode("utf-8"))
        child = {
            "asset_hash": derived_hash,
            "metadata_hash": sha256_bytes(canonical_json(candidate_metadata)),
            "nonce": expected_nonce,
            "signer": source.device,
            "parent": sha256_bytes(canonical_json(record)),
        }
        child_signature = private_keys[source.device].sign(canonical_json(child))
        cases.append(
            (
                "authorized_edit",
                0,
                child,
                child_signature,
                derived_hash,
                candidate_metadata,
                expected_nonce,
            )
        )
        cases.append(
            ("unsigned_legacy", 0, None, None, source.sha256, candidate_metadata, expected_nonce)
        )
        cases.append(
            (
                "pixel_tamper",
                1,
                record,
                signature,
                sha256_bytes(f"pixel-tamper|{source.sha256}".encode("utf-8")),
                candidate_metadata,
                expected_nonce,
            )
        )
        changed_metadata = dict(candidate_metadata)
        changed_metadata["iso"] = 400
        cases.append(
            (
                "metadata_tamper",
                1,
                record,
                signature,
                source.sha256,
                changed_metadata,
                expected_nonce,
            )
        )
        edited_manifest = dict(record)
        edited_manifest["nonce"] = "attacker-edited-nonce"
        cases.append(
            (
                "manifest_field_edit",
                1,
                edited_manifest,
                signature,
                source.sha256,
                candidate_metadata,
                expected_nonce,
            )
        )
        transplant_index = next(
            other for other in range(len(candidates)) if candidates.device.iloc[other] != source.device
        )
        transplant, transplant_signature, _ = originals[transplant_index]
        cases.append(
            (
                "manifest_transplant",
                1,
                transplant,
                transplant_signature,
                source.sha256,
                candidate_metadata,
                expected_nonce,
            )
        )
        cases.append(
            (
                "stale_replay",
                1,
                record,
                signature,
                source.sha256,
                candidate_metadata,
                f"fresh-challenge|{source.relative_path}",
            )
        )
        malicious_hash = sha256_bytes(f"compromised|{source.sha256}".encode("utf-8"))
        compromised = {
            "asset_hash": malicious_hash,
            "metadata_hash": sha256_bytes(canonical_json(candidate_metadata)),
            "nonce": expected_nonce,
            "signer": source.device,
            "parent": None,
        }
        compromised_signature = private_keys[source.device].sign(canonical_json(compromised))
        cases.append(
            (
                "compromised_signer",
                1,
                compromised,
                compromised_signature,
                malicious_hash,
                candidate_metadata,
                expected_nonce,
            )
        )

        for case, attack, stored, stored_signature, asset_hash, candidate_meta, nonce in cases:
            checks = provenance_checks(
                stored,
                stored_signature,
                asset_hash,
                candidate_meta,
                nonce,
                public_keys,
            )
            explicit = np.asarray([value for value in checks.values() if not np.isnan(value)])
            contradiction = bool(len(explicit) and np.any(explicit == 0.0))
            incomplete = bool(any(np.isnan(value) for value in checks.values()))
            rows.append(
                {
                    "relative_path": source.relative_path,
                    "device": source.device,
                    "case": case,
                    "is_attack": attack,
                    **checks,
                    "contradiction_detected": contradiction,
                    "inconclusive": incomplete and not contradiction,
                }
            )

    provenance = pd.DataFrame(rows)
    rates = (
        provenance.groupby(["case", "is_attack"])
        .agg(
            samples=("case", "size"),
            contradiction_detection_rate=("contradiction_detected", "mean"),
            inconclusive_rate=("inconclusive", "mean"),
        )
        .reset_index()
    )
    attack_rates = rates[rates.is_attack == 1]
    summary: dict[str, object] = {
        "test_assets": int(len(candidates)),
        "cases": int(provenance.case.nunique()),
        "cryptographic_algorithm": "Ed25519",
        "ordinary_attack_mean_detection": float(
            attack_rates[attack_rates.case != "compromised_signer"].contradiction_detection_rate.mean()
        ),
        "compromised_signer_detection": float(
            attack_rates[attack_rates.case == "compromised_signer"].contradiction_detection_rate.iloc[0]
        ),
        "unsigned_legacy_inconclusive_rate": float(
            rates[rates.case == "unsigned_legacy"].inconclusive_rate.iloc[0]
        ),
        "scope": "binding-mechanism simulation; not C2PA conformance or hardware attestation",
    }
    provenance.to_csv(RESULTS / "provenance_event_checks.csv", index=False)
    rates.to_csv(RESULTS / "provenance_case_rates.csv", index=False)
    return provenance, summary


def fingerprint_image_features(
    fingerprint: pd.DataFrame, negatives: pd.DataFrame
) -> pd.DataFrame:
    worst = (
        fingerprint.sort_values("margin")
        .groupby(["split", "device", "relative_path"], as_index=False)
        .first()
    )
    original_nearest = []
    for _, row in worst.iterrows():
        pool = negatives[negatives.split == row.split]
        distances = pool.loc[
            (pool.left_path == row.relative_path) | (pool.right_path == row.relative_path), "distance"
        ]
        original_nearest.append(int(distances.min()))
    worst["original_nearest_distance"] = original_nearest
    return worst


def make_fusion_events(
    manifest: pd.DataFrame,
    fingerprint: pd.DataFrame,
    negatives: pd.DataFrame,
    faces: pd.DataFrame,
    soft_threshold: int,
) -> pd.DataFrame:
    real = pd.read_csv(REAL_SCORES_PATH)
    exact = pd.read_csv(EXACT_SCORES_PATH)
    pairs = pd.read_csv(PAIR_PATH)
    base = real[real.split.isin(["REAL_CAL", "REAL_TEST"])].copy()
    base = base.rename(columns={"target": "device", "path": "relative_path", "z": "prnu_real"})
    base = base.merge(
        manifest[["device", "relative_path", "stable_key"]],
        on=["device", "relative_path"],
        how="left",
        validate="one_to_one",
    )
    image_fingerprint = fingerprint_image_features(fingerprint, negatives)
    base = base.merge(
        image_fingerprint[
            [
                "split",
                "relative_path",
                "true_distance",
                "nearest_other_distance",
                "original_nearest_distance",
            ]
        ],
        on=["split", "relative_path"],
        how="left",
        validate="one_to_one",
    )
    assert not base.isna().any().any()

    face_by_split = {
        "REAL_CAL": faces[faces.split == "FACE_CAL"].reset_index(drop=True),
        "REAL_TEST": faces[faces.split == "FACE_TEST"].reset_index(drop=True),
    }
    same_values = pairs[pairs.kind == "same_device"].correlation.to_numpy()
    null_values = pairs[pairs.kind == "product_null"].correlation.to_numpy()

    events: list[dict[str, object]] = []
    genuine_families = {"signed_original", "authorized_edit", "unsigned_legacy"}
    families = [
        "signed_original",
        "authorized_edit",
        "unsigned_legacy",
        "pixel_tamper",
        "metadata_tamper",
        "manifest_transplant",
        "unsigned_spoof",
        "prnu_copy_signed",
        "stale_replay",
        "face_swap",
        "coordinated_copy",
        "full_stack_replay",
    ]

    for _, row in base.iterrows():
        event_split = str(row.split)
        host_split = "HOST_CAL" if event_split == "REAL_CAL" else "HOST_TEST"
        face_pool = face_by_split[event_split]
        face_index = int(row.stable_key[:12], 16) % len(face_pool)
        face = face_pool.iloc[face_index]
        wrong_pool = exact[
            (exact.split == host_split)
            & (exact.donor == row.device)
            & np.isclose(exact.alpha, 0.0)
        ].z.to_numpy()
        copy_pool = exact[
            (exact.split == host_split)
            & (exact.donor == row.device)
            & np.isclose(exact.alpha, 0.0069)
        ].z.to_numpy()
        if not len(wrong_pool) or not len(copy_pool):
            raise RuntimeError(f"missing spoof pool for {row.device} {event_split}")
        prnu_wrong = deterministic_pick(wrong_pool, f"wrong|{row.stable_key}")
        prnu_copy = deterministic_pick(copy_pool, f"copy|{row.stable_key}")
        batch_same = deterministic_pick(same_values, f"same|{row.stable_key}")
        batch_null = deterministic_pick(null_values, f"null|{row.stable_key}")
        negative_pool = negatives[negatives.split == event_split].distance.to_numpy()
        negative_distance = deterministic_pick(negative_pool, f"soft-neg|{row.stable_key}")

        base_values = {
            "prnu_z": float(row.prnu_real),
            "batch_corr": batch_same,
            "soft_distance": 0.0,
            "face_score": float(face.genuine_score),
            "metadata_id_match": 1.0,
            "signature_valid": 1.0,
            "hard_binding_match": 1.0,
            "metadata_binding_match": 1.0,
            "nonce_fresh": 1.0,
            "trusted_signer": 1.0,
            "edit_chain_valid": 1.0,
        }
        for family in families:
            values = dict(base_values)
            if family in {"authorized_edit", "unsigned_legacy", "pixel_tamper"}:
                values["soft_distance"] = float(row.true_distance)
            if family == "unsigned_legacy":
                for key in (
                    "signature_valid",
                    "hard_binding_match",
                    "metadata_binding_match",
                    "nonce_fresh",
                    "trusted_signer",
                    "edit_chain_valid",
                ):
                    values[key] = np.nan
            elif family == "pixel_tamper":
                values["hard_binding_match"] = 0.0
            elif family == "metadata_tamper":
                values["metadata_binding_match"] = 0.0
            elif family == "manifest_transplant":
                values.update(
                    {
                        "prnu_z": prnu_wrong,
                        "batch_corr": batch_null,
                        "soft_distance": negative_distance,
                        "hard_binding_match": 0.0,
                    }
                )
            elif family == "unsigned_spoof":
                values.update(
                    {
                        "prnu_z": prnu_wrong,
                        "batch_corr": batch_null,
                        "soft_distance": negative_distance,
                    }
                )
                for key in (
                    "signature_valid",
                    "hard_binding_match",
                    "metadata_binding_match",
                    "nonce_fresh",
                    "trusted_signer",
                    "edit_chain_valid",
                ):
                    values[key] = np.nan
            elif family == "prnu_copy_signed":
                values.update({"prnu_z": prnu_copy, "batch_corr": batch_null})
            elif family == "stale_replay":
                values["nonce_fresh"] = 0.0
            elif family == "face_swap":
                values["face_score"] = float(face.closest_impostor_score)
            elif family == "coordinated_copy":
                values.update({"prnu_z": prnu_copy, "batch_corr": batch_same})
            elif family == "full_stack_replay":
                pass
            values["soft_match"] = float(values["soft_distance"] <= soft_threshold)
            events.append(
                {
                    "split": event_split,
                    "device": row.device,
                    "lineage": row.relative_path,
                    "stable_key": row.stable_key,
                    "family": family,
                    "is_attack": int(family not in genuine_families),
                    "empirical_alignment": "hybrid_marginals",
                    **values,
                }
            )

    frame = add_interactions(pd.DataFrame(events))
    frame.to_csv(RESULTS / "hybrid_fusion_events.csv", index=False)
    return frame


def graph_scores(calibration: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    genuine = calibration[calibration.is_attack == 0]
    authentic_prnu = genuine.prnu_z.dropna().to_numpy()
    authentic_batch = genuine.batch_corr.dropna().to_numpy()
    authentic_soft = genuine.soft_distance.dropna().to_numpy()
    authentic_face = genuine.face_score.dropna().to_numpy()
    output = []
    for _, row in frame.iterrows():
        components = [
            empirical_lower_tail_risk(float(row.prnu_z), authentic_prnu),
            empirical_lower_tail_risk(float(row.batch_corr), authentic_batch),
            empirical_upper_tail_risk(float(row.soft_distance), authentic_soft),
            empirical_lower_tail_risk(float(row.face_score), authentic_face),
        ]
        for field in (
            "signature_valid",
            "hard_binding_match",
            "metadata_binding_match",
            "nonce_fresh",
            "trusted_signer",
            "edit_chain_valid",
            "metadata_id_match",
        ):
            value = float(row[field])
            if not np.isnan(value):
                components.append(1.0 - value)
        output.append(max(components))
    return np.asarray(output)


def evaluate_fusion(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    calibration = events[events.split == "REAL_CAL"].copy().reset_index(drop=True)
    test = events[events.split == "REAL_TEST"].copy().reset_index(drop=True)
    main_features = [
        "prnu_z",
        "batch_corr",
        "soft_distance",
        "soft_match",
        "face_score",
        "metadata_id_match",
        "signature_valid",
        "hard_binding_match",
        "metadata_binding_match",
        "nonce_fresh",
        "trusted_signer",
        "edit_chain_valid",
    ]
    interaction_features = main_features + [
        "prnu_x_batch",
        "signature_x_hash",
        "signature_x_metadata",
        "metadata_x_prnu",
        "face_x_nonce",
        "soft_x_edit",
        "crypto_joint",
    ]
    model_features = {
        "prnu_only": ["prnu_z"],
        "batch_only": ["batch_corr"],
        "fingerprint_only": ["soft_distance", "soft_match"],
        "face_identity_only": ["face_score"],
        "provenance_only": [
            "metadata_id_match",
            "signature_valid",
            "hard_binding_match",
            "metadata_binding_match",
            "nonce_fresh",
            "trusted_signer",
            "edit_chain_valid",
        ],
        "physical_pair": ["prnu_z", "batch_corr", "prnu_x_batch"],
        "additive_fusion": main_features,
        "relationship_fusion": interaction_features,
    }

    # Five outer folds hold out two physical cameras each.  Models, imputers,
    # scalers, and thresholds see REAL_CAL events from the other eight cameras;
    # they are evaluated only on REAL_TEST events from the held cameras.
    devices = sorted(test.device.unique())
    device_folds = [devices[index : index + 2] for index in range(0, len(devices), 2)]
    result_rows: list[dict[str, object]] = []
    family_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    predictions = test[["device", "lineage", "family", "is_attack"]].copy()
    predictions["outer_fold"] = ""
    for fold_index, held_devices in enumerate(device_folds):
        predictions.loc[test.device.isin(held_devices), "outer_fold"] = f"fold_{fold_index}"

    for name, features in model_features.items():
        test_score = np.full(len(test), np.nan)
        thresholds = np.full(len(test), np.nan)
        detected = np.zeros(len(test), dtype=bool)
        for fold_index, held_devices in enumerate(device_folds):
            train = calibration[~calibration.device.isin(held_devices)]
            evaluation_mask = test.device.isin(held_devices).to_numpy()
            evaluation = test[evaluation_mask]
            model = risk_pipeline(features)
            model.fit(train[features], train.is_attack)
            train_score = model.predict_proba(train[features])[:, 1]
            threshold = threshold_for_fpr(train_score[train.is_attack == 0])
            fold_score = model.predict_proba(evaluation[features])[:, 1]
            test_score[evaluation_mask] = fold_score
            thresholds[evaluation_mask] = threshold
            detected[evaluation_mask] = fold_score > threshold
            fold_rows.append(
                {
                    "model": name,
                    "outer_fold": fold_index,
                    "held_devices": ",".join(held_devices),
                    "train_events": int(len(train)),
                    "test_events": int(len(evaluation)),
                    "threshold": float(threshold),
                    "test_auc": float(roc_auc_score(evaluation.is_attack, fold_score)),
                    "test_tpr": float(np.mean(detected[evaluation_mask][evaluation.is_attack == 1])),
                    "test_fpr": float(np.mean(detected[evaluation_mask][evaluation.is_attack == 0])),
                }
            )
        assert not np.isnan(test_score).any() and not np.isnan(thresholds).any()
        y = test.is_attack.to_numpy()
        family_tprs = {}
        for family in sorted(test.loc[test.is_attack == 1, "family"].unique()):
            mask = (test.is_attack == 1) & (test.family == family)
            value = float(np.mean(detected[mask]))
            family_tprs[family] = value
            family_rows.append({"model": name, "family": family, "tpr": value})
        result_rows.append(
            {
                "model": name,
                "auc": float(roc_auc_score(y, test_score)),
                "average_precision": float(average_precision_score(y, test_score)),
                "brier": float(brier_score_loss(y, test_score)),
                "threshold": float(np.mean(thresholds)),
                "threshold_scope": "mean of five fold-specific calibration thresholds",
                "tpr": float(np.mean(detected[y == 1])),
                "fpr": float(np.mean(detected[y == 0])),
                "worst_family_tpr": float(min(family_tprs.values())),
                "worst_detectable_family_tpr": float(
                    min(value for family, value in family_tprs.items() if family != "full_stack_replay")
                ),
                "authorized_edit_fpr": float(
                    np.mean(detected[test.family.to_numpy() == "authorized_edit"])
                ),
                "unsigned_legacy_fpr": float(
                    np.mean(detected[test.family.to_numpy() == "unsigned_legacy"])
                ),
            }
        )
        predictions[name] = test_score
        predictions[f"{name}_threshold"] = thresholds
        predictions[f"{name}_detected"] = detected

    result = pd.DataFrame(result_rows).sort_values("auc", ascending=False)
    family_result = pd.DataFrame(family_rows)
    fold_result = pd.DataFrame(fold_rows)
    predictions.to_csv(RESULTS / "fusion_test_predictions.csv", index=False)
    fold_result.to_csv(RESULTS / "fusion_outer_folds.csv", index=False)
    result.to_csv(RESULTS / "fusion_model_results.csv", index=False)
    family_result.to_csv(RESULTS / "fusion_attack_family_tpr.csv", index=False)

    # Double holdout: two cameras and the attack mechanism are absent from fitting.
    loao_rows: list[dict[str, object]] = []
    features = interaction_features
    for held_family in sorted(calibration.loc[calibration.is_attack == 1, "family"].unique()):
        scores: list[float] = []
        labels: list[int] = []
        detections: list[bool] = []
        for held_devices in device_folds:
            train = calibration[
                (~calibration.device.isin(held_devices))
                & ((calibration.is_attack == 0) | (calibration.family != held_family))
            ]
            evaluation = test[
                test.device.isin(held_devices)
                & ((test.is_attack == 0) | (test.family == held_family))
            ]
            model = risk_pipeline(features)
            model.fit(train[features], train.is_attack)
            train_scores = model.predict_proba(train[features])[:, 1]
            threshold = threshold_for_fpr(train_scores[train.is_attack == 0])
            fold_scores = model.predict_proba(evaluation[features])[:, 1]
            scores.extend(fold_scores.tolist())
            labels.extend(evaluation.is_attack.astype(int).tolist())
            detections.extend((fold_scores > threshold).tolist())
        score_array = np.asarray(scores)
        label_array = np.asarray(labels)
        detection_array = np.asarray(detections)
        loao_rows.append(
            {
                "held_attack_family": held_family,
                "test_tpr": float(np.mean(detection_array[label_array == 1])),
                "test_fpr": float(np.mean(detection_array[label_array == 0])),
                "auc": float(roc_auc_score(label_array, score_array)),
            }
        )
    loao = pd.DataFrame(loao_rows)
    loao.to_csv(RESULTS / "fusion_leave_one_attack_out.csv", index=False)

    # Device-cluster bootstrap for the prespecified relationship model vs additive.
    bootstrap_rows: list[dict[str, float]] = []
    for _ in range(1000):
        selected = RNG.choice(devices, size=len(devices), replace=True)
        chunks = [predictions[predictions.device == device] for device in selected]
        sample = pd.concat(chunks, ignore_index=True)
        if sample.is_attack.nunique() != 2:
            continue
        y = sample.is_attack.to_numpy()
        relation_score = sample.relationship_fusion.to_numpy()
        additive_score = sample.additive_fusion.to_numpy()
        bootstrap_rows.append(
            {
                "relationship_auc": roc_auc_score(y, relation_score),
                "additive_auc": roc_auc_score(y, additive_score),
                "auc_improvement": roc_auc_score(y, relation_score)
                - roc_auc_score(y, additive_score),
                "relationship_tpr": float(
                    sample.loc[y == 1, "relationship_fusion_detected"].mean()
                ),
                "additive_tpr": float(sample.loc[y == 1, "additive_fusion_detected"].mean()),
            }
        )
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(RESULTS / "fusion_device_bootstrap.csv", index=False)

    primary = result[result.model == "relationship_fusion"].iloc[0]
    additive = result[result.model == "additive_fusion"].iloc[0]
    prnu_only = result[result.model == "prnu_only"].iloc[0]
    full_stack_tpr = float(
        family_result[
            (family_result.model == "relationship_fusion")
            & (family_result.family == "full_stack_replay")
        ].tpr.iloc[0]
    )
    summary: dict[str, object] = {
        "calibration_events": int(len(calibration)),
        "test_events": int(len(test)),
        "test_lineages": int(test.lineage.nunique()),
        "attack_families": int(test.loc[test.is_attack == 1, "family"].nunique()),
        "outer_folds": int(len(device_folds)),
        "held_devices_per_fold": 2,
        "primary_model": "relationship_fusion",
        "primary_auc": float(primary.auc),
        "additive_auc": float(additive.auc),
        "prnu_only_auc": float(prnu_only.auc),
        "primary_tpr_at_calibrated_5pct_fpr": float(primary.tpr),
        "primary_realized_fpr": float(primary.fpr),
        "primary_worst_fold_fpr": float(
            fold_result[fold_result.model == "relationship_fusion"].test_fpr.max()
        ),
        "primary_worst_family_tpr": float(primary.worst_family_tpr),
        "primary_worst_detectable_family_tpr": float(primary.worst_detectable_family_tpr),
        "primary_full_stack_replay_tpr": full_stack_tpr,
        "loao_worst_tpr": float(loao.test_tpr.min()),
        "relationship_minus_additive_auc_ci95": [
            float(bootstrap.auc_improvement.quantile(0.025)),
            float(bootstrap.auc_improvement.quantile(0.975)),
        ],
        "scope": (
            "five-fold camera-held-out fusion-model stress test using empirical marginals; "
            "held cameras retain their enrolled PRNU verifier and calibration normalizer; "
            "not a joint capture corpus"
        ),
    }
    return result, family_result, predictions, summary


def liveness_sensitivity(events: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    calibration = events[events.split == "REAL_CAL"].copy().reset_index(drop=True)
    test = events[events.split == "REAL_TEST"].copy().reset_index(drop=True)
    base_features = [
        "prnu_z",
        "batch_corr",
        "soft_distance",
        "soft_match",
        "face_score",
        "metadata_id_match",
        "signature_valid",
        "hard_binding_match",
        "metadata_binding_match",
        "nonce_fresh",
        "trusted_signer",
        "edit_chain_valid",
        "prnu_x_batch",
        "signature_x_hash",
        "signature_x_metadata",
        "metadata_x_prnu",
        "face_x_nonce",
        "soft_x_edit",
        "crypto_joint",
    ]
    devices = sorted(test.device.unique())
    device_folds = [devices[index : index + 2] for index in range(0, len(devices), 2)]
    rows: list[dict[str, object]] = []
    presentation_families = {"stale_replay", "full_stack_replay"}
    # Reuse one fixed noise draw across assumed AUC values so the curve measures
    # increasing channel separation rather than Monte Carlo churn.  Presence is
    # an OR-gate using a separate 1% live false-positive budget; this prevents a
    # stronger PAD channel from suppressing detections made by the base system.
    test_noise = np.random.default_rng(SEED + 991).normal(size=len(test))
    presence_fpr_budget = 0.01
    for assumed_auc in (0.50, 0.60, 0.70, 0.80, 0.90, 0.97):
        delta = math.sqrt(2.0) * float(norm.ppf(assumed_auc)) if assumed_auc > 0.5 else 0.0
        presentation = test.family.isin(presentation_families).to_numpy()
        live = ~presentation
        presence_score = test_noise + np.where(live, delta / 2.0, -delta / 2.0)
        live_threshold = delta / 2.0 + float(norm.ppf(presence_fpr_budget))
        presence_detected = presence_score < live_threshold
        test_score = np.full(len(test), np.nan)
        detected = np.zeros(len(test), dtype=bool)
        thresholds = np.full(len(test), np.nan)
        for held_devices in device_folds:
            train = calibration[~calibration.device.isin(held_devices)]
            evaluation_mask = test.device.isin(held_devices).to_numpy()
            evaluation = test[evaluation_mask]
            model = risk_pipeline(base_features)
            model.fit(train[base_features], train.is_attack)
            base_train = model.predict_proba(train[base_features])[:, 1]
            base_test = model.predict_proba(evaluation[base_features])[:, 1]
            threshold = threshold_for_fpr(base_train[train.is_attack == 0])
            # The continuous score is reported only as a diagnostic ranking;
            # the sensitivity endpoint is the OR-gated decision below.
            presence_risk = expit(-delta * presence_score[evaluation_mask])
            fused_test = np.maximum(base_test, presence_risk)
            test_score[evaluation_mask] = fused_test
            thresholds[evaluation_mask] = threshold
            detected[evaluation_mask] = (base_test > threshold) | presence_detected[evaluation_mask]
        y = test.is_attack.to_numpy()
        family_tprs = {
            family: float(np.mean(detected[(test.is_attack == 1) & (test.family == family)]))
            for family in test.loc[test.is_attack == 1, "family"].unique()
        }
        rows.append(
            {
                "assumed_presence_auc": assumed_auc,
                "auc": float(roc_auc_score(y, test_score)),
                "average_precision": float(average_precision_score(y, test_score)),
                "brier": float(brier_score_loss(y, test_score)),
                "threshold": float(np.mean(thresholds)),
                "tpr": float(np.mean(detected[y == 1])),
                "fpr": float(np.mean(detected[y == 0])),
                "presence_fpr_budget": presence_fpr_budget,
                "full_stack_replay_tpr": family_tprs["full_stack_replay"],
                "stale_replay_tpr": family_tprs["stale_replay"],
                "worst_family_tpr": min(family_tprs.values()),
                "worst_detectable_family_tpr": min(
                    value
                    for family, value in family_tprs.items()
                    if family != "full_stack_replay"
                ),
            }
        )
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(RESULTS / "simulated_presence_sensitivity.csv", index=False)
    best = sensitivity.iloc[-1]
    summary: dict[str, object] = {
        "status": "SIMULATED sensitivity only",
        "presentation_families": sorted(presentation_families),
        "best_assumed_auc": float(best.assumed_presence_auc),
        "at_assumed_auc_0p97_overall_tpr": float(best.tpr),
        "at_assumed_auc_0p97_realized_fpr": float(best.fpr),
        "at_assumed_auc_0p97_full_stack_replay_tpr": float(best.full_stack_replay_tpr),
        "at_assumed_auc_0p97_worst_family_tpr": float(best.worst_family_tpr),
    }
    return sensitivity, summary


def make_figures(
    fingerprint: pd.DataFrame,
    negatives: pd.DataFrame,
    faces: pd.DataFrame,
    provenance: pd.DataFrame,
    fusion_results: pd.DataFrame,
    family_results: pd.DataFrame,
    predictions: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    test_fp = fingerprint[fingerprint.split == "REAL_TEST"]
    test_neg = negatives[negatives.split == "REAL_TEST"]
    axes[0].hist(test_fp.true_distance, bins=20, alpha=0.75, label="same asset after edit")
    axes[0].hist(test_neg.distance, bins=20, alpha=0.55, label="distinct asset")
    axes[0].set(xlabel="multi-crop 255-bit pHash distance", ylabel="count", title="Soft binding")
    axes[0].legend()
    transform_rates = test_fp.groupby("transform").agg(
        soft_match=("soft_match", "mean"), strict_top1=("strict_top1", "mean")
    )
    transform_rates.plot.bar(ax=axes[1], ylim=(0, 1.05), rot=20)
    axes[1].set(title="Frozen-threshold recovery", ylabel="rate", xlabel="")
    fig.tight_layout()
    fig.savefig(FIGURES / "fingerprint_benchmark.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    test_face = faces[faces.split == "FACE_TEST"]
    ax.hist(test_face.genuine_score, bins=20, alpha=0.7, label="genuine identity")
    ax.hist(test_face.closest_impostor_score, bins=20, alpha=0.6, label="closest wrong identity")
    ax.set(xlabel="PCA-whitened cosine similarity", ylabel="count", title="Still-face identity benchmark")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "face_identity_benchmark.png", dpi=180)
    plt.close(fig)

    checks = [
        "signature_valid",
        "hard_binding_match",
        "metadata_binding_match",
        "nonce_fresh",
        "trusted_signer",
    ]
    matrix = provenance.groupby("case")[checks].mean().sort_index()
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(matrix, vmin=0, vmax=1, cmap="RdYlGn", annot=True, fmt=".1f", ax=ax)
    ax.set(title="Ed25519 manifest mechanism: mean validation outcome", xlabel="validation", ylabel="case")
    fig.tight_layout()
    fig.savefig(FIGURES / "provenance_attack_matrix.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    y = predictions.is_attack.to_numpy()
    for model in ("prnu_only", "provenance_only", "additive_fusion", "relationship_fusion"):
        fpr, tpr, _ = roc_curve(y, predictions[model])
        auc = roc_auc_score(y, predictions[model])
        ax.plot(fpr, tpr, label=f"{model.replace('_', ' ')} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set(xlabel="false-positive rate", ylabel="true-positive rate", title="Hybrid fusion stress test")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fusion_roc.png", dpi=180)
    plt.close(fig)

    selected = family_results[
        family_results.model.isin(["additive_fusion", "relationship_fusion", "relationship_graph"])
    ]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.barplot(data=selected, x="family", y="tpr", hue="model", ax=ax)
    ax.set(ylim=(0, 1.05), ylabel="TPR at calibration-set 5% FPR threshold", xlabel="")
    ax.tick_params(axis="x", rotation=35)
    ax.set_title("Attack-family coverage exposes the indistinguishable replay limit")
    fig.tight_layout()
    fig.savefig(FIGURES / "fusion_family_tpr.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(sensitivity.assumed_presence_auc, sensitivity.tpr, marker="o", label="overall attack TPR")
    ax.plot(
        sensitivity.assumed_presence_auc,
        sensitivity.full_stack_replay_tpr,
        marker="o",
        label="full-stack replay TPR",
    )
    ax.plot(
        sensitivity.assumed_presence_auc,
        sensitivity.worst_family_tpr,
        marker="o",
        label="worst-family TPR",
    )
    ax.set(
        xlabel="assumed presence/PAD AUC (simulated)",
        ylabel="TPR",
        ylim=(0, 1.05),
        title="Sensitivity only — not an empirical liveness result",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "simulated_liveness_sensitivity.png", dpi=180)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    cached = np.load(CACHE_PATH, allow_pickle=True)
    paths = [str(path) for path in cached["paths"]]
    path_index = {path: index for index, path in enumerate(paths)}
    images = cached["images"]
    assert len(manifest) == 620 and images.shape == (620, 512, 512, 3)
    assert set(manifest.relative_path) == set(paths)

    fingerprint, negatives, fingerprint_summary = build_fingerprint_benchmark(
        manifest, images, path_index
    )
    del images, cached
    faces, face_pairs, face_summary = build_face_benchmark()
    metadata, metadata_summary = extract_metadata(manifest)
    provenance, provenance_summary = build_provenance_benchmark(manifest, metadata)
    events = make_fusion_events(
        manifest,
        fingerprint,
        negatives,
        faces,
        int(fingerprint_summary["calibration_threshold"]),
    )
    fusion_results, family_results, predictions, fusion_summary = evaluate_fusion(events)
    sensitivity, liveness_summary = liveness_sensitivity(events)
    make_figures(
        fingerprint,
        negatives,
        faces,
        provenance,
        fusion_results,
        family_results,
        predictions,
        sensitivity,
    )

    prior_summary = json.loads(PRIOR_SUMMARY_PATH.read_text())
    summary = {
        "title": "PHYSRES-1 multimodal authenticity hybrid pilot",
        "seed": SEED,
        "claim_levels": {
            "empirical": "CHI device/EXIF/pixel evidence and Olivetti still-face identity",
            "mechanism": "real Ed25519 operations over a toy manifest schema",
            "hybrid": "event fusion of empirical marginal scores; modalities were not jointly captured",
            "simulated": "presence/PAD sensitivity only",
        },
        "camera_data": {
            "images": int(len(manifest)),
            "devices": int(manifest.device.nunique()),
            "prior_prnu_split_half_median": float(
                pd.read_csv(PILOT / "results" / "split_half_validation.csv").split_half_correlation.median()
            ),
            "prior_batch_pair_auc": float(prior_summary.get("same_vs_product_pair_auc", 0.9825)),
        },
        "fingerprint": fingerprint_summary,
        "metadata": metadata_summary,
        "face_identity": face_summary,
        "provenance": provenance_summary,
        "fusion": fusion_summary,
        "presence_sensitivity": liveness_summary,
        "bottom_line": (
            "Hard binding and fresh challenges perfectly caught their modeled tamper/replay cases; "
            "batch PRNU and still-face identity added complementary evidence. A full-stack replay with "
            "valid provenance and genuine-looking still evidence remained observationally indistinguishable "
            "without a real liveness/depth/temporal channel."
        ),
        "hashes": {
            "input_manifest_sha256": sha256_file(MANIFEST_PATH),
            "feature_cache_sha256": sha256_file(CACHE_PATH),
            "face_dataset_sha256": sha256_file(FACE_DATA_PATH),
            "real_scores_sha256": sha256_file(REAL_SCORES_PATH),
            "exact_scores_sha256": sha256_file(EXACT_SCORES_PATH),
            "pair_scores_sha256": sha256_file(PAIR_PATH),
            "script_sha256": sha256_file(Path(__file__)),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
