#!/usr/bin/env python3
"""Run the attached PHYSRES6 pair-moment experiment on the PHYSRES1 cache.

The PHYSRES1 cache stores residuals and source paths, while the attached
experiment expects residuals plus explicit ``device`` and ``split`` arrays.
This adapter reconstructs those arrays from the cache-pinned manifest, applies
the leakage-safe role mapping below, validates the inputs, and calls the
attached experiment without changing its calculations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

import physres6_pair_moment as experiment


EXPECTED_RUNNER_SHA256 = "7122cb83911be23e93773892c14efb6339db79af6a139bcf0f9156faf743d190"
EXPECTED_CACHE_SHA256 = "9ca7e72f802fae492db7345852fd01ef6419c1947839579454c091cde427c584"
EXPECTED_MANIFEST_SHA256 = "074b611b1fa57f0feca8e2f11e7de1005d7627615051a4794321929fa2f2dfba"

ROLE_TO_SPLIT = {
    "VERIFIER_PRIVATE": "enroll",
    "REAL_TEST": "test",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_int_csv(value: str) -> list[int]:
    return [int(item) for item in value.split(",")]


def parse_float_csv(value: str) -> list[float]:
    return [float(item) for item in value.split(",")]


def load_physres1(cache_path: Path, manifest_path: Path):
    cache_sha256 = sha256_file(cache_path)
    manifest_sha256 = sha256_file(manifest_path)
    if cache_sha256 != EXPECTED_CACHE_SHA256:
        raise ValueError(f"Unexpected PHYSRES1 cache SHA-256: {cache_sha256}")
    if manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Unexpected PHYSRES1 manifest SHA-256: {manifest_sha256}")

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required_columns = {"device", "split", "relative_path"}
    if not rows or not required_columns.issubset(rows[0]):
        raise ValueError(f"Manifest must contain columns {sorted(required_columns)}")

    with np.load(cache_path, allow_pickle=False) as archive:
        required_keys = {"signature", "paths", "residuals"}
        if not required_keys.issubset(archive.files):
            raise ValueError(f"Cache is missing keys {sorted(required_keys - set(archive.files))}")

        signature = str(archive["signature"].item())
        cache_paths = np.asarray(archive["paths"]).astype(str)
        manifest_paths = np.asarray([row["relative_path"] for row in rows], dtype=str)
        if signature != manifest_sha256:
            raise ValueError("Cache signature does not match the manifest SHA-256")
        if not np.array_equal(cache_paths, manifest_paths):
            raise ValueError("Cache paths do not exactly match manifest order")

        selected_indices = np.asarray(
            [i for i, row in enumerate(rows) if row["split"] in ROLE_TO_SPLIT],
            dtype=np.int64,
        )
        residuals_all = archive["residuals"]
        if residuals_all.ndim != 3 or residuals_all.shape[0] != len(rows):
            raise ValueError(
                f"Unexpected residual shape {residuals_all.shape}; expected [manifest rows, H, W]"
            )
        residual_shape_all = [int(v) for v in residuals_all.shape]
        residual_dtype_all = str(residuals_all.dtype)
        residuals = np.array(residuals_all[selected_indices], dtype=np.float32, copy=True)

    selected_rows = [rows[int(i)] for i in selected_indices]
    devices = np.asarray([row["device"] for row in selected_rows], dtype=str)
    splits = np.asarray([ROLE_TO_SPLIT[row["split"]] for row in selected_rows], dtype=str)

    if not np.isfinite(residuals).all():
        raise ValueError("Selected residuals contain NaN or infinity")
    expected_devices = [f"IC_{number}" for number in range(190, 200)]
    if sorted(set(devices)) != expected_devices:
        raise ValueError(f"Unexpected device set: {sorted(set(devices))}")
    counts = Counter(zip(devices.tolist(), splits.tolist()))
    expected_counts = {
        (device, split): expected
        for device in expected_devices
        for split, expected in (("enroll", 20), ("test", 8))
    }
    if counts != Counter(expected_counts):
        raise ValueError(f"Unexpected selected counts: {dict(sorted(counts.items()))}")

    metadata = {
        "cache_sha256": cache_sha256,
        "cache_bytes": cache_path.stat().st_size,
        "manifest_sha256": manifest_sha256,
        "embedded_cache_signature": signature,
        "cache_keys": sorted(archive.files),
        "cache_residual_shape": residual_shape_all,
        "cache_residual_dtype": residual_dtype_all,
        "selected_residual_shape": [int(v) for v in residuals.shape],
        "selected_residual_dtype": str(residuals.dtype),
        "selected_all_finite": True,
        "selected_count": int(len(residuals)),
        "selected_device_count": len(expected_devices),
        "per_device_counts": {
            device: {"enroll": counts[(device, "enroll")], "test": counts[(device, "test")]}
            for device in expected_devices
        },
    }
    return residuals, devices, splits, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("/Users/rick/Downloads/physres1_pilot/results/feature_cache.npz"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/Users/rick/Downloads/physres1_pilot/data/chi_iso_subset_manifest.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Users/rick/Downloads/physres6_pair_moment_physres1"),
    )
    parser.add_argument("--Ns", default="16,32,64,128")
    parser.add_argument("--fracs", default="0.25,0.5,0.75")
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cache_path = args.cache.resolve()
    manifest_path = args.manifest.resolve()
    output_path = args.out.resolve()
    runner_path = Path(experiment.__file__).resolve()
    adapter_path = Path(__file__).resolve()
    extractor_path = Path(
        "/Users/rick/Downloads/physres1_pilot/vendor/prnu-python/prnu/functions.py"
    )

    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    runner_sha256 = sha256_file(runner_path)
    if runner_sha256 != EXPECTED_RUNNER_SHA256:
        raise ValueError(f"Attached runner changed; SHA-256 is {runner_sha256}")

    Ns = parse_int_csv(args.Ns)
    fracs = parse_float_csv(args.fracs)
    residuals, devices, splits, input_metadata = load_physres1(cache_path, manifest_path)
    print(
        "validated PHYSRES1 selection:",
        input_metadata["selected_count"],
        "residuals across",
        input_metadata["selected_device_count"],
        "devices",
    )

    experiment.run(
        residuals,
        devices,
        splits,
        Ns,
        fracs,
        args.draws,
        args.boot,
        args.seed,
        str(output_path),
    )

    results_path = output_path / "physres6_results.json"
    figure_path = output_path / "physres6_pair_moment.png"
    if not results_path.is_file() or not figure_path.is_file():
        raise RuntimeError("Experiment did not create both expected artifacts")
    with results_path.open(encoding="utf-8") as handle:
        results = json.load(handle)

    results["provenance"] = {
        "analysis_status": "retrospective exploratory reuse; not independent confirmation",
        "runner_path": str(runner_path),
        "runner_sha256": runner_sha256,
        "adapter_path": str(adapter_path),
        "adapter_sha256": sha256_file(adapter_path),
        "cache_path": str(cache_path),
        "manifest_path": str(manifest_path),
        "input_validation": input_metadata,
        "role_mapping": ROLE_TO_SPLIT,
        "excluded_manifest_roles": sorted(
            {
                row_role
                for row_role in (
                    "ATTACKER_PUBLIC",
                    "REAL_PILOT",
                    "REAL_CAL",
                    "HOST_PILOT",
                    "HOST_CAL",
                    "HOST_TEST",
                )
            }
        ),
        "run_config": {
            "Ns": Ns,
            "fracs": fracs,
            "draws": args.draws,
            "device_bootstrap_replicates": args.boot,
            "seed": args.seed,
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
        },
        "current_local_extractor_path": str(extractor_path),
        "current_local_extractor_sha256": sha256_file(extractor_path),
        "interpretation_caveats": [
            "REAL_TEST was analyzed previously, so this is not a prospective or preregistered test.",
            "The data are a 10-camera Nikon D90 CHI ISO/chart pilot with 8 held-out test images per camera.",
            "The runner forms each reference by a plain mean of cached residuals, unlike PHYSRES1's original aligned fingerprint estimator.",
            "Cross-device scoring uses one rotating wrong-camera reference per test image, not all nine wrong cameras.",
            "TV_same_vs_cross is 0.5 L1 between empirical integer-score histograms; it is not generally equal to a single-threshold TPR-FPR gap.",
            "Sign agreement is not guaranteed to have marginal chance 1/2 without explicit sign balancing; zero-valued cells can also affect ties.",
            "The cache signature pins the manifest and path order, but does not cryptographically pin extractor code or parameters.",
            "Device-bootstrap intervals use only 10 devices and should be treated as pilot-scale uncertainty estimates.",
        ],
    }
    temporary_path = results_path.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
    temporary_path.replace(results_path)

    print("final results sha256", sha256_file(results_path))
    print("figure sha256", sha256_file(figure_path))


if __name__ == "__main__":
    main()
