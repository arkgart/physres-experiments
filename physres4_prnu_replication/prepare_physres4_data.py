#!/usr/bin/env python3
"""Resolve, checksum-pin, and download the locked PHYSRES4 PRNU-Bench subset.

This script does not score any image.  It reads the already locked cohort and
selection rules, resolves exact payload metadata at the pinned repository
revision, writes the manifest, and then downloads only those payloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "locked_replication_config.json"
DATA_ROOT = ROOT / "data" / "prnu_bench_20"
MANIFEST_PATH = DATA_ROOT / "manifest.json"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def resolve_manifest() -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    api = HfApi()
    files: list[dict[str, Any]] = []
    for sensor in dataset["confirmatory_sensors"]:
        for view, role, count in (
            ("view_1", "reference", int(dataset["reference_files_per_sensor"])),
            ("view_2", "query", int(dataset["query_files_per_sensor"])),
        ):
            entries = list(
                api.list_repo_tree(
                    dataset["id"],
                    path_in_repo=f"{sensor}/{view}",
                    recursive=False,
                    expand=True,
                    revision=dataset["revision"],
                    repo_type="dataset",
                    token=False,
                )
            )
            pngs = sorted(
                (entry for entry in entries if str(getattr(entry, "path", "")).endswith(".png")),
                key=lambda entry: str(entry.path),
            )
            if len(pngs) < count:
                raise RuntimeError(f"{sensor}/{view} has {len(pngs)} PNG files, expected >= {count}")
            for position, entry in enumerate(pngs[:count]):
                lfs = getattr(entry, "lfs", None)
                if lfs is None or not getattr(lfs, "sha256", None):
                    raise RuntimeError(f"Missing expanded LFS metadata for {entry.path}")
                files.append(
                    {
                        "sensor": sensor,
                        "view": view,
                        "role": role,
                        "position": position,
                        "repo_path": str(entry.path),
                        "local_path": str(entry.path),
                        "bytes": int(entry.size),
                        "sha256": str(lfs.sha256),
                    }
                )
    expected = len(dataset["confirmatory_sensors"]) * (
        int(dataset["reference_files_per_sensor"]) + int(dataset["query_files_per_sensor"])
    )
    if len(files) != expected:
        raise AssertionError((len(files), expected))
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "locked_config_path": str(CONFIG_PATH),
        "locked_config_sha256": sha256_file(CONFIG_PATH),
        "dataset_id": dataset["id"],
        "dataset_revision": dataset["revision"],
        "license": dataset["license"],
        "selection_rule": dataset["selection_rule"],
        "claim_boundary": dataset["claim_boundary"],
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }


def download_and_verify(manifest: dict[str, Any]) -> None:
    for index, entry in enumerate(manifest["files"], start=1):
        target = DATA_ROOT / entry["local_path"]
        if not target.is_file() or target.stat().st_size != entry["bytes"] or sha256_file(target) != entry["sha256"]:
            downloaded = Path(
                hf_hub_download(
                    repo_id=manifest["dataset_id"],
                    filename=entry["repo_path"],
                    repo_type="dataset",
                    revision=manifest["dataset_revision"],
                    local_dir=DATA_ROOT,
                    token=False,
                )
            )
            if downloaded.resolve() != target.resolve():
                raise RuntimeError(f"Unexpected local target for {entry['repo_path']}: {downloaded}")
        if target.stat().st_size != entry["bytes"]:
            raise RuntimeError(f"Byte mismatch: {target}")
        actual = sha256_file(target)
        if actual != entry["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch: {target}: {actual}")
        print(f"verified {index:03d}/{len(manifest['files']):03d} {entry['repo_path']}", flush=True)


def verify_local(manifest: dict[str, Any]) -> None:
    failures = []
    for entry in manifest["files"]:
        target = DATA_ROOT / entry["local_path"]
        if not target.is_file():
            failures.append(f"missing:{entry['local_path']}")
        elif target.stat().st_size != entry["bytes"]:
            failures.append(f"bytes:{entry['local_path']}")
        elif sha256_file(target) != entry["sha256"]:
            failures.append(f"sha256:{entry['local_path']}")
    if failures:
        raise RuntimeError("Payload verification failures: " + ", ".join(failures[:10]))
    print(f"local verification: PASS ({len(manifest['files'])} files, {manifest['total_bytes']} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        verify_local(manifest)
        return
    manifest = resolve_manifest()
    atomic_json(MANIFEST_PATH, manifest)
    print(f"locked input manifest: {MANIFEST_PATH}")
    print(f"files={manifest['file_count']} bytes={manifest['total_bytes']}")
    if not args.manifest_only:
        download_and_verify(manifest)
        verify_local(manifest)


if __name__ == "__main__":
    main()
