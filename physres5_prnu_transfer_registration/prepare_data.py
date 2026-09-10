#!/usr/bin/env python3
"""Resolve, checksum-pin, and download one PHYSRES5 PRNU-Bench cohort.

The exact repository entries for both cohorts can be resolved before any
development scoring.  Sealed-test pixel download is refused until the
development choices artifact exists and pins the locked configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "locked_config.json"
SUPPORT_ROOT = Path("/Users/rick/Downloads/physres3_prnu_heat_transfer/data/prnu_bench/support")
METADATA_PATH = SUPPORT_ROOT / "metadata.csv"
TEST_DEVICES_PATH = SUPPORT_ROOT / "test_devices.npy"
FROZEN_CHOICES_PATH = ROOT / "artifacts" / "frozen_dev_choices.json"
SEALED_OPEN_RECEIPT_PATH = ROOT / "artifacts" / "sealed_test_open_receipt.json"
USER_AGENT = "PHYSRES5-reproducible-research/1.0"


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


def fetch_json(url: str, attempts: int = 4) -> Any:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            last = error
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"Could not resolve {url}: {last}")


def download(url: str, destination: Path, expected_bytes: int, expected_sha256: str) -> None:
    if destination.is_file():
        if destination.stat().st_size == expected_bytes and sha256_file(destination) == expected_sha256:
            return
        raise RuntimeError(f"Existing payload fails the pinned digest: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    last: Exception | None = None
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
            if temporary.stat().st_size != expected_bytes:
                raise RuntimeError(
                    f"Byte mismatch for {destination}: {temporary.stat().st_size} != {expected_bytes}"
                )
            actual = sha256_file(temporary)
            if actual != expected_sha256:
                raise RuntimeError(f"SHA-256 mismatch for {destination}: {actual} != {expected_sha256}")
            os.replace(temporary, destination)
            return
        except (OSError, urllib.error.URLError, RuntimeError) as error:
            last = error
            if temporary.exists():
                temporary.unlink()
            if attempt + 1 < 4:
                time.sleep(2**attempt)
    raise RuntimeError(f"Could not download {url}: {last}")


def validate_support(config: dict[str, Any]) -> tuple[pd.DataFrame, set[str]]:
    if sha256_file(METADATA_PATH) != config["dataset"]["support_metadata_sha256"]:
        raise RuntimeError("Official metadata checksum changed")
    if sha256_file(TEST_DEVICES_PATH) != config["dataset"]["support_test_devices_sha256"]:
        raise RuntimeError("Official test-device checksum changed")
    metadata = pd.read_csv(METADATA_PATH).drop_duplicates("Image Path").copy()
    metadata["device"] = metadata["Image Path"].str.split("/").str[0]
    test_devices = set(map(str, np.load(TEST_DEVICES_PATH, allow_pickle=True).tolist()))
    return metadata, test_devices


def expected_paths(config: dict[str, Any], split: str, metadata: pd.DataFrame, test_devices: set[str]) -> list[dict[str, Any]]:
    key = "development_devices" if split == "development" else "sealed_test_devices"
    devices = list(config["dataset"][key])
    rows: list[dict[str, Any]] = []
    for device in devices:
        device_rows = metadata[metadata.device.eq(device)]
        if device_rows.empty:
            raise RuntimeError(f"Missing metadata for {device}")
        models = set(device_rows["Device Model"])
        types = set(device_rows["Device Type"])
        if models != {config["dataset"]["device_model"]} or types != {config["dataset"]["device_type"]}:
            raise RuntimeError(f"Unexpected metadata for {device}: {models}, {types}")
        if split == "development" and device in test_devices:
            raise RuntimeError(f"Development device is in official test list: {device}")
        if split == "sealed_test" and device not in test_devices:
            raise RuntimeError(f"Sealed-test device is outside official test list: {device}")
        for view, role, count in (
            ("view_1", "reference", int(config["dataset"]["reference_files_per_device"])),
            ("view_2", "query", int(config["dataset"]["query_files_per_device"])),
        ):
            candidates = sorted(
                path for path in device_rows["Image Path"].tolist() if path.startswith(f"{device}/{view}/")
            )
            if len(candidates) < count:
                raise RuntimeError(f"Only {len(candidates)} {view} files for {device}")
            for position, path in enumerate(candidates[:count]):
                rows.append(
                    {
                        "split": split,
                        "sensor": device,
                        "device_model": config["dataset"]["device_model"],
                        "view": view,
                        "role": role,
                        "position": position,
                        "repo_path": path,
                    }
                )
    return rows


def resolve_entries(config: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    revision = config["dataset"]["revision"]
    needed = {row["repo_path"] for row in rows}
    by_path: dict[str, dict[str, Any]] = {}
    directories = sorted({str(Path(path).parent) for path in needed})
    for index, directory in enumerate(directories, start=1):
        url = (
            f"https://huggingface.co/api/datasets/{config['dataset']['id']}/tree/"
            f"{revision}/{directory}?recursive=true&expand=false&limit=1000"
        )
        entries = fetch_json(url)
        for entry in entries:
            if entry.get("type") == "file" and entry.get("path") in needed:
                lfs = entry.get("lfs") or {}
                sha = str(lfs.get("oid", ""))
                size = int(lfs.get("size", entry.get("size", -1)))
                if len(sha) != 64 or size <= 0:
                    raise RuntimeError(f"Missing LFS digest/size for {entry.get('path')}")
                by_path[str(entry["path"])] = {
                    "bytes": size,
                    "sha256": sha,
                    "git_oid": str(entry.get("oid", "")),
                    "xet_hash": str(entry.get("xetHash", "")),
                }
        print(f"resolved directory {index:02d}/{len(directories):02d} {directory}", flush=True)
    missing = sorted(needed - set(by_path))
    if missing:
        raise RuntimeError(f"Pinned repository entries missing: {missing}")
    output = []
    for row in rows:
        record = dict(row)
        record.update(by_path[row["repo_path"]])
        record["url"] = (
            f"https://huggingface.co/datasets/{config['dataset']['id']}/resolve/"
            f"{revision}/{row['repo_path']}?download=true"
        )
        record["local_path"] = row["repo_path"]
        output.append(record)
    return output


def build_manifest(config: dict[str, Any], split: str) -> dict[str, Any]:
    metadata, test_devices = validate_support(config)
    rows = expected_paths(config, split, metadata, test_devices)
    entries = resolve_entries(config, rows)
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": split,
        "dataset_id": config["dataset"]["id"],
        "dataset_revision": config["dataset"]["revision"],
        "locked_config_sha256": sha256_file(CONFIG_PATH),
        "selection_rule": config["dataset"]["selection_rule"],
        "file_count": len(entries),
        "total_bytes": sum(int(item["bytes"]) for item in entries),
        "files": entries,
    }


def validate_image(path: Path, config: dict[str, Any]) -> None:
    with Image.open(path) as image:
        image.load()
        expected_size = (int(config["analysis_canvas"]["width"]), int(config["analysis_canvas"]["height"]))
        if image.size != expected_size or image.mode != config["analysis_canvas"]["mode"]:
            raise RuntimeError(f"Unexpected image geometry/mode for {path}: {image.size}, {image.mode}")


def require_frozen_choices(config: dict[str, Any]) -> None:
    if not FROZEN_CHOICES_PATH.is_file():
        raise RuntimeError("Refusing sealed-test pixel download before frozen_dev_choices.json exists")
    frozen = json.loads(FROZEN_CHOICES_PATH.read_text(encoding="utf-8"))
    if frozen.get("status") != "FROZEN_BEFORE_SEALED_TEST_PIXEL_DOWNLOAD":
        raise RuntimeError("Development choices are not marked frozen")
    if frozen.get("hashes", {}).get("locked_config_sha256") != sha256_file(CONFIG_PATH):
        raise RuntimeError("Locked configuration changed after development freeze")
    sealed_manifest = ROOT / "data" / "sealed_test" / "manifest.json"
    experiment_script = ROOT / "experiment.py"
    if frozen.get("hashes", {}).get("sealed_test_manifest_sha256") != sha256_file(sealed_manifest):
        raise RuntimeError("Sealed-test manifest changed after development freeze")
    if frozen.get("hashes", {}).get("experiment_script_sha256") != sha256_file(experiment_script):
        raise RuntimeError("Experiment implementation changed after development freeze")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["development", "sealed_test"])
    parser.add_argument("--resolve-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["protocol_status"] != "LOCKED_BEFORE_DEVELOPMENT_PIXEL_DOWNLOAD_AND_BEFORE_SEALED_TEST_SCORING":
        raise RuntimeError("Protocol is not locked")
    if args.split == "sealed_test" and not args.resolve_only:
        require_frozen_choices(config)
    split_root = ROOT / "data" / args.split
    manifest_path = split_root / "manifest.json"
    resolved = build_manifest(config, args.split)
    if manifest_path.is_file():
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if current != resolved:
            raise RuntimeError(f"Existing resolved manifest changed: {manifest_path}")
    else:
        atomic_json(manifest_path, resolved)
    print(f"manifest {manifest_path}", flush=True)
    print(f"files {resolved['file_count']} bytes {resolved['total_bytes']}", flush=True)
    if args.resolve_only:
        return
    if args.split == "sealed_test":
        anchor_fields = {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "status": "SEALED_TEST_OPENED_WITH_FROZEN_CHOICES",
            "frozen_dev_choices_sha256": sha256_file(FROZEN_CHOICES_PATH),
            "sealed_test_manifest_sha256": sha256_file(manifest_path),
            "locked_config_sha256": sha256_file(CONFIG_PATH),
        }
        if SEALED_OPEN_RECEIPT_PATH.exists():
            existing = json.loads(SEALED_OPEN_RECEIPT_PATH.read_text(encoding="utf-8"))
            if any(existing.get(key) != value for key, value in anchor_fields.items()):
                raise RuntimeError("Existing sealed-test open receipt disagrees with frozen inputs")
        else:
            anchor = dict(anchor_fields)
            anchor["opened_at_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_json(SEALED_OPEN_RECEIPT_PATH, anchor)
        print(f"sealed freeze anchor {SEALED_OPEN_RECEIPT_PATH}", flush=True)
    for index, item in enumerate(resolved["files"], start=1):
        path = split_root / item["local_path"]
        download(item["url"], path, int(item["bytes"]), item["sha256"])
        validate_image(path, config)
        print(f"payload {index:03d}/{len(resolved['files']):03d} {item['repo_path']}", flush=True)
    for item in resolved["files"]:
        path = split_root / item["local_path"]
        if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"Final payload verification failed: {path}")
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": args.split,
        "status": "PAYLOAD_VERIFIED",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(resolved["files"]),
        "total_bytes": int(resolved["total_bytes"]),
        "locked_config_sha256": sha256_file(CONFIG_PATH),
        "manifest_sha256": sha256_file(manifest_path),
        "frozen_dev_choices_sha256": (
            sha256_file(FROZEN_CHOICES_PATH) if args.split == "sealed_test" else None
        ),
        "sealed_test_open_receipt_sha256": (
            sha256_file(SEALED_OPEN_RECEIPT_PATH) if args.split == "sealed_test" else None
        ),
    }
    atomic_json(split_root / "download_receipt.json", receipt)
    print(f"verified {len(resolved['files'])} files", flush=True)


if __name__ == "__main__":
    main()
