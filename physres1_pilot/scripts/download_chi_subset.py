#!/usr/bin/env python3
"""Download the deterministic, resource-bounded CHI ISO pilot subset.

The full GitHub tree was fetched once from the official repository.  This
script sorts each device's ISO files by the preregistered PHYSRES1-v1 hash and
downloads the first 62 files for devices IC_190 through IC_199.  Downloads are
resumable and every file is recorded with its byte size and SHA-256 digest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path("/Users/rick/Downloads/physres1_pilot")
TREE_PATH = Path("/Users/rick/Downloads/tmp/chi-tree.json")
DATA_ROOT = ROOT / "data" / "chi_iso_subset"
MANIFEST_PATH = ROOT / "data" / "chi_iso_subset_manifest.csv"
DEVICES = [f"IC_{number}" for number in range(190, 200)]
FILES_PER_DEVICE = 62
SPLIT_SIZES = [
    ("VERIFIER_PRIVATE", 20),
    ("ATTACKER_PUBLIC", 16),
    ("REAL_PILOT", 4),
    ("REAL_CAL", 6),
    ("REAL_TEST", 8),
    ("HOST_PILOT", 4),
    ("HOST_CAL", 2),
    ("HOST_TEST", 2),
]
BASE_URL = "https://raw.githubusercontent.com/DIFLabUnisa/CHIDataset/main/"


def stable_key(relative_path: str) -> str:
    payload = f"PHYSRES1-v1|{relative_path}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_rows() -> list[dict[str, object]]:
    tree = json.loads(TREE_PATH.read_text(encoding="utf-8"))["tree"]
    rows: list[dict[str, object]] = []
    for device in DEVICES:
        entries = [
            item
            for item in tree
            if item.get("type") == "blob"
            and str(item.get("path", "")).startswith(f"{device}/iso/")
        ]
        entries.sort(key=lambda item: stable_key(str(item["path"])))
        entries = entries[:FILES_PER_DEVICE]
        if len(entries) != FILES_PER_DEVICE:
            raise RuntimeError(f"{device}: expected {FILES_PER_DEVICE} ISO files")
        split_labels: list[str] = []
        for label, count in SPLIT_SIZES:
            split_labels.extend([label] * count)
        for rank, (entry, split) in enumerate(zip(entries, split_labels, strict=True)):
            relative_path = str(entry["path"])
            rows.append(
                {
                    "device": device,
                    "split": split,
                    "rank": rank,
                    "relative_path": relative_path,
                    "stable_key": stable_key(relative_path),
                    "expected_bytes": int(entry["size"]),
                    "git_blob_sha1": str(entry["sha"]),
                }
            )
    return rows


def download(row: dict[str, object]) -> dict[str, object]:
    relative_path = str(row["relative_path"])
    destination = DATA_ROOT / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = int(row["expected_bytes"])
    if destination.exists() and destination.stat().st_size == expected:
        row["sha256"] = sha256_file(destination)
        row["download_status"] = "reused"
        return row

    temporary = destination.with_suffix(destination.suffix + ".part")
    url = BASE_URL + relative_path
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PHYSRES1-pilot/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    output.write(chunk)
            if temporary.stat().st_size != expected:
                raise IOError(
                    f"size mismatch for {relative_path}: {temporary.stat().st_size} != {expected}"
                )
            os.replace(temporary, destination)
            row["sha256"] = sha256_file(destination)
            row["download_status"] = "downloaded"
            return row
        except Exception as error:  # network retry boundary
            last_error = error
            if temporary.exists():
                temporary.unlink()
            time.sleep(2**attempt)
    raise RuntimeError(f"failed to download {relative_path}") from last_error


def main() -> None:
    rows = selected_rows()
    completed: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(download, row): row for row in rows}
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            completed.append(result)
            if index % 20 == 0 or index == len(rows):
                print(f"completed {index}/{len(rows)}", flush=True)

    completed.sort(key=lambda row: (str(row["device"]), int(row["rank"])))
    fieldnames = [
        "device",
        "split",
        "rank",
        "relative_path",
        "stable_key",
        "expected_bytes",
        "git_blob_sha1",
        "sha256",
        "download_status",
    ]
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(completed)
    total_bytes = sum(int(row["expected_bytes"]) for row in completed)
    print(f"manifest: {MANIFEST_PATH}")
    print(f"files: {len(completed)}; bytes: {total_bytes}")


if __name__ == "__main__":
    main()
