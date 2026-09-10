"""Verify every imported PHYSRES file against the original SHA-256 inventory."""

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    inventory = json.loads((root / "archive_inventory.json").read_text())
    failures = []
    for record in inventory["files"]:
        path = root / record["path"]
        if not path.is_file():
            failures.append((record["path"], "missing; run git lfs pull if necessary"))
            continue
        if path.stat().st_size != record["bytes"]:
            failures.append((record["path"], "size differs; check Git LFS checkout"))
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != record["sha256"]:
            failures.append((record["path"], "SHA-256 differs"))
    for path, reason in failures:
        print(f"FAIL {path}: {reason}")
    print(f"Verified {len(inventory['files']) - len(failures)}/{len(inventory['files'])} imported files")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
