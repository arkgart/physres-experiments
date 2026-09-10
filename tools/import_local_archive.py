"""Import the original PHYSRES files without altering recorded research bytes.

Run once in an empty archive; writes an inventory and size-based LFS attributes.
This maintenance helper does not execute any experiment.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil


SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
             ".mplconfig", ".mplconfig-system", ".venv"}
PAPERS = [
    "deterministic_skeleton_finite_randomness (2).pdf",
    "shared_origin (6).pdf",
    "Backward_Heat_Before_the_Limit.pdf",
    "temporal_patterns_near_linear 2 (1).pdf",
    "backward_heat_hooke_ci_appendix.pdf",
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--attachments", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    destination = Path(__file__).resolve().parents[1]
    inventory_path = destination / "archive_inventory.json"
    if inventory_path.exists():
        parser.error("archive_inventory.json already exists; refusing to overwrite the archive")
    roots = sorted(p for p in source.iterdir()
                   if p.name.lower().startswith("physres") and p != destination)
    roots.append(source / "build_physres7_notebook.py")
    candidates = []
    excluded = []
    for root in roots:
        if root.is_file():
            candidates.append((root, Path(root.name)))
            continue
        for folder, directories, files in os.walk(root):
            for name in list(directories):
                if name in SKIP_DIRS:
                    excluded.append(str((Path(folder) / name).relative_to(source)) + "/")
                    directories.remove(name)
            for name in sorted(files):
                path = Path(folder) / name
                relative = path.relative_to(source)
                if name in {".DS_Store", ".git"} or name.endswith((".pyc", ".pyo")):
                    excluded.append(str(relative))
                    continue
                candidates.append((path, relative))
    for name in PAPERS:
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(path)
        candidates.append((path, Path("references") / name))
    candidates.append((source / "tmp" / "chi-tree.json", Path("tmp/chi-tree.json")))
    for repo in ("nearest_single_coin_reproducibility", "finite-conservation-cheatsheet"):
        root = source / repo
        for path in sorted(root.rglob("PHYSRES*")):
            if path.is_file() and ".git" not in path.parts:
                candidates.append((path, Path("historical_copies") / path.relative_to(source)))
    if args.attachments:
        for path in sorted(args.attachments.glob("pasted-text-*.txt")):
            candidates.append((path, Path("references/original_experiment_briefs") / path.name))
    records = []
    lfs_paths = []
    totals = Counter()
    for index, (original, relative) in enumerate(candidates, 1):
        if original.is_symlink():
            raise RuntimeError(f"Unexpected symlink requires review: {original}")
        target = destination / relative
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        before = original.stat()
        sha256 = digest(original)
        shutil.copy2(original, target)
        after = original.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source changed during import: {original}")
        if digest(target) != sha256:
            raise RuntimeError(f"Copy hash mismatch: {original}")
        lfs = before.st_size >= 1024**2 and target.suffix.lower() not in {".ipynb", ".html", ".pdf"}
        if lfs:
            lfs_paths.append(relative.as_posix())
        records.append({"path": relative.as_posix(), "source_path": str(original),
                        "bytes": before.st_size, "sha256": sha256, "git_lfs": lfs})
        totals[relative.parts[0]] += before.st_size
        if index % 2000 == 0:
            print(f"Copied and verified {index}/{len(candidates)} files", flush=True)
    inventory = {
        "schema_version": 1,
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(source),
        "file_count": len(records),
        "total_bytes": sum(record["bytes"] for record in records),
        "lfs_file_count": len(lfs_paths),
        "lfs_bytes_before_deduplication": sum(record["bytes"] for record in records if record["git_lfs"]),
        "bytes_by_top_level": dict(sorted(totals.items())),
        "excluded_transient_paths": sorted(excluded),
        "files": sorted(records, key=lambda record: record["path"]),
    }
    inventory_path.write_text(json.dumps(inventory, indent=2) + "\n")
    attributes = ["# Preserve original file bytes, including CRLF research manifests.",
                  "* -text", "# Imported files >=1 MiB, excluding notebooks, HTML and PDF."]
    attributes += [json.dumps("/" + path) + " filter=lfs diff=lfs merge=lfs -text" for path in sorted(lfs_paths)]
    (destination / ".gitattributes").write_text("\n".join(attributes) + "\n")
    print(json.dumps({key: value for key, value in inventory.items()
                      if key not in {"files", "excluded_transient_paths"}}, indent=2))


if __name__ == "__main__":
    main()
