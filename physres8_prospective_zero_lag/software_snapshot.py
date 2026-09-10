#!/usr/bin/env python3
"""Hash the PHYSRES8 software package without claiming a formal freeze."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FILES = [
    "study_config.yaml",
    "capture_protocol.md",
    "registration.py",
    "prnu_extractor.py",
    "physical_scorer.py",
    "generate_package.py",
    "validate_package.py",
    "analyze_results.py",
    "assets/PHYSRES8_four_color_registration_target.svg",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "software_snapshot.json")
    parser.add_argument("--freeze-template", type=Path, default=ROOT / "freeze_record.template.json")
    args = parser.parse_args(argv)
    hashes = {relative: sha256_file(ROOT / relative) for relative in FILES}
    template_hashes_path = ROOT / "templates" / "template_hashes.json"
    snapshot = {
        "status": "DRAFT_SOFTWARE_SNAPSHOT_NOT_FORMAL_FREEZE",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "protocol_version": "PHYSRES8-PROSPECTIVE-R1",
        "files_sha256": hashes,
        "template_hashes_sha256": sha256_file(template_hashes_path),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": package_version("numpy"),
            "scipy": package_version("scipy"),
            "Pillow": package_version("Pillow"),
            "PyYAML": package_version("PyYAML"),
        },
        "warning": "This snapshot precedes physical development capture and is not a preregistration or signed freeze.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    freeze_template = {
        "status": "UNSIGNED_TEMPLATE",
        "protocol_version": snapshot["protocol_version"],
        "freeze_utc": None,
        "software_snapshot_sha256": sha256_file(args.output),
        "capture_plan_sha256": sha256_file(ROOT / "templates" / "capture_plan.csv"),
        "registration_code_sha256": hashes["registration.py"],
        "prnu_extractor_code_sha256": hashes["prnu_extractor.py"],
        "physical_scorer_code_sha256": hashes["physical_scorer.py"],
        "registration_config_sha256": hashes["study_config.yaml"],
        "analysis_code_sha256": hashes["analyze_results.py"],
        "validator_code_sha256": hashes["validate_package.py"],
        "trial_generator_sha256": hashes["generate_package.py"],
        "development_manifest_sha256": None,
        "development_score_sha256": None,
        "failure_floor_registered_ncc": None,
        "pad_model_sha256": None,
        "pad_calibration_json": None,
        "fusion_coefficients_json": None,
        "random_seed": 20260825,
        "sealed_capture_not_before_utc": None,
        "sealed_manifest_sha256": None,
        "sealed_archive_sha256": None,
        "sealed_opened_utc": None,
        "operator_signature": None,
        "warning": "Do not rename to freeze_record.json until development is complete and every null required for the selected arms is resolved.",
    }
    args.freeze_template.write_text(json.dumps(freeze_template, indent=2, sort_keys=True) + "\n")
    print(json.dumps(snapshot, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
