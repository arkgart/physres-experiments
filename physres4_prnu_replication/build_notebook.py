#!/usr/bin/env python3
"""Build the PHYSRES4 result-report notebook without running the experiment.

The generated notebook reads only completed JSON/CSV artifacts.  It does not
import or call the PRNU extraction pipeline, decode media, fit weights, or
recompute the confirmatory bootstrap.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


OUTPUT = Path("/Users/rick/Downloads/PHYSRES4_PRNU_replication_results.ipynb")


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    markdown(
        r"""
# PHYSRES4: frozen PRNU replication results

## Distinct-view sensor attribution, protocol audit, and PAD-fusion boundary

This notebook reports the completed **Arm A** 20-sensor PRNU-Bench replication from frozen result artifacts. It performs no image decoding, residual extraction, model fitting, parameter selection, or confirmatory bootstrap. It also records why **Arm B** and a confirmatory **PAD versus PAD+PRNU fusion** result remain outside the available evidence.

Primary comparison: Gaussian weighting (`GW`) versus classic normalized cross-correlation (`NCC`).  
Locked secondary comparison: empirical cutoff (`EC`) versus `NCC`.
"""
    ),
    code(
        r"""
from pathlib import Path
import hashlib
from io import BytesIO
import json
import math
import os

import pandas as pd
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/physres4-notebook-matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image as DisplayImage, Markdown, display

SEED = 20260814
pd.set_option("display.max_columns", 100)
pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 180)
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
    "font.size": 10,
})

def display_figure(fig):
    # Embed a deterministic PNG even with the headless Agg backend.
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    display(DisplayImage(data=buffer.getvalue()))
    plt.close(fig)

# The notebook is normally executed from /Users/rick/Downloads.  It also
# works when the working directory is the project itself.  Artifact reads are
# deliberately relative to the notebook working directory.
candidates = [Path.cwd() / "physres4_prnu_replication", Path.cwd()]
PROJECT = next((p for p in candidates if (p / "locked_replication_config.json").is_file()), None)
assert PROJECT is not None, (
    "Run this notebook from the directory containing physres4_prnu_replication "
    "or from the project directory itself."
)
ARTIFACTS = PROJECT / "artifacts" / "prnu_bench_20"
NOTEBOOK_DIR = PROJECT.parent

required = {
    "summary": ARTIFACTS / "summary.json",
    "result_audit": ARTIFACTS / "result_audit.json",
    "pair_scores": ARTIFACTS / "pair_scores.csv",
    "query_metrics": ARTIFACTS / "query_metrics.csv",
    "method_metrics": ARTIFACTS / "method_metrics.csv",
    "sensor_stress": ARTIFACTS / "sensor_stress_metrics.csv",
    "family_metrics": ARTIFACTS / "family_metrics.csv",
    "spatial": ARTIFACTS / "spatial_falsification.csv",
    "transforms": ARTIFACTS / "transform_provenance.csv",
    "delta_summary": ARTIFACTS / "paired_device_bootstrap_summary.csv",
    "delta_replicates": ARTIFACTS / "paired_device_bootstrap_replicates.csv",
    "feature_cache": ARTIFACTS / "feature_cache.npz",
    "config": PROJECT / "locked_replication_config.json",
    "weights": PROJECT / "frozen_weights.json",
    "manifest": PROJECT / "data" / "prnu_bench_20" / "manifest.json",
    "analysis": PROJECT / "run_replication.py",
    "builder": PROJECT / "build_notebook.py",
    "amendment": PROJECT / "outcome_blind_amendment.md",
    "preregistration": PROJECT / "preregistration_draft.md",
    "data_provenance": PROJECT / "data_provenance.md",
    "data_audit": PROJECT / "data_protocol_audit.md",
    "fusion_audit": PROJECT / "fusion_feasibility.md",
    "ffmpeg": PROJECT.parent / "physres2_real_pad" / "vendor" / "imageio_ffmpeg" / "binaries" / "ffmpeg-macos-aarch64-v7.1",
    "prnu_vendor": PROJECT.parent / "physres1_pilot" / "vendor" / "prnu-python" / "prnu" / "functions.py",
    "backward_heat_pdf": PROJECT.parent / "Backward_Heat_Before_the_Limit.pdf",
    "temporal_patterns_pdf": PROJECT.parent / "temporal_patterns_near_linear 2 (1).pdf",
}
missing = [str(path) for path in required.values() if not path.is_file()]
assert not missing, "Missing completed inputs:\n" + "\n".join(missing)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha256_file(path, block_size=1 << 20):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()

summary = read_json(required["summary"])
result_audit = read_json(required["result_audit"])
config = read_json(required["config"])
frozen = read_json(required["weights"])
input_manifest = read_json(required["manifest"])

pair_scores = pd.read_csv(required["pair_scores"])
query_metrics = pd.read_csv(required["query_metrics"])
method_metrics = pd.read_csv(required["method_metrics"])
sensor_stress = pd.read_csv(required["sensor_stress"])
family_metrics = pd.read_csv(required["family_metrics"])
spatial = pd.read_csv(required["spatial"])
transform_provenance = pd.read_csv(required["transforms"])
delta_summary = pd.read_csv(required["delta_summary"])
delta_replicates = pd.read_csv(required["delta_replicates"])

METHOD_ORDER = ["classic_ncc", "empirical_cutoff", "gaussian_weighting"]
ADAPTIVE_ORDER = ["gaussian_weighting", "empirical_cutoff"]
CONDITION_ORDER = ["clean", "jpeg70", "jpeg30", "h264_crf23", "h264_crf35", "crop80", "scale50"]
METHOD_LABEL = {
    "classic_ncc": "Classic NCC",
    "empirical_cutoff": "Empirical cutoff (EC)",
    "gaussian_weighting": "Gaussian weighting (GW)",
}
CONDITION_LABEL = {
    "clean": "Source PNG",
    "jpeg70": "JPEG Q70",
    "jpeg30": "JPEG Q30",
    "h264_crf23": "H.264-on-still CRF23",
    "h264_crf35": "H.264-on-still CRF35",
    "crop80": "Center crop 80%",
    "scale50": "Scale 50%",
}
COLORS = {
    "classic_ncc": "#3b4cc0",
    "empirical_cutoff": "#2a9d8f",
    "gaussian_weighting": "#e76f51",
}

assert summary["protocol_id"] == config["protocol_id"] == input_manifest["protocol_id"]
assert summary["status"] == "COMPLETE_DISTINCT_VIEW_UNSEEN_DEVICE_REPLICATION"
assert result_audit.get("status") == "PASS", "Independent result_audit.json did not PASS"
assert frozen["status"] == "FROZEN_BEFORE_PHYSRES4_QUERY_SCORING"
assert int(summary["bootstrap_seed"]) == int(config["bootstrap"]["seed"]) == SEED
assert int(summary["bootstrap_replicates"]) == int(config["bootstrap"]["replicates"]) == 20_000
assert config["methods"]["primary"] == "gaussian_weighting"
assert config["methods"]["secondary_confirmatory"] == "empirical_cutoff"
assert config["methods"]["baseline"] == "classic_ncc"
assert summary["primary_method"] == config["methods"]["primary"]
assert summary["secondary_confirmatory_method"] == config["methods"]["secondary_confirmatory"]
assert summary["baseline_method"] == config["methods"]["baseline"]
assert list(summary["conditions"]) == CONDITION_ORDER
assert list(config["endpoint"]["stress_conditions"]) == CONDITION_ORDER[1:]
print(f"Loaded completed artifacts for {summary['protocol_id']} from {ARTIFACTS}")
"""
    ),
    markdown(
        r"""
## 2. Executive verdict

The frozen decisions below are reported separately. A method is not relabeled as the winner after seeing these results.
"""
    ),
    code(
        r"""
delta_by_method = delta_summary.set_index("method")

def pct(value, digits=1):
    return f"{100 * float(value):.{digits}f}%"

def verdict_sentence(method):
    row = delta_by_method.loc[method]
    label = METHOD_LABEL[method]
    decision = summary["decision"][method]
    delta = float(row["stress_delta"])
    lower = float(row["stress_delta_lo95"])
    upper = float(row["stress_delta_hi95"])
    if decision == "GO-ARM-A":
        interpretation = (
            "met every frozen Arm A gate; this GO applies only to unseen-sensor, "
            "distinct-view attribution under the tested file-derived stressors"
        )
    elif lower > 0 and delta < 0.05:
        interpretation = (
            "showed evidence of a positive effect, but below the prespecified "
            "five-point practically important improvement"
        )
    elif lower > 0 and delta >= 0.05:
        interpretation = (
            "met the stress-effect size and uncertainty criteria but failed at "
            "least one other frozen safety, falsification, or completeness gate"
        )
    else:
        interpretation = "showed no confirmed improvement under the frozen Arm A gates"
    return (
        f"**{label}: {decision}.** Stress-macro delta versus NCC was "
        f"{pct(delta)} (paired sensor-cluster 95% CI {pct(lower)} to {pct(upper)}); "
        f"the method {interpretation}."
    )

status_table = pd.DataFrame([
    {
        "Study component": "Arm A — PRNU-Bench",
        "Status": "COMPLETE (corrected full rerun)",
        "Decision": "; ".join(f"{METHOD_LABEL[m]}: {summary['decision'][m]}" for m in ADAPTIVE_ORDER),
        "Supported scope": "20-sensor, distinct-view attribution; fixed file-derived stressors",
    },
    {
        "Study component": "Arm B — prospective physical capture",
        "Status": "NOT RUN",
        "Decision": "No result",
        "Supported scope": "None yet: independent sessions, native video, stabilization and low light remain untested",
    },
    {
        "Study component": "Confirmatory PAD + PRNU fusion",
        "Status": "INFEASIBLE ON CURRENT DATA",
        "Decision": "No fusion number",
        "Supported scope": "A future leakage-safe study only",
    },
])
display(status_table)
display(Markdown(verdict_sentence("gaussian_weighting") + "\n\n" + verdict_sentence("empirical_cutoff")))
"""
    ),
    markdown(
        r"""
> **Global claim boundary.** PHYSRES4 Arm A is a frozen 20-sensor, distinct-view PRNU-Bench replication. It tests acquisition-sensor attribution in a full 20-sensor gallery under source PNG and file-derived JPEG, intra-coded H.264-on-still, crop, and scale conditions. It does not establish independently timed sessions, native moving-video performance, stabilization robustness, controlled low-light robustness, liveness, face identity, metadata truth, consent, or cryptographic provenance.

> **PRNU boundary.** PRNU is acquisition-sensor attribution evidence, not liveness. A replay filmed through an enrolled camera can carry valid PRNU from that camera.
"""
    ),
    markdown(
        r"""
## 1. Protocol, cohort, and integrity

All global method parameters were frozen using prior CHI development data. The five `view_1` files for each new sensor form its allowed enrollment fingerprint; no `view_2` query fits or selects a global weight, method, transform, exclusion, or decision gate.
"""
    ),
    code(
        r"""
sensor_ids = config["dataset"]["confirmatory_sensors"]
sensor_numbers = {int(sensor.split("_")[-1]) for sensor in sensor_ids}
trust_ids = {2, 3, 4, 5, 6, 8, 9}
model_counts = {
    "Trust Tyro Full HD": len(sensor_numbers & trust_ids),
    "Hama C-400": len(sensor_numbers - trust_ids),
}

scope = pd.DataFrame([
    ["Protocol", config["protocol_id"]],
    ["Dataset revision", config["dataset"]["revision"]],
    ["Previously unused evaluation sensors", len(sensor_ids)],
    ["Models", ", ".join(f"{name}: {count}" for name, count in model_counts.items())],
    ["Enrollment", "5 view_1 PNGs per sensor (100 files)"],
    ["Sealed queries", "4 view_2 PNGs per sensor (80 files)"],
    ["Gallery", "All 20 enrolled sensor fingerprints for every query"],
    ["Conditions", ", ".join(config["endpoint"]["stress_conditions"]) + "; source PNG guardrail"],
    ["Primary method", METHOD_LABEL[summary["primary_method"]]],
    ["Locked secondary", METHOD_LABEL[summary["secondary_confirmatory_method"]]],
    ["Baseline", METHOD_LABEL[summary["baseline_method"]]],
    ["Uncertainty", "20,000 paired physical-sensor bootstrap replicates; seed 20260814"],
], columns=["Protocol item", "Locked value"])
display(scope)
"""
    ),
    code(
        r"""
# Verify every authoritative and result-artifact hash recorded by the runner.
expected_summary_hash_keys = {
    "locked_config_sha256", "input_manifest_sha256", "frozen_weights_sha256",
    "analysis_script_sha256", "feature_cache_sha256", "ffmpeg_binary_sha256",
    "prnu_vendor_functions_sha256", "preregistration_current_sha256",
    "outcome_blind_amendment_sha256", "result_artifacts",
}
expected_result_artifacts = {
    "pair_scores.csv", "query_metrics.csv", "method_metrics.csv",
    "sensor_stress_metrics.csv", "family_metrics.csv",
    "spatial_falsification.csv", "transform_provenance.csv",
    "paired_device_bootstrap_summary.csv",
    "paired_device_bootstrap_replicates.csv",
}
assert set(summary["hashes"]) == expected_summary_hash_keys, "Unexpected or omitted summary hash field"
assert set(summary["hashes"]["result_artifacts"]) == expected_result_artifacts
hash_checks = {
    "locked_replication_config.json": (
        sha256_file(required["config"]), summary["hashes"]["locked_config_sha256"]
    ),
    "data/prnu_bench_20/manifest.json": (
        sha256_file(required["manifest"]), summary["hashes"]["input_manifest_sha256"]
    ),
    "frozen_weights.json": (
        sha256_file(required["weights"]), summary["hashes"]["frozen_weights_sha256"]
    ),
    "run_replication.py": (
        sha256_file(required["analysis"]), summary["hashes"]["analysis_script_sha256"]
    ),
    "outcome_blind_amendment.md": (
        sha256_file(required["amendment"]), summary["hashes"]["outcome_blind_amendment_sha256"]
    ),
    "preregistration_draft.md": (
        sha256_file(required["preregistration"]), summary["hashes"]["preregistration_current_sha256"]
    ),
    "artifacts/prnu_bench_20/feature_cache.npz": (
        sha256_file(required["feature_cache"]), summary["hashes"]["feature_cache_sha256"]
    ),
    "FFmpeg binary": (
        sha256_file(required["ffmpeg"]), summary["hashes"]["ffmpeg_binary_sha256"]
    ),
    "vendored prnu/functions.py": (
        sha256_file(required["prnu_vendor"]), summary["hashes"]["prnu_vendor_functions_sha256"]
    ),
}
for filename, expected_hash in summary["hashes"]["result_artifacts"].items():
    hash_checks[f"artifacts/prnu_bench_20/{filename}"] = (
        sha256_file(ARTIFACTS / filename), expected_hash
    )

hash_table = pd.DataFrame([
    {"File": name, "SHA-256": observed, "Recorded SHA-256": expected, "Match": observed == expected}
    for name, (observed, expected) in hash_checks.items()
])
assert hash_table["Match"].all(), "An authoritative or result artifact changed after summary.json was written"
assert frozen["hashes"]["locked_config_sha256"] == summary["hashes"]["locked_config_sha256"]
assert frozen["hashes"]["input_manifest_sha256"] == summary["hashes"]["input_manifest_sha256"]
assert input_manifest["locked_config_sha256"] == summary["hashes"]["locked_config_sha256"]
assert input_manifest["dataset_revision"] == config["dataset"]["revision"]
display(hash_table)

# The independent audit is written after summary.json, so summary.json cannot
# honestly pin it.  Require PASS, compute its current self-hash, and ensure it
# explicitly audited the corrected analysis hash.
result_audit_sha256 = sha256_file(required["result_audit"])
analysis_sha256 = summary["hashes"]["analysis_script_sha256"]
summary_sha256 = sha256_file(required["summary"])
audit_serialized = json.dumps(result_audit, sort_keys=True)
assert analysis_sha256 in audit_serialized, (
    "result_audit.json does not identify the corrected analysis-script hash"
)
assert summary_sha256 in audit_serialized, (
    "result_audit.json does not pin the completed summary.json hash"
)
audit_record = pd.DataFrame([{
    "Independent audit status": result_audit["status"],
    "result_audit.json self SHA-256": result_audit_sha256,
    "Audited summary.json SHA-256": summary_sha256,
    "Corrected analysis SHA-256": analysis_sha256,
    "Analysis hash present in audit": analysis_sha256 in audit_serialized,
    "Summary hash present in audit": summary_sha256 in audit_serialized,
}])
display(audit_record)

supporting_source_hashes = pd.DataFrame([
    {"Supporting source": path.name, "Current SHA-256": sha256_file(path)}
    for path in [required["builder"], required["data_provenance"], required["data_audit"], required["fusion_audit"]]
])
display(supporting_source_hashes)
"""
    ),
    code(
        r"""
# Fail closed if the complete score tensor or any summarized artifact is partial.
expected_sensors = 20
expected_queries = 80
expected_conditions = 7
expected_methods = 3
expected_targets = 20
expected_score_rows = expected_queries * expected_conditions * expected_methods * expected_targets
expected_gallery = set(config["dataset"]["confirmatory_sensors"])

manifest_files = pd.DataFrame(input_manifest["files"])
manifest_role_counts = (
    manifest_files.groupby(["sensor", "role"]).size().unstack(fill_value=0)
    .reindex(sorted(expected_gallery))
)
assert set(manifest_files["sensor"]) == expected_gallery
assert manifest_files["repo_path"].is_unique and manifest_files["local_path"].is_unique
assert (manifest_role_counts["reference"] == 5).all()
assert (manifest_role_counts["query"] == 4).all()
assert manifest_files.loc[manifest_files["role"].eq("reference"), "view"].eq("view_1").all()
assert manifest_files.loc[manifest_files["role"].eq("query"), "view"].eq("view_2").all()
assert int(manifest_files["bytes"].sum()) == int(input_manifest["total_bytes"])

score_groups = pair_scores.groupby(["query", "condition", "method"], sort=False)
calculated_top_ties = int(score_groups["score"].apply(lambda values: int((values == values.max()).sum() > 1)).sum())
gallery_is_complete = score_groups["target_sensor"].apply(
    lambda values: len(values) == expected_targets
    and values.nunique() == expected_targets
    and set(values) == expected_gallery
)
queries_per_sensor = pair_scores[["query_sensor", "query"]].drop_duplicates().groupby("query_sensor").size()
query_to_sensor_count = pair_scores.groupby("query")["query_sensor"].nunique()

expected_families = set(summary["stress_families"])
bootstrap_counts = delta_replicates.groupby("method").size()
bootstrap_method_sets = delta_replicates.groupby("replicate")["method"].apply(set)
checks = [
    ("Input payload files", 180, len(manifest_files)),
    ("Input payload bytes", 495_545_428, int(input_manifest["total_bytes"])),
    ("Sensors with 5 enrollment files", expected_sensors, int((manifest_role_counts["reference"] == 5).sum())),
    ("Sensors with 4 query files", expected_sensors, int((manifest_role_counts["query"] == 4).sum())),
    ("Physical sensors", expected_sensors, pair_scores["query_sensor"].nunique()),
    ("Sealed query files", expected_queries, pair_scores["query"].nunique()),
    ("Queries per sensor (minimum)", 4, int(queries_per_sensor.min())),
    ("Queries per sensor (maximum)", 4, int(queries_per_sensor.max())),
    ("Sensors per query (maximum)", 1, int(query_to_sensor_count.max())),
    ("Conditions", expected_conditions, pair_scores["condition"].nunique()),
    ("Methods", expected_methods, pair_scores["method"].nunique()),
    ("Pair-score rows", expected_score_rows, len(pair_scores)),
    ("Query-condition-method groups", expected_queries * expected_conditions * expected_methods, score_groups.ngroups),
    ("Targets per score group (minimum)", expected_targets, int(score_groups.size().min())),
    ("Targets per score group (maximum)", expected_targets, int(score_groups.size().max())),
    ("Groups with the exact configured gallery", score_groups.ngroups, int(gallery_is_complete.sum())),
    ("True targets per score group (minimum)", 1, int(score_groups["is_true"].sum().min())),
    ("True targets per score group (maximum)", 1, int(score_groups["is_true"].sum().max())),
    ("Query metric rows", expected_queries * expected_conditions * expected_methods, len(query_metrics)),
    ("Method-condition rows", expected_conditions * expected_methods, len(method_metrics)),
    ("Sensor stress rows", expected_sensors * expected_methods, len(sensor_stress)),
    ("Family-method rows", len(expected_families) * expected_methods, len(family_metrics)),
    ("Transform provenance rows", expected_queries * expected_conditions, len(transform_provenance)),
    ("Spatial-control rows", expected_queries * expected_methods * 8, len(spatial)),
    ("Bootstrap replicate rows", 20_000 * 2, len(delta_replicates)),
    ("Bootstrap replicates per adaptive method (minimum)", 20_000, int(bootstrap_counts.min())),
    ("Bootstrap replicates per adaptive method (maximum)", 20_000, int(bootstrap_counts.max())),
    ("Bootstrap replicates containing both adaptive methods", 20_000, int(bootstrap_method_sets.eq(set(ADAPTIVE_ORDER)).sum())),
    ("Delta-summary methods", 2, delta_summary["method"].nunique()),
    ("Strict top ties", int(summary["completeness"]["strict_top_ties"]), calculated_top_ties),
]
completeness = pd.DataFrame(checks, columns=["Check", "Expected", "Observed"])
completeness["Pass"] = completeness["Expected"] == completeness["Observed"]

assert set(pair_scores["condition"]) == set(CONDITION_ORDER)
assert set(pair_scores["method"]) == set(METHOD_ORDER)
assert set(pair_scores["target_sensor"]) == expected_gallery
assert set(pair_scores["query_sensor"]) == expected_gallery
assert pair_scores["score"].map(math.isfinite).all()
assert query_metrics[["rank", "rank1", "reciprocal_rank"]].apply(lambda s: s.map(math.isfinite)).all().all()
assert method_metrics.select_dtypes(include="number").apply(lambda s: s.map(math.isfinite)).all().all()
assert sensor_stress.select_dtypes(include="number").apply(lambda s: s.map(math.isfinite)).all().all()
assert family_metrics.select_dtypes(include="number").apply(lambda s: s.map(math.isfinite)).all().all()
assert spatial.select_dtypes(include="number").apply(lambda s: s.map(math.isfinite)).all().all()
assert delta_summary.select_dtypes(include="number").apply(lambda s: s.map(math.isfinite)).all().all()
assert delta_replicates.select_dtypes(include="number").apply(lambda s: s.map(math.isfinite)).all().all()
assert set(family_metrics["family"]) == expected_families
assert set(family_metrics["method"]) == set(METHOD_ORDER)
assert set(delta_summary["method"]) == set(ADAPTIVE_ORDER)
assert set(delta_replicates["method"]) == set(ADAPTIVE_ORDER)
assert set(delta_replicates["replicate"]) == set(range(20_000))
assert not transform_provenance.duplicated(["query", "condition"]).any()
assert transform_provenance["decoded_pixel_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all()
assert transform_provenance["derivative_file_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all()
assert completeness["Pass"].all(), "A full-tensor completeness assertion failed"
assert int(summary["n_sensors"]) == expected_sensors
assert int(summary["n_queries"]) == expected_queries
assert int(summary["n_gallery_targets"]) == expected_targets
assert int(summary["completeness"]["nonfinite_scores"]) == 0
assert int(summary["completeness"]["incomplete_gallery_groups"]) == 0

# Require the JSON and CSV views of the two central result tables to agree.
summary_deltas = pd.DataFrame(summary["paired_device_deltas"]).sort_values("method").reset_index(drop=True)
csv_deltas = delta_summary.sort_values("method").reset_index(drop=True)
assert list(summary_deltas.columns) == list(csv_deltas.columns)
pd.testing.assert_frame_equal(summary_deltas, csv_deltas, check_dtype=False, rtol=1e-12, atol=1e-15)
summary_method_metrics = pd.DataFrame(summary["method_metrics"]).sort_values(["condition", "method"]).reset_index(drop=True)
csv_method_metrics = method_metrics.sort_values(["condition", "method"]).reset_index(drop=True)
assert list(summary_method_metrics.columns) == list(csv_method_metrics.columns)
pd.testing.assert_frame_equal(summary_method_metrics, csv_method_metrics, check_dtype=False, rtol=1e-12, atol=1e-15)

# Recompute every locked gate from hashed CSV artifacts and the locked config
# before any verdict is displayed.
condition_rank1_preflight = method_metrics.pivot(
    index="condition", columns="method", values="device_macro_rank1"
)
delta_preflight = delta_summary.set_index("method")
computed_gates = {}
computed_decisions = {}
gate_config = config["decision_gates"]
for method in ADAPTIVE_ORDER:
    row = delta_preflight.loc[method]
    stress_condition_deltas = (
        condition_rank1_preflight.loc[config["endpoint"]["stress_conditions"], method]
        - condition_rank1_preflight.loc[config["endpoint"]["stress_conditions"], "classic_ncc"]
    )
    computed_gates[method] = {
        "stress_delta_ge_0p05": bool(row["stress_delta"] >= gate_config["primary_delta_at_least"]),
        "stress_delta_ci_low_gt_zero": bool(row["stress_delta_one_sided_lo97p5"] > gate_config["primary_ci_low_greater_than"]),
        "clean_delta_ge_minus_0p01": bool(row["clean_delta"] >= gate_config["clean_delta_at_least"]),
        "no_stress_condition_delta_below_minus_0p05": bool(stress_condition_deltas.min() >= gate_config["no_stress_condition_delta_below"]),
        "aligned_shift_ci_low_gt_zero": bool(row["aligned_minus_shifted_lo95"] > gate_config["aligned_shift_control_ci_low_greater_than"]),
        "minimum_20_sensors": bool(pair_scores["query_sensor"].nunique() >= gate_config["minimum_valid_sensors"]),
    }
    assert computed_gates[method] == summary["gates"][method], f"Gate mismatch for {method}"
    computed_decisions[method] = "GO-ARM-A" if all(computed_gates[method].values()) else "NO-GO-ARM-A"
assert computed_decisions == summary["decision"], "Decision field disagrees with recomputed locked gates"

display(completeness)
print("All independent-audit, hash, full-tensor, finiteness, cardinality, gate, and decision assertions passed.")
"""
    ),
    markdown(
        r"""
## 3. Frozen scorers and tested conditions

The adaptive vectors are fixed functions of prior-development radial-band effects. Their scale is not interpreted physically, and neither method is an exact inverse model of JPEG, H.264, crop, or scale.
"""
    ),
    code(
        r"""
method_table = pd.DataFrame([
    {
        "Method": "Classic NCC",
        "Role": "Baseline",
        "Score semantics": summary["method_semantics"]["classic_ncc"],
        "Arm A fitting": "None",
    },
    {
        "Method": "Empirical cutoff (EC)",
        "Role": "Locked secondary confirmatory",
        "Score semantics": summary["method_semantics"]["empirical_cutoff"],
        "Arm A fitting": "Frozen CHI-development band weights; no Arm A query fitting",
    },
    {
        "Method": "Gaussian weighting (GW)",
        "Role": "Locked primary",
        "Score semantics": summary["method_semantics"]["gaussian_weighting"],
        "Arm A fitting": "Frozen CHI-development band effects × Gaussian radial prior; no Arm A query fitting",
    },
])
display(method_table)

condition_table = pd.DataFrame([
    ["Source PNG", "Original PRNU-Bench PNG", "Distinct-view still attribution"],
    ["JPEG Q70 / Q30", "Real 4:2:0 JPEG file encode/decode", "File-codec derivative of the same source pixels"],
    ["H.264 CRF23 / CRF35", "Two-frame, intra-coded yuv420p libx264 MP4; decoded", "Real H.264-on-still path; not native camera video"],
    ["Crop 80%", "Centered crop, Lanczos restore", "Controlled geometric derivative"],
    ["Scale 50%", "Lanczos downsample and restore", "Controlled resampling derivative"],
    ["Native moving video", "NOT TESTED", "No claim"],
    ["Stabilization", "NOT TESTED", "No claim"],
    ["Controlled low light", "NOT TESTED", "No claim"],
    ["Independent timed sessions", "NOT ESTABLISHED", "view_1/view_2 are distinct views, not documented 48-hour or multi-day sessions"],
], columns=["Condition", "What Arm A contains", "Honest interpretation"])
display(condition_table)
display(Markdown("> **H.264 boundary.** This is a real FFmpeg/libx264 encode/decode path applied to still content; it is not native camera video."))
"""
    ),
    markdown(
        r"""
### Theory rationale and transfer boundary

[Backward Heat Before the Limit](Backward_Heat_Before_the_Limit.pdf) motivates explicit band limitation and regularization, and the need to distinguish approximation accuracy from noise amplification. In this experiment, however, Gaussian weighting is only a low-frequency approximation: neither it nor the paper's Pochhammer or Bernoulli–zeta symbols is treated as a physical inverse of JPEG or H.264. Arm A tests frozen, phenomenological **forward weighting**, not backward inversion.

[Temporal Patterns Near Linear](temporal_patterns_near_linear%202%20%281%29.pdf) motivates future multi-frame endpoint/sequence aggregation and sparse temporal-certificate computation. It contributes no confirmatory temporal result here because Arm A contains still images and the available PAD records cannot support leakage-safe confirmatory fusion.
"""
    ),
    markdown(
        r"""
## 4. Outcome-blind implementation amendment

Before adaptive outcomes were interpreted, an outcome-blind code audit identified a scorer/weight-semantics mismatch. The original run was invalidated; the scorer was aligned to the frozen fitting semantics and every method was rerun. No weight, condition, exclusion, or gate was changed.

The corrected semantics are explicit: `NCC` uses direct globally centered spatial correlation, while `EC` and `GW` use frozen dot products over individually normalized radial-band correlations. Original invalid adaptive artifacts are not part of this report.
"""
    ),
    code(
        r"""
amendment_text = required["amendment"].read_text(encoding="utf-8")
amendment_record = pd.DataFrame([{
    "Amendment file": str(required["amendment"].relative_to(PROJECT)),
    "Recorded SHA-256": summary["hashes"]["outcome_blind_amendment_sha256"],
    "Current SHA-256": sha256_file(required["amendment"]),
    "Corrected analysis SHA-256": summary["hashes"]["analysis_script_sha256"],
    "Weight/condition/gate retuning": "None permitted",
}])
display(amendment_record)
assert sha256_file(required["amendment"]) == summary["hashes"]["outcome_blind_amendment_sha256"]
display(Markdown("<details><summary>Show complete outcome-blind amendment record</summary>\n\n" + amendment_text + "\n\n</details>"))
"""
    ),
    markdown(
        r"""
## 5. Primary Arm A decision

Stress macro rank-1 gives equal weight to each physical sensor and each of the six frozen stress conditions: JPEG Q70, JPEG Q30, H.264-on-still CRF23, H.264-on-still CRF35, crop 80%, and scale 50%. Source PNG is the clean guardrail. The bootstrap resamples physical sensors and retains every repeated query, condition, target, and method pairing from each sampled sensor.
"""
    ),
    code(
        r"""
stress_means = sensor_stress.groupby("method")["stress_macro_rank1"].mean()
clean_means = (
    query_metrics[query_metrics["condition"].eq("clean")]
    .groupby(["query_sensor", "method"])["rank1"].mean()
    .groupby("method").mean()
)
condition_rank1 = method_metrics.pivot(index="condition", columns="method", values="device_macro_rank1")

decision_rows = []
for method in ADAPTIVE_ORDER:
    row = delta_by_method.loc[method]
    stress_conditions = list(config["endpoint"]["stress_conditions"])
    condition_deltas = (
        condition_rank1.loc[stress_conditions, method]
        - condition_rank1.loc[stress_conditions, "classic_ncc"]
    )
    gates = summary["gates"][method]
    decision_rows.append({
        "Role": "Primary" if method == "gaussian_weighting" else "Locked secondary",
        "Method": METHOD_LABEL[method],
        "NCC stress rank-1": pct(stress_means["classic_ncc"]),
        "Method stress rank-1": pct(stress_means[method]),
        "Stress delta": pct(row["stress_delta"]),
        "Paired 95% CI": f"[{pct(row['stress_delta_lo95'])}, {pct(row['stress_delta_hi95'])}]",
        "NCC clean rank-1": pct(clean_means["classic_ncc"]),
        "Method clean rank-1": pct(clean_means[method]),
        "Clean delta": pct(row["clean_delta"]),
        "Worst stress-condition delta": pct(condition_deltas.min()),
        "Aligned−shifted 95% CI": f"[{row['aligned_minus_shifted_lo95']:.4g}, {row['aligned_minus_shifted_hi95']:.4g}]",
        "Passed gates": f"{sum(bool(value) for value in gates.values())}/{len(gates)}",
        "Decision": summary["decision"][method],
    })
decision_table = pd.DataFrame(decision_rows)
display(decision_table)

gate_labels = {
    "stress_delta_ge_0p05": "Stress delta ≥ +5 points",
    "stress_delta_ci_low_gt_zero": "Stress lower bound > 0",
    "clean_delta_ge_minus_0p01": "Clean delta ≥ −1 point",
    "no_stress_condition_delta_below_minus_0p05": "No stress condition below −5 points",
    "aligned_shift_ci_low_gt_zero": "Aligned−shifted lower bound > 0",
    "minimum_20_sensors": "At least 20 valid sensors",
}
gate_table = pd.DataFrame({
    "Gate": [gate_labels[key] for key in gate_labels],
    **{
        METHOD_LABEL[method]: ["PASS" if summary["gates"][method][key] else "FAIL" for key in gate_labels]
        for method in ADAPTIVE_ORDER
    },
})
display(gate_table)
"""
    ),
    code(
        r"""
# Forest plot: paired sensor-cluster deltas and locked practical margins.
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
y = [1, 0]

for ypos, method in zip(y, ADAPTIVE_ORDER):
    row = delta_by_method.loc[method]
    point = float(row["stress_delta"])
    low = float(row["stress_delta_lo95"])
    high = float(row["stress_delta_hi95"])
    axes[0].hlines(ypos, low, high, color=COLORS[method], linewidth=2)
    axes[0].plot(point, ypos, "o", color=COLORS[method], markersize=7, label=METHOD_LABEL[method])
axes[0].axvline(0, color="black", linewidth=1)
axes[0].axvline(0.05, color="#666666", linestyle="--", linewidth=1, label="+5-point gate")
axes[0].set_yticks(y, [METHOD_LABEL[m] for m in ADAPTIVE_ORDER])
axes[0].set_xlabel("Stress-macro rank-1 delta versus NCC")
axes[0].set_title("Primary stress contrast")
axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))

for ypos, method in zip(y, ADAPTIVE_ORDER):
    row = delta_by_method.loc[method]
    point = float(row["clean_delta"])
    low = float(row["clean_delta_lo95"])
    high = float(row["clean_delta_hi95"])
    axes[1].hlines(ypos, low, high, color=COLORS[method], linewidth=2)
    axes[1].plot(point, ypos, "o", color=COLORS[method], markersize=7)
axes[1].axvline(0, color="black", linewidth=1)
axes[1].axvline(-0.01, color="#666666", linestyle="--", linewidth=1, label="−1-point guardrail")
axes[1].set_yticks(y, [METHOD_LABEL[m] for m in ADAPTIVE_ORDER])
axes[1].set_xlabel("Source-PNG rank-1 delta versus NCC")
axes[1].set_title("Clean guardrail (CI descriptive)")
axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
display_figure(fig)
"""
    ),
    markdown(
        r"""
## 6. Condition-level performance

Every condition and every method is retained. The upper panel shows absolute device-macro rank-1; the lower panel shows each adaptive method's paired point delta from NCC. The H.264 labels always retain the “on-still” qualifier.
"""
    ),
    code(
        r"""
condition_plot = condition_rank1.reindex(CONDITION_ORDER)
x = list(range(len(CONDITION_ORDER)))
fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]}, constrained_layout=True)

for method in METHOD_ORDER:
    axes[0].plot(
        x, condition_plot[method], marker="o", linewidth=2,
        color=COLORS[method], label=METHOD_LABEL[method],
    )
axes[0].set_ylim(0, 1.02)
axes[0].set_ylabel("Device-macro rank-1")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
axes[0].set_title("Twenty-device full-gallery attribution")
axes[0].legend(frameon=False, ncol=3, loc="lower left")

for method in ADAPTIVE_ORDER:
    delta = condition_plot[method] - condition_plot["classic_ncc"]
    axes[1].plot(x, delta, marker="o", linewidth=2, color=COLORS[method], label=METHOD_LABEL[method])
axes[1].axhline(0, color="black", linewidth=1)
axes[1].axhline(-0.05, color="#777777", linestyle="--", linewidth=1, label="−5-point harm gate")
axes[1].set_ylabel("Delta vs NCC")
axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
axes[1].set_xticks(x, [CONDITION_LABEL[c] for c in CONDITION_ORDER], rotation=25, ha="right")
axes[1].legend(frameon=False, ncol=3, loc="best")
display_figure(fig)

condition_report = method_metrics.copy()
condition_report["condition"] = pd.Categorical(condition_report["condition"], CONDITION_ORDER, ordered=True)
condition_report["method"] = pd.Categorical(condition_report["method"], METHOD_ORDER, ordered=True)
condition_report = condition_report.sort_values(["condition", "method"])
for column in ["device_macro_rank1", "device_macro_mrr", "same_model_device_macro_rank1", "same_model_device_macro_mrr", "same_model_pair_auc"]:
    assert column in condition_report.columns, f"Corrected secondary metric missing: {column}"
display(condition_report.assign(
    condition=condition_report["condition"].astype(str).map(CONDITION_LABEL),
    method=condition_report["method"].astype(str).map(METHOD_LABEL),
)[[
    "condition", "method", "device_macro_rank1", "device_macro_mrr",
    "same_model_device_macro_rank1", "same_model_device_macro_mrr",
    "same_model_pair_auc", "n_sensors", "n_queries",
]].rename(columns={
    "condition": "Condition", "method": "Method",
    "device_macro_rank1": "Full-gallery rank-1",
    "device_macro_mrr": "Full-gallery MRR",
    "same_model_device_macro_rank1": "Same-model rank-1",
    "same_model_device_macro_mrr": "Same-model MRR (descriptive)",
    "same_model_pair_auc": "Same-model pair AUC (descriptive)",
    "n_sensors": "Sensors", "n_queries": "Queries",
}))
"""
    ),
    markdown(
        r"""
Same-model rank-1 is prespecified secondary. Same-model MRR and pair AUC are descriptive. Pair AUC contains many correlated query–target pairs and is not treated as if every pair were an independent sensor. Same-model rank-1 uses the same conservative exact-tie failure rule as the full gallery.
"""
    ),
    markdown(
        r"""
## 7. Device-level heterogeneity

The experiment has 20 independent sensor clusters, not 80 independent queries. The plot below exposes whether the aggregate contrast is widespread or concentrated in a few sensors.
"""
    ),
    code(
        r"""
sensor_pivot = sensor_stress.pivot(index="query_sensor", columns="method", values="stress_macro_rank1")
sensor_delta = pd.DataFrame(index=sensor_pivot.index)
for method in ADAPTIVE_ORDER:
    sensor_delta[method] = sensor_pivot[method] - sensor_pivot["classic_ncc"]
sensor_delta = sensor_delta.sort_values("gaussian_weighting")

fig, ax = plt.subplots(figsize=(12, 5.2), constrained_layout=True)
x = list(range(len(sensor_delta)))
for xpos in x:
    ax.plot(
        [xpos, xpos],
        [sensor_delta.iloc[xpos]["empirical_cutoff"], sensor_delta.iloc[xpos]["gaussian_weighting"]],
        color="#c7c7c7", linewidth=1, zorder=1,
    )
for method, offset in [("empirical_cutoff", -0.08), ("gaussian_weighting", 0.08)]:
    ax.scatter(
        [value + offset for value in x], sensor_delta[method], s=42,
        color=COLORS[method], label=METHOD_LABEL[method], zorder=2,
    )
ax.axhline(0, color="black", linewidth=1)
ax.axhline(0.05, color="#777777", linestyle="--", linewidth=1)
labels = []
for sensor in sensor_delta.index:
    number = int(str(sensor).split("_")[-1])
    labels.append(f"{sensor}\n{'Trust' if number in trust_ids else 'Hama'}")
ax.set_xticks(x, labels, rotation=65, ha="right", fontsize=8)
ax.set_ylabel("Sensor stress-macro rank-1 delta vs NCC")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_title("Paired device-level deltas (four queries × six stress conditions retained per sensor)")
ax.legend(frameon=False, ncol=2)
display_figure(fig)

display(sensor_delta.rename(columns={
    "gaussian_weighting": "GW − NCC",
    "empirical_cutoff": "EC − NCC",
}).reset_index().rename(columns={"query_sensor": "Sensor"}))
"""
    ),
    markdown(
        r"""
## 8. Coordinate-locking falsification

Each clean positive query is compared with eight fixed, non-wrapping fingerprint displacements on identical common support. A positive aligned-minus-shifted contrast checks coordinate locking; it does not establish liveness or scene authenticity.
"""
    ),
    code(
        r"""
spatial_sensor = (
    spatial.groupby(["query_sensor", "method"], as_index=False)["aligned_minus_shifted"].mean()
)
spatial_summary_rows = []
for method in METHOD_ORDER:
    values = spatial_sensor.loc[spatial_sensor["method"].eq(method), "aligned_minus_shifted"]
    row = {
        "Method": METHOD_LABEL[method],
        "Device-mean contrast": float(values.mean()),
        "Paired sensor-cluster 95% CI": "Descriptive distribution only",
        "Locked gate": "Not a method-decision gate" if method == "classic_ncc" else (
            "PASS" if summary["gates"][method]["aligned_shift_ci_low_gt_zero"] else "FAIL"
        ),
    }
    if method in delta_by_method.index:
        delta_row = delta_by_method.loc[method]
        row["Paired sensor-cluster 95% CI"] = (
            f"[{delta_row['aligned_minus_shifted_lo95']:.6g}, "
            f"{delta_row['aligned_minus_shifted_hi95']:.6g}]"
        )
    spatial_summary_rows.append(row)
display(pd.DataFrame(spatial_summary_rows))

fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
for method_index, method in enumerate(METHOD_ORDER):
    group = spatial_sensor[spatial_sensor["method"].eq(method)].sort_values("query_sensor")
    count = len(group)
    offsets = [(-0.23 + 0.46 * index / max(count - 1, 1)) for index in range(count)]
    ax.scatter(
        [method_index + offset for offset in offsets], group["aligned_minus_shifted"],
        color=COLORS[method], alpha=0.65, s=28,
    )
    mean_value = float(group["aligned_minus_shifted"].mean())
    ax.scatter(method_index, mean_value, color="black", marker="D", s=52, zorder=4)
    if method in delta_by_method.index:
        row = delta_by_method.loc[method]
        low, high = float(row["aligned_minus_shifted_lo95"]), float(row["aligned_minus_shifted_hi95"])
        ax.vlines(method_index, low, high, color="black", linewidth=1.5, zorder=3)
        ax.hlines([low, high], method_index - 0.06, method_index + 0.06, color="black", linewidth=1.5, zorder=3)
ax.axhline(0, color="black", linewidth=1)
ax.set_xticks(range(len(METHOD_ORDER)), [METHOD_LABEL[m] for m in METHOD_ORDER])
ax.set_ylabel("Aligned score − mean shifted score")
ax.set_title("Coordinate falsification by physical sensor")
display_figure(fig)
"""
    ),
    markdown(
        r"""
## 9. Why confirmatory PAD + PRNU fusion is not reported

> **Fusion claim boundary.** No confirmatory PAD-versus-PAD+PRNU result is reported. The 29 overlapping sources lack physical acquisition/display unit IDs and independent enrollment/probe sessions; recorder continuity is confounded with class, and the prior PAD and PRNU folds are incompatible. Any fusion estimate on these records would be exploratory same-session recorder-continuity evidence, not a leakage-safe PAD improvement or a liveness result.
"""
    ),
    code(
        r"""
fusion_audit_text = required["fusion_audit"].read_text(encoding="utf-8")
for required_statement in [
    "58 clips from 29 sources: 29 live + 29 replay",
    "Only 2 of the 29 shared sources",
    "eight hardware labels cross its outer folds",
    "one video per enrolled device prevents session-disjoint validation",
]:
    assert required_statement in fusion_audit_text, (
        "Fusion audit changed; reconcile this notebook's evidence table before reporting: "
        + required_statement
    )

fusion_evidence = pd.DataFrame([
    ["Joinable PHYSRES2/3 records", "29 paired sources / 58 clips (29 live, 29 replay)", "Enough only for an exploratory paired pilot"],
    ["Physical acquisition-unit ID", "Absent; free-text phone model only", "Cannot prove physical-device holdout"],
    ["Physical playback-display ID", "Absent; free-text display model only", "Cannot prove display-unit holdout"],
    ["Enrollment/probe sessions", "Early and late frames from the same live video", "Not session-disjoint"],
    ["Label/recorder relationship", "Live probe shares enrollment recorder; replay uses another recording", "Recorder continuity is confounded with class"],
    ["Old PAD vs PRNU folds", "Only 2 of 29 sources share a fold number", "Existing OOF scores cannot be stacked as nested OOF predictions"],
    ["Conservative hardware aliases", "8 labels cross existing PRNU folds", "Existing fold metadata do not satisfy the stricter hardware boundary"],
    ["Confirmatory output", "No ROC, no fusion coefficient, no claimed gain", "Correct fail-closed action"],
], columns=["Audit item", "Evidence", "Consequence"])
display(fusion_evidence)
"""
    ),
    markdown(
        r"""
### Required future PAD-fusion study

1. Build 10 mutually disjoint acquisition islands with at least 20 physical acquisition units, separately identified playback displays, subjects, and operators.
2. Collect PRNU enrollment in session A and PAD probes in session B or later; every acquisition unit records both bona-fide and replay attempts so recorder identity is not predictive of class.
3. Use five outer island-disjoint folds and nested island-disjoint inner folds. All PAD selection, PRNU selection, scaling, stacking, and thresholding stays inside the inner loop.
4. Compare identical outer predictions for PAD versus PAD+PRNU, with Gaussian fusion as the sole primary contrast and NCC/EC fusion as locked secondary contrasts.
5. Bootstrap complete acquisition islands with pairing preserved; never resample frames as independent evidence.

Full evidence and field-level requirements are in [fusion_feasibility.md](physres4_prnu_replication/fusion_feasibility.md).
"""
    ),
    markdown(
        r"""
## 10. What to test next

The confirmatory result changes the priority order. The next experiment should not deploy or fine-tune the failed CHI-frozen weights on these 20 test devices.
"""
    ),
    code(
        r"""
best_stress_method = stress_means.idxmax()
assert best_stress_method == "classic_ncc"
assert all(summary["decision"][method] == "NO-GO-ARM-A" for method in ADAPTIVE_ORDER)

next_tests = pd.DataFrame([
    {
        "Priority": 1,
        "Test": "Development-only transfer diagnosis",
        "Design": "Use separate webcam development devices and nested device/model holdout. Match the enrollment estimator and canvas used here; compare global CHI weights, webcam-development weights, model-conditioned weights, and simple uniform low-pass cutoffs.",
        "Why now": "Both CHI-frozen adaptive scorers lost badly even on clean files, pointing to cross-domain/estimator transfer failure rather than a codec-only problem.",
    },
    {
        "Priority": 2,
        "Test": "Shared transform registration",
        "Design": "For crop/scale, apply the known inverse transform and score identical common support for every method; then freeze a blind registration track selected only with classic NCC on development data.",
        "Why now": "Crop80 drove every method near chance, so geometry must be separated from spectral weighting.",
    },
    {
        "Priority": 3,
        "Test": "VISION native/platform video stress arm",
        "Design": "Keep source lineages intact; compare native H.264 with matched YouTube/WhatsApp descendants and documented stabilization strata. Use classic NCC as the primary reference unless a new adaptive method is frozen on disjoint development devices.",
        "Why now": "Arm A's H.264 is a real codec round-trip on still content, not native temporal capture.",
    },
    {
        "Priority": 4,
        "Test": "Prospective Arm B and PAD fusion",
        "Design": "Collect 10 disjoint acquisition islands / at least 20 units with separate enrollment and probe sessions, physical display IDs, subjects, operators, native video, stabilization, and lux-controlled low light; run nested island-held-out PAD versus PAD+PRNU.",
        "Why now": "Current PAD records cannot identify the requested leakage-safe fusion effect.",
    },
])
display(pd.DataFrame([{
    "Best observed Arm A scorer": METHOD_LABEL[best_stress_method],
    "Stress-macro rank-1": stress_means[best_stress_method],
    "Action on frozen GW/EC": "Stop / NO-GO; diagnose only on separate development devices",
}]))
display(next_tests)
"""
    ),
    markdown(
        r"""
## 11. Claim boundary and reproducibility handoff

Arm A can support only the decision encoded by the six frozen Arm A gates. A `GO-ARM-A` does not replace the prospective Arm B physical-capture protocol. Stabilization, genuine low light, and native video remain `NOT TESTED`; independently timed sessions are `NOT ESTABLISHED` by Arm A.

- [Locked configuration](physres4_prnu_replication/locked_replication_config.json)
- [Frozen weights](physres4_prnu_replication/frozen_weights.json)
- [Outcome-blind amendment](physres4_prnu_replication/outcome_blind_amendment.md)
- [Preregistration draft](physres4_prnu_replication/preregistration_draft.md)
- [Data provenance](physres4_prnu_replication/data_provenance.md)
- [Data protocol audit](physres4_prnu_replication/data_protocol_audit.md)
- [PAD-fusion feasibility audit](physres4_prnu_replication/fusion_feasibility.md)
- [Corrected analysis source](physres4_prnu_replication/run_replication.py)
- [Notebook-builder source](physres4_prnu_replication/build_notebook.py)
- [Independent result audit](physres4_prnu_replication/artifacts/prnu_bench_20/result_audit.json)
- [Completed result artifacts](physres4_prnu_replication/artifacts/prnu_bench_20/)

External dataset sources: [PRNU-Bench paper](https://arxiv.org/html/2509.17581) and [official immutable dataset revision](https://huggingface.co/datasets/unibuc-cs/PRNU/tree/3cd515c8e989c9f7b1f2c8b8af232a6f341714dd).
"""
    ),
    code(
        r"""
artifact_handoff = pd.DataFrame([
    {
        "Artifact": filename,
        "Notebook-relative path": str((ARTIFACTS / filename).relative_to(NOTEBOOK_DIR)),
        "SHA-256": digest,
    }
    for filename, digest in summary["hashes"]["result_artifacts"].items()
] + [{
    "Artifact": "summary.json",
    "Notebook-relative path": str(required["summary"].relative_to(NOTEBOOK_DIR)),
    "SHA-256": sha256_file(required["summary"]),
}])
display(artifact_handoff)

display(pd.DataFrame([{
    "Artifact": "result_audit.json (independent; written after summary.json)",
    "Notebook-relative path": str(required["result_audit"].relative_to(NOTEBOOK_DIR)),
    "SHA-256": result_audit_sha256,
    "Status": result_audit["status"],
}]))

unsupported = pd.DataFrame([
    {"Claim": key.replace("_", " ").title(), "Status": "NOT TESTED", "Reason": value}
    for key, value in summary["unavailable_conditions"].items()
])
unsupported = pd.concat([
    unsupported,
    pd.DataFrame([
        {"Claim": "Independent timed sessions", "Status": "NOT ESTABLISHED", "Reason": summary["claim_boundary"]},
        {"Claim": "PAD + PRNU fusion", "Status": "NO CONFIRMATORY RESULT", "Reason": summary["fusion_boundary"]},
        {"Claim": "Liveness / face / metadata authenticity", "Status": "OUT OF SCOPE", "Reason": "Sensor attribution cannot establish these properties."},
    ])
], ignore_index=True)
display(unsupported)
print("Report complete: all result tables above came from checksum-verified completed artifacts.")
"""
    ),
]

# No decision is rendered until the independent audit, recorded hashes, full
# tensor, and recomputed gates have passed.  The first nine authored cells are
# title/setup, executive (three cells), then integrity (four cells); reorder
# those two report sections while preserving every later section.
cells = cells[:2] + cells[5:9] + cells[2:5] + cells[9:]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(f"Wrote {OUTPUT}")
