#!/usr/bin/env python3
"""Build the immutable-artifact PHYSRES5 results notebook.

The notebook never decodes study media, extracts PRNU, fits weights, selects a
factor, or recomputes a test decision.  It reports checksum-pinned completed
artifacts and the separately implemented independent verification.
"""

from pathlib import Path

import nbformat as nbf


OUTPUT = Path("/Users/rick/Downloads/PHYSRES5_PRNU_transfer_registration_results.ipynb")


def markdown(value: str):
    return nbf.v4.new_markdown_cell(value.strip())


def code(value: str):
    return nbf.v4.new_code_cell(value.strip())


cells = [
    markdown(
        r"""
# PHYSRES5 — PRNU weight transfer and shared registration

## Fresh 20-webcam sealed test, real codecs, and the next physical PAD-fusion study

This executed notebook reports a results-aware follow-on experiment with a
previously unopened 20-device test cohort. It asks whether the earlier spectral
failure was caused by pipeline/domain mismatch, whether one shared crop/scale
operator improves classic NCC, and what evidence still requires VISION or a
prospective ten-island capture.

**Primary attribution scorer:** globally centered spatial NCC.  
**Secondary enhancement:** development-selected, webcam-matched radial weighting.  
**No test fitting:** weights and registration factors were frozen before the
first TEST20 pixel was downloaded.
"""
    ),
    code(
        r"""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import os

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/physres5-notebook-matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image as DisplayImage, Markdown, display

pd.set_option("display.max_columns", 100)
pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 180)
plt.rcParams.update({
    "figure.dpi": 125,
    "savefig.dpi": 125,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "font.size": 10,
})

def show_figure(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=125, bbox_inches="tight")
    display(DisplayImage(data=buffer.getvalue()))
    plt.close(fig)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def sha256_file(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

candidates = [Path.cwd() / "physres5_prnu_transfer_registration", Path.cwd()]
PROJECT = next((path for path in candidates if (path / "locked_config.json").is_file()), None)
assert PROJECT is not None, "Run from /Users/rick/Downloads or the PHYSRES5 project directory"
DEV = PROJECT / "artifacts" / "development"
TEST = PROJECT / "artifacts" / "sealed_test"

paths = {
    "config": PROJECT / "locked_config.json",
    "protocol": PROJECT / "protocol.md",
    "amendment": PROJECT / "pre_payload_amendment.md",
    "pre_score_log": PROJECT / "pre_score_implementation_log.md",
    "experiment": PROJECT / "experiment.py",
    "prepare_data": PROJECT / "prepare_data.py",
    "frozen": PROJECT / "artifacts" / "frozen_dev_choices.json",
    "test_open": PROJECT / "artifacts" / "sealed_test_open_receipt.json",
    "summary": TEST / "test_summary.json",
    "verification": PROJECT / "artifacts" / "independent_verification.json",
    "vision": PROJECT / "artifacts" / "vision_preflight.json",
    "capture_protocol": PROJECT / "ten_island_capture_protocol.md",
    "dev_aggregate": DEV / "oof_aggregate_metrics.csv",
    "dev_conditions": DEV / "oof_method_metrics.csv",
    "dev_registration": DEV / "registration_factor_metrics.csv",
    "test_aggregate": TEST / "aggregate_metrics.csv",
    "test_conditions": TEST / "method_metrics.csv",
    "test_registration": TEST / "registration_factor_metrics.csv",
    "test_queries": TEST / "query_metrics.csv",
    "bootstrap": TEST / "bootstrap_summary.csv",
    "diagnostics": TEST / "weight_transfer_diagnostics.csv",
    "transform_provenance": TEST / "transform_provenance.csv",
    "test_manifest": PROJECT / "data" / "sealed_test" / "manifest.json",
    "dev_manifest": PROJECT / "data" / "development" / "manifest.json",
    "test_receipt": PROJECT / "data" / "sealed_test" / "download_receipt.json",
    "dev_receipt": PROJECT / "data" / "development" / "download_receipt.json",
    "legacy": PROJECT.parent / "physres4_prnu_replication" / "frozen_weights.json",
}
missing = [str(path) for path in paths.values() if not path.is_file()]
assert not missing, "Missing completed artifacts:\n" + "\n".join(missing)

config = read_json(paths["config"])
frozen = read_json(paths["frozen"])
summary = read_json(paths["summary"])
verification = read_json(paths["verification"])
vision = read_json(paths["vision"])
legacy = read_json(paths["legacy"])
dev_aggregate = pd.read_csv(paths["dev_aggregate"])
dev_conditions = pd.read_csv(paths["dev_conditions"])
dev_registration = pd.read_csv(paths["dev_registration"])
test_aggregate = pd.read_csv(paths["test_aggregate"])
test_conditions = pd.read_csv(paths["test_conditions"])
test_registration = pd.read_csv(paths["test_registration"])
test_queries = pd.read_csv(paths["test_queries"])
bootstrap = pd.read_csv(paths["bootstrap"])
diagnostics = pd.read_csv(paths["diagnostics"])
transform_provenance = pd.read_csv(paths["transform_provenance"])

METHOD_LABEL = {
    "classic_ncc": "Classic NCC",
    "legacy_chi_empirical_cutoff": "Legacy CHI empirical",
    "legacy_chi_gaussian": "Legacy CHI Gaussian",
    "uniform_band_sum": "Uniform band sum",
    "webcam_empirical_cutoff": "Webcam empirical",
    "webcam_gaussian": "Webcam Gaussian",
}
CONDITION_ORDER = ["clean", "jpeg70", "jpeg30", "h264_crf23", "h264_crf35", "crop80", "scale50"]
CONDITION_LABEL = {
    "clean": "Clean PNG", "jpeg70": "JPEG Q70", "jpeg30": "JPEG Q30",
    "h264_crf23": "H.264 CRF23", "h264_crf35": "H.264 CRF35",
    "crop80": "Crop 80%", "scale50": "Scale 50%",
}
COLORS = {
    "classic_ncc": "#355C7D",
    "legacy_chi_empirical_cutoff": "#9A9A9A",
    "webcam_empirical_cutoff": "#00A896",
    "webcam_gaussian": "#F28E2B",
    "uniform_band_sum": "#9C6ADE",
}
print(f"Loaded completed PHYSRES5 artifacts from {PROJECT}")
"""
    ),
    markdown(
        r"""
## Integrity and chronology gate

The report is rendered only after the independent verifier passes. The checks
below also anchor the development freeze to the receipt written before the first
TEST20 byte, verify all result hashes, and confirm the complete 20×4 design.
"""
    ),
    code(
        r"""
assert summary["status"] == "SEALED_TEST_SCORED_ONCE_WITH_FROZEN_DEVELOPMENT_CHOICES"
assert frozen["status"] == "FROZEN_BEFORE_SEALED_TEST_PIXEL_DOWNLOAD"
assert verification["status"] == "PASS", verification
assert summary["protocol_id"] == frozen["protocol_id"] == config["protocol_id"]
assert summary["n_devices"] == 20 and summary["n_queries"] == 80
assert test_queries["query_sensor"].nunique() == 20
assert set(test_queries.groupby(["query_sensor", "condition", "method"]).size()) == {4}
assert int(test_queries["top_score_tie_size"].gt(1).sum()) == 0
assert np.isfinite(test_queries[["rank", "rank1", "reciprocal_rank"]].to_numpy()).all()

open_receipt = read_json(paths["test_open"])
assert open_receipt["frozen_dev_choices_sha256"] == sha256_file(paths["frozen"])
assert open_receipt["sealed_test_manifest_sha256"] == sha256_file(paths["test_manifest"])
for name, expected in summary["hashes"]["result_artifacts"].items():
    assert sha256_file(TEST / name) == expected, name

integrity = pd.DataFrame([
    {"Check": "Independent recomputation", "Result": verification["status"]},
    {"Check": "Fresh test physical devices", "Result": summary["n_devices"]},
    {"Check": "Test queries", "Result": summary["n_queries"]},
    {"Check": "Gallery targets/query", "Result": 20},
    {"Check": "Strict top-score ties", "Result": summary["strict_top_ties"]["method_query_condition_groups"]},
    {"Check": "Device bootstrap draws", "Result": config["bootstrap"]["replicates"]},
    {"Check": "Frozen choices SHA-256", "Result": sha256_file(paths["frozen"])},
    {"Check": "TEST cache SHA-256", "Result": summary["hashes"]["sealed_test_feature_cache_sha256"]},
])
display(integrity)
print("Integrity/chronology gate: PASS")
"""
    ),
    markdown("## Best fresh-test results"),
    code(
        r"""
b = bootstrap.set_index("endpoint")
selected = summary["selected_adaptive_candidate"]
selected_label = METHOD_LABEL[selected]
gap = summary["crop_gap_diagnostic"]

display(Markdown(f'''
### Outcome

1. **Pipeline-matched spectral weighting transferred.** `{selected}` reached
   **{test_aggregate.set_index('method').loc[selected, 'device_macro_stress_rank1']:.2%}**
   device-macro stress rank-1 versus
   **{test_aggregate.set_index('method').loc['classic_ncc', 'device_macro_stress_rank1']:.2%}**
   for classic NCC: **+{b.loc['adaptive_stress','estimate']:.2%}**,
   paired 95% device-bootstrap CI
   **[{b.loc['adaptive_stress','lo95']:.2%}, {b.loc['adaptive_stress','hi95']:.2%}]**.
   Every promotion gate passed. Classic NCC nevertheless remains the primary
   attribution scorer; this is a promoted secondary enhancement.

2. **Shared crop registration transferred.** The DEV-frozen 0.80 operator raised
   same-support crop rank-1 from **{gap['raw_crop_same_support_rank1']:.2%}** to
   **{gap['registered_crop_same_support_rank1']:.2%}**:
   **+{b.loc['registration_crop80','estimate']:.2%}**,
   95% CI **[{b.loc['registration_crop80','lo95']:.2%},
   {b.loc['registration_crop80','hi95']:.2%}]**. It closed
   **{gap['fraction_clean_to_raw_crop_gap_closed']:.2%}** of the clean-to-raw-crop gap.

3. **The matched scale operator did not transfer.** Frozen 0.50 changed rank-1 by
   **{b.loc['registration_scale50','estimate']:.2%}**,
   95% CI **[{b.loc['registration_scale50','lo95']:.2%},
   {b.loc['registration_scale50','hi95']:.2%}]**. It failed the −2.5-point
   non-inferiority bound and cannot be promoted.
'''))

overview = pd.DataFrame([
    {"Endpoint": "Matched empirical — stress", "Baseline": "Classic NCC", "Baseline rank-1": test_aggregate.set_index('method').loc['classic_ncc','device_macro_stress_rank1'], "Frozen method rank-1": test_aggregate.set_index('method').loc[selected,'device_macro_stress_rank1'], "Delta": b.loc['adaptive_stress','estimate'], "95% CI": f"[{b.loc['adaptive_stress','lo95']:.3f}, {b.loc['adaptive_stress','hi95']:.3f}]", "Verdict": "PASS"},
    {"Endpoint": "Matched empirical — clean", "Baseline": "Classic NCC", "Baseline rank-1": test_aggregate.set_index('method').loc['classic_ncc','device_macro_clean_rank1'], "Frozen method rank-1": test_aggregate.set_index('method').loc[selected,'device_macro_clean_rank1'], "Delta": b.loc['adaptive_clean','estimate'], "95% CI": f"[{b.loc['adaptive_clean','lo95']:.3f}, {b.loc['adaptive_clean','hi95']:.3f}]", "Verdict": "PASS"},
    {"Endpoint": "Crop registration 0.80", "Baseline": "Raw same-support NCC", "Baseline rank-1": gap['raw_crop_same_support_rank1'], "Frozen method rank-1": gap['registered_crop_same_support_rank1'], "Delta": b.loc['registration_crop80','estimate'], "95% CI": f"[{b.loc['registration_crop80','lo95']:.3f}, {b.loc['registration_crop80','hi95']:.3f}]", "Verdict": "PASS"},
    {"Endpoint": "Scale matched operator 0.50", "Baseline": "Raw same-support NCC", "Baseline rank-1": float(test_registration.query("kind == 'scale50' and factor == 1.0").device_macro_rank1.iloc[0]), "Frozen method rank-1": float(test_registration.query("kind == 'scale50' and factor == 0.5").device_macro_rank1.iloc[0]), "Delta": b.loc['registration_scale50','estimate'], "95% CI": f"[{b.loc['registration_scale50','lo95']:.3f}, {b.loc['registration_scale50','hi95']:.3f}]", "Verdict": "FAIL"},
])
for column in ["Baseline rank-1", "Frozen method rank-1", "Delta"]:
    overview[column] = overview[column].map(lambda value: f"{value:.2%}")
display(overview)
"""
    ),
    markdown(
        r"""
## 1. Weight-transfer diagnosis

The old weights were not merely weak; they were learned under a different
camera domain, resolution, fingerprint estimator, and codec proxy. This study
holds the extractor/resolution/condition pipeline constant between DEV20 and
TEST20. A strong fresh-test gain by refitted weights, alongside failure of the
legacy controls, is compatible with the mismatch hypothesis. It does **not**
separately identify which mismatch caused how much of the failure.
"""
    ),
    code(
        r"""
method_order = [
    "classic_ncc", "legacy_chi_empirical_cutoff", "legacy_chi_gaussian",
    "uniform_band_sum", "webcam_empirical_cutoff", "webcam_gaussian",
]
labels = [METHOD_LABEL[item] for item in method_order]
x = np.arange(len(method_order))
width = 0.36
dev_values = dev_aggregate.set_index("method").loc[method_order, "device_macro_stress_rank1"].to_numpy()
test_values = test_aggregate.set_index("method").loc[method_order, "device_macro_stress_rank1"].to_numpy()
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.bar(x - width/2, dev_values, width, label="DEV20 OOF", color="#8CB3D9")
ax.bar(x + width/2, test_values, width, label="Fresh TEST20", color="#00A896")
ax.set_xticks(x, labels, rotation=23, ha="right")
ax.set_ylabel("Device-macro stress rank-1")
ax.set_ylim(0, 0.75)
ax.set_title("Pipeline-matched weights transfer; legacy CHI weights do not")
ax.legend(frameon=False)
for container in ax.containers:
    ax.bar_label(container, labels=[f"{value:.1%}" for value in container.datavalues], padding=2, fontsize=8)
show_figure(fig)

display(test_aggregate.assign(method=test_aggregate.method.map(METHOD_LABEL)).rename(columns={
    "method": "Method", "device_macro_stress_rank1": "Stress rank-1",
    "device_macro_clean_rank1": "Clean rank-1", "device_macro_stress_mrr": "Stress MRR",
    "device_macro_clean_mrr": "Clean MRR", "n_devices": "Devices",
}).sort_values("Stress rank-1", ascending=False).style.format({
    "Stress rank-1": "{:.2%}", "Clean rank-1": "{:.2%}", "Stress MRR": "{:.3f}", "Clean MRR": "{:.3f}",
}))
"""
    ),
    code(
        r"""
pivot = test_conditions.pivot(index="condition", columns="method", values="device_macro_rank1").reindex(CONDITION_ORDER)
fig, ax = plt.subplots(figsize=(10.5, 4.8))
for method in ("classic_ncc", "webcam_empirical_cutoff", "legacy_chi_empirical_cutoff"):
    ax.plot(
        np.arange(len(CONDITION_ORDER)), pivot[method], marker="o", linewidth=2.2,
        label=METHOD_LABEL[method], color=COLORS[method],
    )
ax.set_xticks(np.arange(len(CONDITION_ORDER)), [CONDITION_LABEL[item] for item in CONDITION_ORDER], rotation=22, ha="right")
ax.set_ylabel("Fresh TEST20 device-macro rank-1")
ax.set_ylim(0, 1.0)
ax.set_title("The refit gain is broad, but it does not solve crop geometry")
ax.legend(frameon=False, ncol=3, loc="lower left")
show_figure(fig)

condition_deltas = bootstrap[
    bootstrap.endpoint.isin([f"adaptive_{item}" for item in CONDITION_ORDER if item != "clean"])
][["endpoint", "estimate", "lo95", "hi95"]].copy()
condition_deltas["Condition"] = condition_deltas.endpoint.str.replace("adaptive_", "", regex=False).map(CONDITION_LABEL)
display(condition_deltas[["Condition", "estimate", "lo95", "hi95"]].rename(columns={
    "estimate": "Rank-1 delta", "lo95": "CI low", "hi95": "CI high"
}).style.format({"Rank-1 delta": "{:+.2%}", "CI low": "{:+.2%}", "CI high": "{:+.2%}"}))
"""
    ),
    code(
        r"""
conditions_to_plot = ["clean", "h264_crf35", "crop80"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
centers = np.asarray(frozen["weights"]["clean"]["effect"]) * 0 + (np.arange(20) + 0.5) / 20
for ax, condition in zip(axes, conditions_to_plot):
    old = np.asarray(legacy["weights"][condition]["empirical_cutoff"], dtype=float)
    fresh = np.asarray(frozen["weights"][condition]["webcam_empirical_cutoff"], dtype=float)
    old = old / (np.sum(np.abs(old)) + 1e-20)
    fresh = fresh / (np.sum(np.abs(fresh)) + 1e-20)
    ax.step(centers, old, where="mid", label="Legacy CHI", color="#999999", linewidth=2)
    ax.step(centers, fresh, where="mid", label="Webcam-matched", color="#00A896", linewidth=2)
    ax.set_title(CONDITION_LABEL[condition])
    ax.set_xlabel("Normalized radial frequency")
axes[0].set_ylabel("L1-normalized empirical weight")
axes[0].legend(frameon=False)
fig.suptitle("The learned spectral shapes changed materially under the matched pipeline", y=1.03)
show_figure(fig)

diag_view = diagnostics[["condition", "legacy_method", "matched_webcam_method", "weight_cosine", "weight_pearson", "unit_l1_distance"]].copy()
display(diag_view.style.format({"weight_cosine": "{:.3f}", "weight_pearson": "{:.3f}", "unit_l1_distance": "{:.3f}"}))
"""
    ),
    markdown(
        r"""
## 2. Shared registration with classic NCC primary

The query residual and intensity were never warped. For each condition, the
same floating-point operator was applied to every enrolled fingerprint, and all
targets used the same fixed 64-pixel support. Factor 1.0 was asserted to equal
raw same-support NCC to numerical tolerance.

- For `crop80`, transforming the fingerprint by the frozen retained fraction is
  coordinate registration.
- For `scale50`, the net geometry is identity and downsampling is non-invertible;
  the transformed fingerprint is therefore a **matched forward filter**, not an
  inverse registration.
"""
    ),
    code(
        r"""
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, kind, title in zip(axes, ["crop80", "scale50"], ["Crop 80%", "Scale 50% matched filter"]):
    dev = dev_registration[dev_registration.kind.eq(kind)].sort_values("factor")
    test = test_registration[test_registration.kind.eq(kind)].sort_values("factor")
    frozen_factor = summary["selected_registration"][kind]
    ax.plot(dev.factor, dev.device_macro_rank1, marker="o", label="DEV20", color="#355C7D")
    ax.plot(test.factor, test.device_macro_rank1, marker="o", label="Fresh TEST20", color="#00A896")
    ax.axvline(frozen_factor, color="#D1495B", linestyle="--", label="DEV-frozen factor")
    ax.axvline(1.0, color="#777777", linestyle=":", label="Raw identity")
    ax.set_title(title)
    ax.set_xlabel("Common factor applied to every fingerprint")
    ax.set_ylim(0, 0.9)
axes[0].set_ylabel("Device-macro rank-1 on fixed support")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.08))
fig.suptitle("Only the DEV-frozen factor is confirmatory; other TEST points are diagnostics")
show_figure(fig)

display(test_registration.rename(columns={
    "kind": "Condition", "factor": "Factor", "device_macro_rank1": "Rank-1",
    "device_macro_mrr": "MRR", "n_devices": "Devices",
}).style.format({"Factor": "{:.2f}", "Rank-1": "{:.2%}", "MRR": "{:.3f}"}))
display(Markdown(
    "**Important:** TEST factors 0.65 and 0.80 look better than frozen 0.50 in the scale diagnostic, "
    "but choosing either after seeing TEST would be leakage. The only valid scale verdict is the frozen 0.50 failure."
))
"""
    ),
    code(
        r"""
forest_order = ["adaptive_stress", "adaptive_clean", "registration_crop80", "registration_scale50"]
forest_label = {
    "adaptive_stress": "Matched weighting — stress",
    "adaptive_clean": "Matched weighting — clean",
    "registration_crop80": "Crop registration 0.80",
    "registration_scale50": "Scale matched filter 0.50",
}
forest = bootstrap.set_index("endpoint").loc[forest_order]
y = np.arange(len(forest_order))[::-1]
estimate = forest.estimate.to_numpy() * 100
lo = forest.lo95.to_numpy() * 100
hi = forest.hi95.to_numpy() * 100
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.errorbar(estimate, y, xerr=np.vstack([estimate-lo, hi-estimate]), fmt="o", capsize=4, color="#355C7D")
ax.axvline(0, color="#333333", linewidth=1)
ax.axvline(-2.5, color="#D1495B", linestyle=":", linewidth=1, label="Scale NI bound −2.5 pp")
ax.set_yticks(y, [forest_label[item] for item in forest_order])
ax.set_xlabel("Paired device-macro rank-1 delta (percentage points), 95% CI")
ax.set_title("Fresh TEST20 confirmatory effects")
ax.legend(frameon=False)
show_figure(fig)
"""
    ),
    markdown("## 3. Decision gates"),
    code(
        r"""
gate_rows = []
for family, values in summary["decision_gates"].items():
    for gate, value in values.items():
        if isinstance(value, bool):
            gate_rows.append({"Family": family, "Gate": gate, "Pass": value})
gates = pd.DataFrame(gate_rows)
display(gates)

verdict = pd.DataFrame([
    {"Arm": "Webcam-matched empirical weighting", "Confirmatory verdict": "PASS — secondary enhancement", "Primary NCC displaced?": "No"},
    {"Arm": "Shared crop registration 0.80", "Confirmatory verdict": "PASS", "Primary NCC displaced?": "No; it improves NCC alignment"},
    {"Arm": "Scale matched forward filter 0.50", "Confirmatory verdict": "FAIL non-inferiority", "Primary NCC displaced?": "No"},
])
display(verdict)
"""
    ),
    markdown(
        r"""
## 4. VISION native/platform arm: blocked, not simulated

The locked 240-file D01–D20 manifest includes five flat references, four
natural-image checks, and one matched native/YouTube/WhatsApp indoor-panrot
triplet per device. The live tool makes only HEAD and zero-body range probes.
It has no downloader.
"""
    ),
    code(
        r"""
v = vision["summary"]
vision_table = pd.DataFrame([
    {"Item": "Preflight time (UTC)", "Value": vision["generated_at_utc"]},
    {"Item": "Manifest rows", "Value": v["manifest_rows"]},
    {"Item": "Official-host successful HEAD", "Value": v["head_success_count"]},
    {"Item": "Known media sizes", "Value": v["known_size_count"]},
    {"Item": "Media bytes read", "Value": vision["safety_invariant"]["media_response_body_bytes_read"]},
    {"Item": "Download authorized", "Value": v["download_authorized"]},
    {"Item": "Decision", "Value": v["decision"]},
])
display(vision_table)
display(pd.DataFrame({"Blocking reason": vision["blockers"]}))
display(Markdown(
    "The official host timed out at the sentinel, all 240 sizes remain unknown, and media-use terms are unresolved. "
    "No claimed native/platform result is available, and no local FFmpeg proxy is substituted. "
    "See the [official VISION dataset page](https://lesc.dinfo.unifi.it/VISION/) and "
    "[VISION paper](https://link.springer.com/article/10.1186/s13635-017-0067-2)."
))
"""
    ),
    markdown(
        r"""
## 5. Prospective ten-island PAD + PRNU fusion

The physical study is a preregistration-ready template, not a completed result.
It uses metadata as **cryptographic lineage and split control**, never as a
predictive shortcut: device, display, subject, operator, room, session, source,
and derivative hashes stay entangled in the audit graph while remaining absent
from PAD/fusion inputs.
"""
    ),
    code(
        r"""
capture_text = paths["capture_protocol"].read_text(encoding="utf-8")
for required_text in [
    "I01", "five", "2,400", "4,800", "500 ± 50 lux", "5 ± 1 lux",
    "five outer folds", "20,000", "0.03", "Fisher-z",
]:
    assert required_text.lower() in capture_text.lower(), required_text

design = pd.DataFrame([
    {"Design element": "Independent units", "Preregistration template": "10 islands; 2 same-model serialized cameras, 2 displays, 5 subjects, 2 exclusive operators per island"},
    {"Design element": "True sessions", "Preregistration template": "E enrollment; P1 ≥48 h later; P2 ≥7 d after P1; remount/restart/randomize"},
    {"Design element": "Physical conditions", "Preregistration template": "500±50 lux and 5±1 lux; native stabilization OFF/ON"},
    {"Design element": "Volume", "Preregistration template": "240 clips/island = 2,400; optional second take declared up front = 4,800"},
    {"Design element": "Outer evaluation", "Preregistration template": "5 folds × 2 wholly held-out islands"},
    {"Design element": "Inner evaluation", "Preregistration template": "4 folds × 2 islands; cross-fitted PAD logits only"},
    {"Design element": "Fusion", "Preregistration template": "Ridge logistic: calibrated PAD logit + Fisher-z classic declared-recorder NCC"},
    {"Design element": "Promotion gate", "Preregistration template": "AUC gain ≥0.03; 20k island-bootstrap CI excludes 0; BPCER loss ≤0.01; no condition AUC loss >0.03"},
])
display(design)
display(Markdown(f"Full protocol: `{paths['capture_protocol']}`"))
"""
    ),
    markdown(
        r"""
## What to test next

1. **Run the ten-island physical capture next.** It is the only planned arm that
   can establish dated sessions, measured low light, native stabilization,
   physical displays, face PAD, and genuinely nested PAD+PRNU fusion.
2. **Use fixed-support classic centered NCC as the PRNU fusion feature.** Keep camera,
   display, subject, operator, filename, codec tags, and timestamps out of the
   model; retain them only for island splits, QC, and subgroup audits.
3. **Reopen VISION only after both blockers clear:** official payload access and
   a checksum-pinned human review of media-use/privacy terms. Then test native
   versus YouTube/WhatsApp and stabilization strata with no proxy substitution.
4. **Do not promote a new scale factor from this TEST curve.** If scale filtering
   remains interesting, preregister 0.65/0.80 on a new development set and test
   once on another untouched model/session cohort.
5. **Replicate crop registration beyond Hama C-400.** Use a new webcam model and
   real camera/video crop or stabilization transforms; the current claim is
   synthetic crop on same-model, distinct-view stills.
"""
    ),
    markdown(
        r"""
## Claim boundary and limitations

- This is fresh Hama-C-400-to-Hama-C-400, distinct-view evidence. Public
  metadata do not establish a dated interval between views.
- The stress images are real JPEG and real libx264 encodes of still frames, not
  genuine platform video. VISION remains blocked.
- Weight comparisons support a combined pipeline/domain mismatch explanation;
  they do not isolate resolution, extractor, camera domain, or codec effects.
- Crop/scale manipulations are synthetic and known. No target-specific or
  test-selected registration was permitted.
- Sensor attribution is not face identity, liveness, authorship, or semantic
  authenticity. Those require the prospective nested PAD experiment.
"""
    ),
    markdown("## Reproducibility handoff"),
    code(
        r"""
handoff = pd.DataFrame([
    {"Artifact": "Independent verification", "Path": str(paths["verification"]), "SHA-256": sha256_file(paths["verification"])},
    {"Artifact": "Sealed summary", "Path": str(paths["summary"]), "SHA-256": sha256_file(paths["summary"])},
    {"Artifact": "Frozen DEV choices", "Path": str(paths["frozen"]), "SHA-256": sha256_file(paths["frozen"])},
    {"Artifact": "TEST open anchor", "Path": str(paths["test_open"]), "SHA-256": sha256_file(paths["test_open"])},
    {"Artifact": "Locked configuration", "Path": str(paths["config"]), "SHA-256": sha256_file(paths["config"])},
    {"Artifact": "Experiment implementation", "Path": str(paths["experiment"]), "SHA-256": sha256_file(paths["experiment"])},
    {"Artifact": "VISION preflight", "Path": str(paths["vision"]), "SHA-256": sha256_file(paths["vision"])},
    {"Artifact": "Ten-island protocol", "Path": str(paths["capture_protocol"]), "SHA-256": sha256_file(paths["capture_protocol"])},
])
display(handoff)

print("Final notebook verdict:")
print("  PASS — webcam-matched empirical weighting as a secondary enhancement")
print("  PASS — shared 0.80 crop registration with classic NCC")
print("  FAIL — frozen 0.50 scale matched operator")
print("  BLOCKED — VISION native/platform payload and terms")
print("  NEXT — preregister and execute the ten-island nested PAD+NCC capture")
"""
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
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
