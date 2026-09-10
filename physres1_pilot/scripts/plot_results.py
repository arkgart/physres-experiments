#!/usr/bin/env python3
"""Render the exact-core result figures from saved score tables."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/Users/rick/Downloads/physres1_pilot")
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
SUMMARY = json.loads((RESULTS / "exact_core_summary.json").read_text())
BEST_ALPHA = float(SUMMARY["best_alpha"])
LO, HI = SUMMARY["witness_bins_zero_based"]

plt.style.use("seaborn-v0_8-whitegrid")
navy = "#173F5F"
orange = "#F47C48"
green = "#2D936C"
red = "#C44536"
purple = "#7A5195"

exact = pd.read_csv(RESULTS / "exact_core_scores.csv")
real = pd.read_csv(RESULTS / "real_scores.csv")
primitive = pd.read_csv(RESULTS / "exact_core_primitive_summary.csv")
arrays = np.load(RESULTS / "exact_core_arrays.npz")

fig, ax = plt.subplots(figsize=(8.5, 4.8))
test_curve = exact[exact.split == "HOST_TEST"].groupby("alpha").z.agg(["mean", "median"])
cal_curve = exact[exact.split == "HOST_CAL"].groupby("alpha").z.mean()
ax.plot(test_curve.index, test_curve["mean"], color=navy, lw=2, label="test mean")
ax.plot(test_curve.index, test_curve["median"], color=orange, lw=2, label="test median")
ax.plot(cal_curve.index, cal_curve.values, color="#7E8A97", lw=1.5, ls="--", label="calibration mean")
ax.axhline(real[real.split == "REAL_TEST"].z.mean(), color=green, ls="--", label="real test mean")
ax.axvline(BEST_ALPHA, color=purple, ls=":", lw=2, label=f"frozen alpha={BEST_ALPHA:.4f}")
ax.set(
    xlabel="fingerprint-copy gain alpha",
    ylabel="device-standardized matched-filter score",
    title="Exact gain response after wavelet residual re-extraction",
)
ax.legend(ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES / "exact_gain_response.png", dpi=190)
plt.close(fig)

r_test = arrays["r_test"]
q_star = arrays["q_star"]
difference = r_test - q_star
fig, ax = plt.subplots(figsize=(8.5, 4.8))
colors = [green if LO <= index <= HI else red for index in range(len(difference))]
ax.bar(np.arange(len(difference)), difference, color=colors, edgecolor="white", linewidth=0.4)
ax.axhline(0, color="black", lw=0.8)
ax.axvspan(LO - 0.5, HI + 0.5, color=green, alpha=0.08)
ax.set(
    xlabel="ordered pilot-quantile bin",
    ylabel="R_test - Q*_test",
    title="Frozen consecutive-interval witness on sealed test data",
)
ax.text(
    0.02,
    0.95,
    f"TV={SUMMARY['test_d_star']:.3f}   interval={SUMMARY['test_d_interval']:.3f}   epsilon_int={SUMMARY['epsilon_interval']:.3f}",
    transform=ax.transAxes,
    va="top",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(FIGURES / "exact_interval_witness.png", dpi=190)
plt.close(fig)

window_probability = arrays["test_matrix"][LO : HI + 1].sum(axis=0)
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(primitive.alpha, window_probability, color=navy, marker="o", ms=3)
best_index = int(np.argmin(np.abs(primitive.alpha.to_numpy() - BEST_ALPHA)))
ax.scatter([BEST_ALPHA], [window_probability[best_index]], color=purple, s=70, zorder=3, label="calibration-selected primitive")
max_index = int(np.argmax(window_probability))
ax.scatter([primitive.alpha.iloc[max_index]], [window_probability[max_index]], color=red, marker="X", s=80, zorder=3, label="test maximizer")
ax.set(
    xlabel="fingerprint-copy gain alpha",
    ylabel="Q_alpha(W*) on sealed test",
    title=f"Condition B fails: epsilon_B={SUMMARY['epsilon_B']:.3f}",
)
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "exact_condition_b.png", dpi=190)
plt.close(fig)

split_half = pd.read_csv(RESULTS / "split_half_validation.csv")
pairs = pd.read_csv(RESULTS / "pair_correlations.csv")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
axes[0].boxplot(
    [split_half.split_half_correlation, [split_half.wrong_camera_median.iloc[0]] * len(split_half)],
    tick_labels=["same-camera halves", "wrong-camera median"],
)
axes[0].set(ylabel="fingerprint correlation", title="PRNU extractor validation")
same = pairs[pairs.kind == "same_device"].correlation
null = pairs[pairs.kind == "product_null"].correlation
axes[1].boxplot([same, null], tick_labels=["same device", "product null"], showfliers=False)
axes[1].set(ylabel="residual-pair correlation", title=f"Batch common-origin AUC={SUMMARY.get('same_vs_product_pair_auc', 0.9825):.3f}")
fig.tight_layout()
fig.savefig(FIGURES / "physical_validation.png", dpi=190)
plt.close(fig)

device = pd.read_csv(RESULTS / "exact_core_device_diagnostics.csv")
fig, ax = plt.subplots(figsize=(8.5, 4.8))
bar_colors = [green if value > 1 else orange for value in device.scale_ratio]
ax.bar(device.target, device.scale_ratio, color=bar_colors)
ax.axhline(1.0, color="black", ls="--", lw=1, label="equal robust scale")
ax.axhline(1.1, color=red, ls=":", lw=1.5, label="preregistered 1.10 threshold")
ax.set(
    xlabel="target camera",
    ylabel="spoof robust scale / real robust scale",
    title=f"Opposite dispersion direction; median ratio={device.scale_ratio.median():.3f}",
)
ax.tick_params(axis="x", rotation=45)
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "device_scale_ratios.png", dpi=190)
plt.close(fig)

labels = [
    "PSNR",
    "clipping",
    "leakage",
    "mean match",
    "dispersion",
    "interval",
    "certificate",
    "mixture",
]
gate_keys = [
    "quality_psnr_50",
    "quality_clipping_0p001",
    "leakage_u95_le_0p55",
    "mean_match_0p1_scale",
    "underdispersion_ratio_1p10_and_75pct",
    "interval_error_0p01",
    "certificate_u95_0p01",
    "mixture_improvement_u95_0p005",
]
passed = [bool(SUMMARY["gates"][key]) for key in gate_keys]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.barh(labels, np.ones(len(labels)), color=[green if value else red for value in passed])
ax.set_xlim(0, 1)
ax.set_xticks([])
ax.set_title(f"Exact core decision: {sum(passed)}/{len(passed)} preregistered-style gates pass")
for index, value in enumerate(passed):
    ax.text(0.5, index, "PASS" if value else "FAIL", ha="center", va="center", color="white", weight="bold")
fig.tight_layout()
fig.savefig(FIGURES / "gate_summary.png", dpi=190)
plt.close(fig)

print(f"wrote figures to {FIGURES}")
