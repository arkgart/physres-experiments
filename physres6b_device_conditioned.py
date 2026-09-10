#!/usr/bin/env python3
"""PHYSRES6B: device-conditioned pair-moment inference on PHYSRES1.

This is a correction/sensitivity analysis for ``physres6_pair_moment.py``.
It changes the inferential target, not the cached residual extractor:

* condition depth within a camera before averaging cameras;
* use a cross-image U-statistic to remove the finite-m upward bias in x^2;
* compare genuine scores with every fixed wrong reference symmetrically;
* use camera-level t intervals, delete-one-camera jackknife inference, and a
  centered hierarchical bootstrap based on image jackknife pseudo-values;
* treat cameras, not H subset draws or ordered camera pairs, as independent.

The normalized pair moments are computed exactly from K and therefore do not
depend on the subset size n.  No Monte Carlo H draws are used for inference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import t as student_t

import physres6_pair_moment as original
from physres6_pair_moment_physres1_adapter import load_physres1


DEFAULT_CACHE = Path("/Users/rick/Downloads/physres1_pilot/results/feature_cache.npz")
DEFAULT_MANIFEST = Path("/Users/rick/Downloads/physres1_pilot/data/chi_iso_subset_manifest.csv")
DEFAULT_OUT = Path("/Users/rick/Downloads/physres6b_device_conditioned_physres1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def depth_from_k(k: np.ndarray, N: int) -> dict[str, float]:
    """Return plug-in and future-image-unbiased depth for one fixed law."""
    k = np.asarray(k, dtype=float)
    m = len(k)
    if m < 2:
        raise ValueError("At least two independent test images are required")
    p = k / N
    q = k * (k - 1) / (N * (N - 1))
    x = float(p.mean())
    y = float(q.mean())
    plugin = x * x - y
    u_x2 = float((p.sum() ** 2 - np.square(p).sum()) / (m * (m - 1)))
    unbiased = u_x2 - y
    correction = float(np.var(p, ddof=0) / (m - 1))
    if not np.isclose(plugin - correction, unbiased, atol=1e-14, rtol=1e-12):
        raise AssertionError("U-statistic correction identity failed")
    return {
        "m": m,
        "x": x,
        "y": y,
        "plugin_depth": float(plugin),
        "u_depth": float(unbiased),
        "u_correction": correction,
        "var_P_ddof0": float(np.var(p, ddof=0)),
    }


def depth_from_pq(p: np.ndarray, q: np.ndarray) -> dict[str, float]:
    """U-depth after marginalizing a reference panel within each image."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = len(p)
    if m < 2 or q.shape != p.shape:
        raise ValueError("p and q must be equal-length vectors with m >= 2")
    x = float(p.mean())
    y = float(q.mean())
    plugin = x * x - y
    u_x2 = float((p.sum() ** 2 - np.square(p).sum()) / (m * (m - 1)))
    return {
        "m": m,
        "x": x,
        "y": y,
        "plugin_depth": float(plugin),
        "u_depth": float(u_x2 - y),
        "u_correction": float(np.var(p, ddof=0) / (m - 1)),
        "var_P_ddof0": float(np.var(p, ddof=0)),
    }


def t_summary(values: np.ndarray) -> dict[str, object]:
    values = np.asarray(values, dtype=float)
    count = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if count > 1 else float("nan")
    se = sd / math.sqrt(count)
    critical = float(student_t.ppf(0.975, count - 1))
    t_stat = mean / se if se > 0 else math.copysign(float("inf"), mean)
    one_sided_p = float(student_t.sf(t_stat, count - 1))
    return {
        "count": count,
        "mean": mean,
        "sd": sd,
        "se": se,
        "df": count - 1,
        "ci95": [float(mean - critical * se), float(mean + critical * se)],
        "t_statistic": float(t_stat),
        "one_sided_p_mean_gt_0": one_sided_p,
        "assumption": "independent approximately normal camera-level estimates",
    }


def exact_sign_test(values: np.ndarray, tolerance: float = 1e-15) -> dict[str, object]:
    values = np.asarray(values, dtype=float)
    positive = int(np.sum(values > tolerance))
    negative = int(np.sum(values < -tolerance))
    zero = int(len(values) - positive - negative)
    trials = positive + negative
    if trials == 0:
        return {
            "positive": positive,
            "negative": negative,
            "zero_excluded": zero,
            "one_sided_p_prob_positive_gt_half": 1.0,
            "two_sided_p": 1.0,
        }
    upper = sum(math.comb(trials, j) for j in range(positive, trials + 1)) / (2**trials)
    lower = sum(math.comb(trials, j) for j in range(0, positive + 1)) / (2**trials)
    return {
        "positive": positive,
        "negative": negative,
        "zero_excluded": zero,
        "one_sided_p_prob_positive_gt_half": float(upper),
        "two_sided_p": float(min(1.0, 2 * min(lower, upper))),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (count - rank) * p_values[int(index)]
        running = max(running, candidate)
        adjusted[int(index)] = min(1.0, running)
    return adjusted.tolist()


def jackknife_summary(full_estimate: float, leave_one_out: np.ndarray) -> dict[str, object]:
    leave_one_out = np.asarray(leave_one_out, dtype=float)
    count = len(leave_one_out)
    center = float(leave_one_out.mean())
    se = float(math.sqrt((count - 1) / count * np.square(leave_one_out - center).sum()))
    critical = float(student_t.ppf(0.975, count - 1))
    return {
        "full_estimate": float(full_estimate),
        "leave_one_camera_out": leave_one_out.tolist(),
        "lodo_range": [float(leave_one_out.min()), float(leave_one_out.max())],
        "jackknife_se": se,
        "df": count - 1,
        "t_ci95": [float(full_estimate - critical * se), float(full_estimate + critical * se)],
    }


def jackknife_pseudovalues(statistic, observations: np.ndarray) -> np.ndarray:
    observations = np.asarray(observations)
    m = observations.shape[-1]
    full = float(statistic(observations))
    leave_one = np.asarray(
        [float(statistic(np.delete(observations, i, axis=-1))) for i in range(m)],
        dtype=float,
    )
    pseudo = m * full - (m - 1) * leave_one
    if not np.isclose(pseudo.mean(), full, atol=1e-13, rtol=1e-10):
        raise AssertionError("Jackknife pseudo-values are not centered on the statistic")
    return pseudo


def bootstrap_interval(draws: np.ndarray) -> dict[str, object]:
    draws = np.asarray(draws, dtype=float)
    return {
        "replicates": int(len(draws)),
        "mean": float(draws.mean()),
        "sd": float(draws.std(ddof=1)),
        "percentile_ci95": np.quantile(draws, [0.025, 0.975]).astype(float).tolist(),
        "probability_gt_0_descriptive": float(np.mean(draws > 0)),
    }


def centered_hierarchical_bootstrap(
    same_pseudo: np.ndarray,
    cross_pseudo: np.ndarray,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    """Resample cameras, then paired image pseudo-values within cameras."""
    same_pseudo = np.asarray(same_pseudo, dtype=float)
    cross_pseudo = np.asarray(cross_pseudo, dtype=float)
    if same_pseudo.shape != cross_pseudo.shape:
        raise ValueError("Paired same/cross pseudo-value arrays must have equal shape")
    device_count, image_count = same_pseudo.shape
    rng = np.random.default_rng(seed)
    out_same = np.empty(replicates, dtype=float)
    out_cross = np.empty(replicates, dtype=float)
    for b in range(replicates):
        sampled_devices = rng.integers(0, device_count, size=device_count)
        slot_same = np.empty(device_count, dtype=float)
        slot_cross = np.empty(device_count, dtype=float)
        for slot, device_index in enumerate(sampled_devices):
            sampled_images = rng.integers(0, image_count, size=image_count)
            slot_same[slot] = same_pseudo[device_index, sampled_images].mean()
            slot_cross[slot] = cross_pseudo[device_index, sampled_images].mean()
        out_same[b] = slot_same.mean()
        out_cross[b] = slot_cross.mean()
    return {
        "seed": int(seed),
        "unit_order": ["source camera", "paired test-image pseudo-value"],
        "reference_panel": "conditional on the nine observed wrong-camera references per source",
        "same": bootstrap_interval(out_same),
        "fixed_cross_source_average": bootstrap_interval(out_cross),
        "same_minus_fixed_cross": bootstrap_interval(out_same - out_cross),
    }


def build_counts(
    residuals: np.ndarray,
    devices_per_image: np.ndarray,
    splits: np.ndarray,
    Ns: list[int],
) -> tuple[list[str], dict[int, dict[str, object]]]:
    devices = sorted(set(devices_per_image.tolist()))
    refs = {
        device: residuals[(devices_per_image == device) & (splits == "enroll")].mean(axis=0)
        for device in devices
    }
    test_indices = {
        device: np.where((devices_per_image == device) & (splits == "test"))[0]
        for device in devices
    }
    test_counts = {len(indices) for indices in test_indices.values()}
    if test_counts != {8}:
        raise ValueError(f"Expected exactly 8 test images per camera, got {sorted(test_counts)}")

    all_counts: dict[int, dict[str, object]] = {}
    for N in Ns:
        rows, cols = original.grid_for(N)
        ref_blocks = {
            device: original.block_means(refs[device], rows, cols).ravel()
            for device in devices
        }
        device_count = len(devices)
        image_count = len(next(iter(test_indices.values())))
        same = np.empty((device_count, image_count), dtype=np.int16)
        fixed_cross = np.full((device_count, device_count, image_count), -1, dtype=np.int16)
        legacy_rotating = np.empty((device_count, image_count), dtype=np.int16)
        legacy_refs: dict[str, list[str]] = {}
        zero_test_blocks = 0
        zero_reference_blocks = int(
            sum(np.count_nonzero(values == 0) for values in ref_blocks.values())
        )

        for source_index, source in enumerate(devices):
            wrong_refs = [device for device in devices if device != source]
            legacy_refs[source] = []
            for image_index, residual_index in enumerate(test_indices[source]):
                blocks = original.block_means(residuals[residual_index], rows, cols).ravel()
                zero_test_blocks += int(np.count_nonzero(blocks == 0))
                same[source_index, image_index] = int(
                    np.count_nonzero(np.sign(blocks) == np.sign(ref_blocks[source]))
                )
                for reference_index, reference in enumerate(devices):
                    if reference == source:
                        continue
                    fixed_cross[source_index, reference_index, image_index] = int(
                        np.count_nonzero(np.sign(blocks) == np.sign(ref_blocks[reference]))
                    )
                legacy_reference = wrong_refs[image_index % len(wrong_refs)]
                legacy_refs[source].append(legacy_reference)
                legacy_rotating[source_index, image_index] = fixed_cross[
                    source_index, devices.index(legacy_reference), image_index
                ]

        all_counts[N] = {
            "grid": [rows, cols],
            "same": same,
            "fixed_cross": fixed_cross,
            "legacy_rotating": legacy_rotating,
            "legacy_rotating_references": legacy_refs,
            "zero_test_block_means": zero_test_blocks,
            "zero_reference_block_means": zero_reference_blocks,
        }
    return devices, all_counts


def analyze_one_N(
    N: int,
    devices: list[str],
    counts: dict[str, object],
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    same_k = np.asarray(counts["same"], dtype=int)
    cross_k = np.asarray(counts["fixed_cross"], dtype=int)
    legacy_k = np.asarray(counts["legacy_rotating"], dtype=int)
    device_count, image_count = same_k.shape

    same_records = [depth_from_k(same_k[d], N) for d in range(device_count)]
    legacy_records = [depth_from_k(legacy_k[d], N) for d in range(device_count)]
    fixed_records: list[list[dict[str, float] | None]] = [
        [None for _ in range(device_count)] for _ in range(device_count)
    ]
    for source in range(device_count):
        for reference in range(device_count):
            if source != reference:
                fixed_records[source][reference] = depth_from_k(cross_k[source, reference], N)

    same_plugin = np.asarray([record["plugin_depth"] for record in same_records])
    same_u = np.asarray([record["u_depth"] for record in same_records])
    legacy_u = np.asarray([record["u_depth"] for record in legacy_records])
    fixed_u = np.full((device_count, device_count), np.nan, dtype=float)
    fixed_plugin = np.full((device_count, device_count), np.nan, dtype=float)
    for source in range(device_count):
        for reference in range(device_count):
            record = fixed_records[source][reference]
            if record is not None:
                fixed_u[source, reference] = record["u_depth"]
                fixed_plugin[source, reference] = record["plugin_depth"]
    fixed_cross_mean = float(np.nanmean(fixed_u))
    fixed_cross_plugin_mean = float(np.nanmean(fixed_plugin))
    fixed_cross_by_source = np.nanmean(fixed_u, axis=1)

    marginal_records: list[dict[str, float]] = []
    for source in range(device_count):
        wrong = [reference for reference in range(device_count) if reference != source]
        k = cross_k[source, wrong, :].astype(float)
        p_by_image = (k / N).mean(axis=0)
        q_by_image = (k * (k - 1) / (N * (N - 1))).mean(axis=0)
        marginal_records.append(depth_from_pq(p_by_image, q_by_image))
    marginal_u = np.asarray([record["u_depth"] for record in marginal_records])

    pooled_same = depth_from_k(same_k.ravel(), N)
    mean_same_x = float(np.mean([record["x"] for record in same_records]))
    between_device_var_x = float(
        np.var([record["x"] for record in same_records], ddof=0)
    )
    conditioned_plugin_mean = float(same_plugin.mean())
    if not np.isclose(
        conditioned_plugin_mean - between_device_var_x,
        pooled_same["plugin_depth"],
        atol=1e-14,
        rtol=1e-11,
    ):
        raise AssertionError("Pooled-depth decomposition failed")

    # Delete one camera from both genuine and ordered cross-camera roles.
    same_lodo = np.empty(device_count, dtype=float)
    cross_lodo = np.empty(device_count, dtype=float)
    contrast_lodo = np.empty(device_count, dtype=float)
    heldout_role_diagnostics: dict[str, dict[str, float]] = {}
    for heldout in range(device_count):
        keep = [index for index in range(device_count) if index != heldout]
        same_lodo[heldout] = same_u[keep].mean()
        cross_submatrix = fixed_u[np.ix_(keep, keep)]
        cross_lodo[heldout] = float(np.nanmean(cross_submatrix))
        contrast_lodo[heldout] = same_lodo[heldout] - cross_lodo[heldout]
        outgoing = float(np.nanmean(fixed_u[heldout, keep]))
        incoming = float(np.nanmean(fixed_u[keep, heldout]))
        heldout_role_diagnostics[devices[heldout]] = {
            "same_u_depth": float(same_u[heldout]),
            "cross_outgoing_mean_u_depth": outgoing,
            "cross_incoming_mean_u_depth": incoming,
            "cross_symmetric_mean_u_depth": 0.5 * (outgoing + incoming),
            "same_minus_symmetric_cross": float(
                same_u[heldout] - 0.5 * (outgoing + incoming)
            ),
        }

    contrast = float(same_u.mean() - fixed_cross_mean)

    # Centered pseudo-value bootstrap: cross is averaged over the observed
    # fixed wrong-reference panel inside each source camera.
    same_pseudo = np.empty((device_count, image_count), dtype=float)
    cross_pseudo = np.empty((device_count, image_count), dtype=float)
    for source in range(device_count):
        same_pseudo[source] = jackknife_pseudovalues(
            lambda values: depth_from_k(values, N)["u_depth"], same_k[source]
        )
        wrong = [reference for reference in range(device_count) if reference != source]

        def source_cross_stat(values: np.ndarray) -> float:
            return float(
                np.mean([depth_from_k(values[j], N)["u_depth"] for j in range(len(wrong))])
            )

        cross_pseudo[source] = jackknife_pseudovalues(
            source_cross_stat, cross_k[source, wrong, :]
        )

    hierarchical = centered_hierarchical_bootstrap(
        same_pseudo,
        cross_pseudo,
        replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )

    fixed_pair_records = []
    for source in range(device_count):
        for reference in range(device_count):
            if source == reference:
                continue
            fixed_pair_records.append(
                {
                    "source": devices[source],
                    "reference": devices[reference],
                    **fixed_records[source][reference],
                }
            )

    return {
        "N": N,
        "grid": counts["grid"],
        "normalized_moments_depend_on_n": False,
        "same": {
            "pooled_plugin_depth_comparator": pooled_same["plugin_depth"],
            "conditioned_plugin_mean": conditioned_plugin_mean,
            "conditioned_u_mean": float(same_u.mean()),
            "mean_u_correction": float((same_plugin - same_u).mean()),
            "device_t": t_summary(same_u),
            "exact_sign_test": exact_sign_test(same_u),
            "device_records": {
                devices[index]: same_records[index] for index in range(device_count)
            },
            "lodo": jackknife_summary(float(same_u.mean()), same_lodo),
        },
        "cross": {
            "primary_definition": "fixed ordered source/reference pair; all 9 wrong references",
            "fixed_pair_plugin_mean": fixed_cross_plugin_mean,
            "fixed_pair_u_mean": fixed_cross_mean,
            "fixed_pair_records": fixed_pair_records,
            "fixed_pair_source_mean_u": {
                devices[index]: float(fixed_cross_by_source[index])
                for index in range(device_count)
            },
            "fixed_pair_source_cluster_t": t_summary(fixed_cross_by_source),
            "fixed_pair_delete_camera_both_roles": jackknife_summary(
                fixed_cross_mean, cross_lodo
            ),
            "marginal_reference_panel_u_mean": float(marginal_u.mean()),
            "marginal_reference_panel_device_values": {
                devices[index]: marginal_records[index] for index in range(device_count)
            },
            "legacy_rotating_reference_u_mean": float(legacy_u.mean()),
            "legacy_rotating_reference_device_values": {
                devices[index]: legacy_records[index] for index in range(device_count)
            },
            "legacy_rotating_references": counts["legacy_rotating_references"],
        },
        "same_minus_fixed_cross": {
            "estimate": contrast,
            "source_paired_t": t_summary(same_u - fixed_cross_by_source),
            "delete_camera_both_roles": jackknife_summary(contrast, contrast_lodo),
            "heldout_camera_roles": heldout_role_diagnostics,
        },
        "hierarchical_bootstrap": hierarchical,
        "decomposition": {
            "identity": "pooled_plugin = mean_conditioned_plugin - variance_device_x",
            "mean_conditioned_plugin": conditioned_plugin_mean,
            "variance_device_x": between_device_var_x,
            "reconstructed_pooled_plugin": conditioned_plugin_mean - between_device_var_x,
            "observed_pooled_plugin": pooled_same["plugin_depth"],
            "mean_device_x": mean_same_x,
        },
        "audit_counts": {
            "devices": device_count,
            "test_images_per_device": image_count,
            "fixed_ordered_cross_pairs": device_count * (device_count - 1),
            "zero_test_block_means": counts["zero_test_block_means"],
            "zero_reference_block_means": counts["zero_reference_block_means"],
            "K_same": {
                devices[index]: same_k[index].astype(int).tolist()
                for index in range(device_count)
            },
            "K_fixed_cross": {
                devices[source]: {
                    devices[reference]: cross_k[source, reference].astype(int).tolist()
                    for reference in range(device_count)
                    if source != reference
                }
                for source in range(device_count)
            },
        },
    }


def create_figure(results: dict[str, object], output_path: Path) -> None:
    by_N = results["by_N"]
    Ns = np.asarray([entry["N"] for entry in by_N], dtype=int)
    devices = results["devices"]
    colors = plt.cm.tab10(np.linspace(0, 1, len(devices)))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    for index, device in enumerate(devices):
        values = [entry["same"]["device_records"][device]["u_depth"] * 1000 for entry in by_N]
        ax.plot(Ns, values, marker="o", lw=1, alpha=0.75, color=colors[index], label=device)
    ax.axhline(0, color="black", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns, labels=[str(value) for value in Ns])
    ax.set_title("Same-device unbiased depth by camera")
    ax.set_xlabel("N cells")
    ax.set_ylabel(r"$10^3\,\widehat{\delta}_{d,U}$")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[0, 1]
    same = np.asarray([entry["same"]["conditioned_u_mean"] for entry in by_N]) * 1000
    fixed = np.asarray([entry["cross"]["fixed_pair_u_mean"] for entry in by_N]) * 1000
    marginal = np.asarray([entry["cross"]["marginal_reference_panel_u_mean"] for entry in by_N]) * 1000
    legacy = np.asarray([entry["cross"]["legacy_rotating_reference_u_mean"] for entry in by_N]) * 1000
    ax.plot(Ns, same, "o-", label="same: fixed own reference")
    ax.plot(Ns, fixed, "s-", label="cross: fixed ordered reference")
    ax.plot(Ns, marginal, "^-", label="cross: marginal reference panel")
    ax.plot(Ns, legacy, "x--", label="legacy rotating reference")
    ax.axhline(0, color="black", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns, labels=[str(value) for value in Ns])
    ax.set_title("Cross-reference definition changes the sign")
    ax.set_xlabel("N cells")
    ax.set_ylabel(r"mean $10^3\,\widehat{\delta}_U$")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    margins = np.asarray([entry["same_minus_fixed_cross"]["estimate"] for entry in by_N])
    ci = np.asarray(
        [entry["same_minus_fixed_cross"]["delete_camera_both_roles"]["t_ci95"] for entry in by_N]
    )
    yerr = np.vstack([margins - ci[:, 0], ci[:, 1] - margins]) * 1000
    ax.errorbar(Ns, margins * 1000, yerr=yerr, marker="o", capsize=4)
    ax.axhline(0, color="black", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns, labels=[str(value) for value in Ns])
    ax.set_title("Same minus fixed-cross: delete-camera inference")
    ax.set_xlabel("N cells")
    ax.set_ylabel(r"contrast $\times 10^3$ (95% jackknife-$t$ CI)")

    ax = axes[1, 1]
    pooled = np.asarray([entry["same"]["pooled_plugin_depth_comparator"] for entry in by_N]) * 1000
    conditioned_plugin = np.asarray([entry["same"]["conditioned_plugin_mean"] for entry in by_N]) * 1000
    conditioned_u = same
    width = 0.23
    positions = np.arange(len(Ns))
    ax.bar(positions - width, pooled, width, label="pooled plug-in")
    ax.bar(positions, conditioned_plugin, width, label="conditioned plug-in")
    ax.bar(positions + width, conditioned_u, width, label="conditioned U")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(positions, labels=[str(value) for value in Ns])
    ax.set_title("Heterogeneity and finite-m bias corrections")
    ax.set_xlabel("N cells")
    ax.set_ylabel(r"depth $\times 10^3$")
    ax.legend(fontsize=8)

    fig.suptitle("PHYSRES6B — device-conditioned PHYSRES1 sensitivity analysis", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def write_summary_csv(results: dict[str, object], path: Path) -> None:
    fields = [
        "N",
        "same_u_mean",
        "same_t_ci_low",
        "same_t_ci_high",
        "same_sign_positive",
        "same_sign_p_one_sided",
        "same_sign_p_holm",
        "fixed_cross_u_mean",
        "legacy_rotating_cross_u_mean",
        "same_minus_fixed_cross",
        "contrast_jackknife_ci_low",
        "contrast_jackknife_ci_high",
        "hierarchical_same_ci_low",
        "hierarchical_same_ci_high",
        "hierarchical_contrast_ci_low",
        "hierarchical_contrast_ci_high",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in results["by_N"]:
            same_ci = entry["same"]["device_t"]["ci95"]
            contrast_ci = entry["same_minus_fixed_cross"]["delete_camera_both_roles"]["t_ci95"]
            boot_same = entry["hierarchical_bootstrap"]["same"]["percentile_ci95"]
            boot_contrast = entry["hierarchical_bootstrap"]["same_minus_fixed_cross"]["percentile_ci95"]
            sign = entry["same"]["exact_sign_test"]
            writer.writerow(
                {
                    "N": entry["N"],
                    "same_u_mean": entry["same"]["conditioned_u_mean"],
                    "same_t_ci_low": same_ci[0],
                    "same_t_ci_high": same_ci[1],
                    "same_sign_positive": sign["positive"],
                    "same_sign_p_one_sided": sign["one_sided_p_prob_positive_gt_half"],
                    "same_sign_p_holm": sign["holm_adjusted_one_sided_p_across_N"],
                    "fixed_cross_u_mean": entry["cross"]["fixed_pair_u_mean"],
                    "legacy_rotating_cross_u_mean": entry["cross"]["legacy_rotating_reference_u_mean"],
                    "same_minus_fixed_cross": entry["same_minus_fixed_cross"]["estimate"],
                    "contrast_jackknife_ci_low": contrast_ci[0],
                    "contrast_jackknife_ci_high": contrast_ci[1],
                    "hierarchical_same_ci_low": boot_same[0],
                    "hierarchical_same_ci_high": boot_same[1],
                    "hierarchical_contrast_ci_low": boot_contrast[0],
                    "hierarchical_contrast_ci_high": boot_contrast[1],
                }
            )


def run_analysis(
    cache_path: Path,
    manifest_path: Path,
    Ns: list[int],
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    residuals, image_devices, splits, input_metadata = load_physres1(
        cache_path, manifest_path
    )
    devices, counts_by_N = build_counts(residuals, image_devices, splits, Ns)
    by_N = [
        analyze_one_N(
            N,
            devices,
            counts_by_N[N],
            bootstrap_replicates,
            bootstrap_seed=int(np.random.SeedSequence([seed, N]).generate_state(1)[0]),
        )
        for N in Ns
    ]

    raw_sign_p = [
        entry["same"]["exact_sign_test"]["one_sided_p_prob_positive_gt_half"]
        for entry in by_N
    ]
    adjusted_sign_p = holm_adjust(raw_sign_p)
    for entry, adjusted in zip(by_N, adjusted_sign_p):
        entry["same"]["exact_sign_test"]["holm_adjusted_one_sided_p_across_N"] = adjusted

    script_path = Path(__file__).resolve()
    original_path = Path(original.__file__).resolve()
    adapter_path = Path(load_physres1.__code__.co_filename).resolve()
    results = {
        "protocol": {
            "name": "PHYSRES6B device-conditioned pair-moment sensitivity analysis",
            "status": "retrospective exploratory reuse; not independent confirmation",
            "primary_same_estimand": "equal-camera mean future-image U-depth",
            "primary_cross_definition": "all fixed ordered wrong source/reference pairs",
            "primary_contrast_inference": "delete one camera from both source and reference roles",
            "independent_inference_unit": "camera (D=10)",
            "test_image_unit": "image (m=8 per camera; session clustering unavailable)",
            "normalized_pair_moments_depend_on_subset_n": False,
        },
        "devices": devices,
        "Ns": Ns,
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "by_N": by_N,
        "multiplicity": {
            "method": "Holm adjustment across four N values for same-depth exact sign tests",
            "raw_one_sided_p": raw_sign_p,
            "adjusted_one_sided_p": adjusted_sign_p,
        },
        "provenance": {
            "script_path": str(script_path),
            "script_sha256": sha256_file(script_path),
            "original_runner_path": str(original_path),
            "original_runner_sha256": sha256_file(original_path),
            "cache_adapter_path": str(adapter_path),
            "cache_adapter_sha256": sha256_file(adapter_path),
            "cache_path": str(cache_path.resolve()),
            "manifest_path": str(manifest_path.resolve()),
            "input_validation": input_metadata,
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__,
                "platform": platform.platform(),
            },
            "interpretation_caveats": [
                "REAL_TEST was previously analyzed, so all selection and inference here are exploratory.",
                "Only 10 cameras and 8 test images per camera are available; camera-level intervals have 9 degrees of freedom.",
                "The future-image U-estimator assumes independent/exchangeable images; true sessions are not identifiable in PHYSRES1.",
                "References are conditioned on the realized 20-image enrollment averages; enrollment uncertainty is not resampled.",
                "Hierarchical bootstrap cross intervals condition on the observed wrong-reference panel; delete-camera inference captures reference-role influence.",
                "The fixed-pair cross sensitivity is the symmetric operational comparison; the legacy rotating-reference law changes reference identity across images.",
                "Exact normalized pair moments do not depend on n, so prior n fractions were Monte Carlo replications rather than independent evidence.",
                "Sign agreement is not guaranteed to have chance probability one half without explicit marginal balancing.",
            ],
        },
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--Ns", default="16,32,64,128")
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = args.out.resolve()
    if output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    Ns = [int(value) for value in args.Ns.split(",")]
    results = run_analysis(
        args.cache.resolve(),
        args.manifest.resolve(),
        Ns,
        args.bootstrap,
        args.seed,
    )

    json_path = output_dir / "physres6b_device_conditioned_results.json"
    csv_path = output_dir / "physres6b_device_conditioned_summary.csv"
    figure_path = output_dir / "physres6b_device_conditioned.png"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
    write_summary_csv(results, csv_path)
    create_figure(results, figure_path)

    print("N   same_U [device-t 95% CI]   +devices Holm-p   fixed_cross_U   same-cross [delete-camera 95% CI]")
    for entry in results["by_N"]:
        same = entry["same"]
        contrast = entry["same_minus_fixed_cross"]
        sign = same["exact_sign_test"]
        print(
            f"{entry['N']:3d} {same['conditioned_u_mean']:+.7f} "
            f"[{same['device_t']['ci95'][0]:+.7f},{same['device_t']['ci95'][1]:+.7f}] "
            f"{sign['positive']:2d}/10 p_H={sign['holm_adjusted_one_sided_p_across_N']:.4f} "
            f"{entry['cross']['fixed_pair_u_mean']:+.7f} "
            f"{contrast['estimate']:+.7f} "
            f"[{contrast['delete_camera_both_roles']['t_ci95'][0]:+.7f},"
            f"{contrast['delete_camera_both_roles']['t_ci95'][1]:+.7f}]"
        )
    for path in (json_path, csv_path, figure_path):
        print("wrote", path, "sha256", sha256_file(path))


if __name__ == "__main__":
    main()
