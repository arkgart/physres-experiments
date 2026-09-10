#!/usr/bin/env python3
"""Design-only power diagnostics for the prospective PAD+PRNU study.

This module deliberately does *not* create a freeze-eligible power report.  The
R2 protocol asks for 80% power at a true AUC gain equal to the observed-gain
promotion boundary.  For an unbiased continuous estimator, that boundary alone
passes approximately half the time.  The simulation below makes the problem
auditable and screens the one- and two-take layouts without touching study data.

The final study analysis must use the exact 20,000-replicate paired island
bootstrap.  Here, the lower-bound gate uses a delete-one-island t approximation
so that at least 10,000 complete score-level studies can be screened quickly.
That approximation is explicitly marked non-freeze-eligible in every output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy
from scipy.stats import norm, t


ROOT = Path(__file__).resolve().parent
DEFAULT_SEED = 20260821
PROTOCOL = Path(
    "/Users/rick/Downloads/physres5_prnu_transfer_registration/"
    "ten_island_capture_protocol.md"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def auc_fast(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC for finite, tie-free continuous scores with attack as positive."""

    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    n_positive = int(labels.sum())
    n_negative = int(labels.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return math.nan
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1, dtype=np.float64)
    # Gaussian simulation is tie-free to machine precision. Fail rather than
    # silently use an incorrect rank formula if that invariant ever changes.
    if np.unique(scores).size != scores.size:
        raise RuntimeError("power generator unexpectedly produced exact score ties")
    rank_sum = float(ranks[labels == 1].sum())
    return (rank_sum - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)


def apcer_threshold(labels: np.ndarray, scores: np.ndarray, target: float = 0.05) -> float:
    """Largest observed threshold with empirical APCER <= target.

    The decision rule is ``score >= threshold`` => attack.  With continuous
    scores, selecting attack_order[floor(target*n)] makes exactly that many or
    fewer attacks fall below the threshold.
    """

    attack = np.sort(np.asarray(scores, dtype=np.float64)[np.asarray(labels) == 1])
    attack = attack[np.isfinite(attack)]
    if attack.size == 0:
        return -math.inf  # fail-closed: classify every row as attack
    index = min(int(math.floor(target * attack.size)), attack.size - 1)
    return float(attack[index])


@dataclass(frozen=True)
class Layout:
    island: np.ndarray
    subject: np.ndarray
    unit: np.ndarray
    session: np.ndarray
    light: np.ndarray
    eis: np.ndarray
    display: np.ndarray
    label: np.ndarray

    @property
    def rows(self) -> int:
        return int(self.label.size)


def make_layout(islands: int, takes: int) -> Layout:
    if islands < 4 or islands % 2:
        raise ValueError("islands must be an even integer >= 4")
    if takes not in (1, 2):
        raise ValueError("takes must be 1 or 2")
    rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    # display: 0=bona fide, 1=DP01, 2=DP02
    for island in range(islands):
        for subject in range(5):
            for unit in range(2):
                for session in range(2):
                    for light in range(2):
                        for eis in range(2):
                            for _take in range(takes):
                                for display in range(3):
                                    rows.append(
                                        (island, island * 5 + subject, island * 2 + unit,
                                         session, light, eis, display, int(display > 0))
                                    )
    matrix = np.asarray(rows, dtype=np.int16)
    return Layout(*(matrix[:, index] for index in range(matrix.shape[1])))


def _correlated_pair(rng: np.random.Generator, size: int, rho: float) -> tuple[np.ndarray, np.ndarray]:
    first = rng.standard_normal(size)
    second = rho * first + math.sqrt(max(0.0, 1.0 - rho * rho)) * rng.standard_normal(size)
    return first, second


def _score_pair(
    rng: np.random.Generator,
    layout: Layout,
    pad_auc: float,
    fusion_auc: float,
    score_correlation: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate paired outer-OOF-like continuous decision scores.

    Random intercepts create realistic within-island/subject/unit dependence;
    random discrimination terms create between-island effect heterogeneity.
    Condition effects are centered, so they stress subgroup gates without
    deliberately favoring either method.
    """

    n_islands = int(layout.island.max()) + 1
    n_subjects = int(layout.subject.max()) + 1
    n_units = int(layout.unit.max()) + 1
    pad_d = math.sqrt(2.0) * float(norm.ppf(pad_auc))
    fusion_d = math.sqrt(2.0) * float(norm.ppf(fusion_auc))

    eps_pad, eps_fusion = _correlated_pair(rng, layout.rows, score_correlation)
    island_a, island_b = _correlated_pair(rng, n_islands, 0.85)
    subject_a, subject_b = _correlated_pair(rng, n_subjects, 0.85)
    unit_a, unit_b = _correlated_pair(rng, n_units, 0.85)
    discrim_a, discrim_b = _correlated_pair(rng, n_islands, 0.70)

    common_pad = (
        0.18 * island_a[layout.island]
        + 0.10 * subject_a[layout.subject]
        + 0.06 * unit_a[layout.unit]
    )
    common_fusion = (
        0.18 * island_b[layout.island]
        + 0.10 * subject_b[layout.subject]
        + 0.06 * unit_b[layout.unit]
    )
    # Effects are encoded as positive-class separation changes.
    condition = (
        -0.20 * (layout.light == 1)
        - 0.07 * (layout.eis == 1)
        + 0.03 * (layout.session == 1)
        - 0.03 * ((layout.unit % 2) == 1)
        - 0.05 * (layout.display == 2)
        + 0.025  # recenters the two display attack levels approximately
    )
    positive = layout.label.astype(np.float64)
    pad = common_pad + eps_pad + positive * (
        pad_d + condition + 0.11 * discrim_a[layout.island]
    )
    fusion = common_fusion + eps_fusion + positive * (
        fusion_d + condition + 0.11 * discrim_b[layout.island]
    )
    return pad, fusion


def _outer_bpcer(layout: Layout, scores: np.ndarray) -> float:
    decisions = np.zeros(layout.rows, dtype=bool)
    n_islands = int(layout.island.max()) + 1
    for first in range(0, n_islands, 2):
        test_islands = (first, first + 1)
        test = np.isin(layout.island, test_islands)
        train = ~test
        threshold = apcer_threshold(layout.label[train], scores[train])
        decisions[test] = scores[test] >= threshold
    bona_fide = layout.label == 0
    return float(np.mean(decisions[bona_fide]))


def _condition_deltas(layout: Layout, pad: np.ndarray, fusion: np.ndarray) -> list[float]:
    masks: list[np.ndarray] = []
    for values in (layout.session, layout.light, layout.eis, layout.unit % 2):
        masks.extend([values == 0, values == 1])
    for display in (1, 2):
        masks.append((layout.display == 0) | (layout.display == display))
    deltas: list[float] = []
    for mask in masks:
        labels = layout.label[mask]
        deltas.append(auc_fast(labels, fusion[mask]) - auc_fast(labels, pad[mask]))
    return deltas


def _island_deltas(layout: Layout, pad: np.ndarray, fusion: np.ndarray) -> np.ndarray:
    return np.asarray([
        auc_fast(layout.label[layout.island == island], fusion[layout.island == island])
        - auc_fast(layout.label[layout.island == island], pad[layout.island == island])
        for island in range(int(layout.island.max()) + 1)
    ])


def _mc_interval(successes: int, studies: int) -> dict[str, float]:
    estimate = successes / studies
    half_width = 1.96 * math.sqrt(max(estimate * (1.0 - estimate), 0.0) / studies)
    return {
        "estimate": estimate,
        "normal_95_low": max(0.0, estimate - half_width),
        "normal_95_high": min(1.0, estimate + half_width),
        "normal_95_half_width": half_width,
    }


def run_score_level_screen(
    *,
    studies: int,
    islands: int,
    takes: int,
    pad_auc: float,
    fusion_auc: float,
    score_correlation: float,
    seed: int,
    planning_pad_auc: float | None = None,
    planning_fusion_auc: float | None = None,
) -> dict[str, Any]:
    if studies < 1:
        raise ValueError("studies must be positive")
    layout = make_layout(islands, takes)
    rng = np.random.default_rng(seed)
    t_critical = float(t.ppf(0.975, df=islands - 1))

    counts = {name: 0 for name in ("point", "ci", "bpcer", "condition", "all")}
    pad_aucs = np.empty(studies)
    fusion_aucs = np.empty(studies)
    deltas = np.empty(studies)
    lower_bounds = np.empty(studies)
    bpcer_deltas = np.empty(studies)
    min_condition_deltas = np.empty(studies)

    for study in range(studies):
        pad, fusion = _score_pair(rng, layout, pad_auc, fusion_auc, score_correlation)
        pad_auc_observed = auc_fast(layout.label, pad)
        fusion_auc_observed = auc_fast(layout.label, fusion)
        delta = fusion_auc_observed - pad_auc_observed
        island_delta = _island_deltas(layout, pad, fusion)
        lower = float(island_delta.mean() - t_critical * island_delta.std(ddof=1) / math.sqrt(islands))
        bpcer_delta = _outer_bpcer(layout, fusion) - _outer_bpcer(layout, pad)
        minimum_condition_delta = float(min(_condition_deltas(layout, pad, fusion)))

        gates = {
            "point": delta >= 0.03,
            "ci": lower > 0.0,
            "bpcer": bpcer_delta <= 0.01,
            "condition": minimum_condition_delta >= -0.03,
        }
        for name, passed in gates.items():
            counts[name] += int(passed)
        counts["all"] += int(all(gates.values()))
        pad_aucs[study] = pad_auc_observed
        fusion_aucs[study] = fusion_auc_observed
        deltas[study] = delta
        lower_bounds[study] = lower
        bpcer_deltas[study] = bpcer_delta
        min_condition_deltas[study] = minimum_condition_delta

    def summary(values: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
            "p025": float(np.quantile(values, 0.025)),
            "p50": float(np.quantile(values, 0.5)),
            "p975": float(np.quantile(values, 0.975)),
        }

    return {
        "status": "DESIGN_ONLY_SCREEN__NOT_FREEZE_ELIGIBLE",
        "reason": (
            "The R2 target/boundary inconsistency must be amended; the screening CI gate uses "
            "a delete-one-island t approximation rather than the final exact 20,000 bootstrap."
        ),
        "studies": studies,
        "islands": islands,
        "takes_per_cell": takes,
        "rows_per_study": layout.rows,
        "assumptions": {
            "planning_marginal_pad_auc": planning_pad_auc if planning_pad_auc is not None else pad_auc,
            "planning_marginal_fusion_auc": (
                planning_fusion_auc if planning_fusion_auc is not None else fusion_auc
            ),
            "planning_marginal_delta_auc": (
                (planning_fusion_auc if planning_fusion_auc is not None else fusion_auc)
                - (planning_pad_auc if planning_pad_auc is not None else pad_auc)
            ),
            "latent_generator_auc_parameters": {
                "pad": pad_auc,
                "fusion": fusion_auc,
                "note": (
                    "Parameters are deterministically calibrated upward because the hierarchical "
                    "nuisance variance lowers the marginal AUC."
                ),
            },
            "paired_score_residual_correlation": score_correlation,
            "attack_prevalence": 2.0 / 3.0,
            "random_effect_sd": {
                "island_intercept": 0.18,
                "subject_intercept": 0.10,
                "capture_unit_intercept": 0.06,
                "island_discrimination": 0.11,
            },
            "condition_separation_effects": {
                "LOW": -0.20,
                "EIS_ON": -0.07,
                "P2": 0.03,
                "C02": -0.03,
                "DP02": -0.05,
            },
            "attrition_rate": 0.0,
            "missing_score_rate": 0.0,
            "note": "Zero attrition is optimistic and is used only to expose the logical ceiling.",
        },
        "gate_power": {name: _mc_interval(value, studies) for name, value in counts.items()},
        "observed_distributions": {
            "pad_auc": summary(pad_aucs),
            "fusion_auc": summary(fusion_aucs),
            "delta_auc": summary(deltas),
            "approximate_ci_lower": summary(lower_bounds),
            "bpcer_delta": summary(bpcer_deltas),
            "minimum_marginal_condition_delta": summary(min_condition_deltas),
        },
    }


def boundary_ceiling(studies: int, seed: int) -> dict[str, Any]:
    """Monte Carlo confirmation of the point-gate ceiling at the boundary."""

    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {}
    for standard_error in (0.0025, 0.005, 0.01, 0.02):
        estimates = 0.03 + standard_error * rng.standard_normal(studies)
        passed = int(np.sum(estimates >= 0.03))
        output[f"se_{standard_error:g}"] = {
            "point_gate": _mc_interval(passed, studies),
            "mean_estimate": float(estimates.mean()),
        }
    return {
        "derivation": (
            "If D-hat = 0.03 + epsilon and epsilon has a continuous distribution symmetric about zero, "
            "P(D-hat >= 0.03) = P(epsilon >= 0) = 0.5. The full promotion event is a subset "
            "of this event, so its probability cannot reach 0.8 under these planning assumptions."
        ),
        "simulations": output,
    }


def build_report(studies: int, seed: int) -> dict[str, Any]:
    scenarios = []
    for takes in (1, 2):
        scenarios.append(
            run_score_level_screen(
                studies=studies,
                islands=10,
                takes=takes,
                # Calibrated in a design-only pilot so the hierarchical
                # generator has marginal AUCs approximately 0.80 and 0.83.
                pad_auc=0.8316,
                fusion_auc=0.8588,
                score_correlation=0.90,
                seed=seed + takes * 1000,
                planning_pad_auc=0.80,
                planning_fusion_auc=0.83,
            )
        )
    return {
        "report_id": "PHYSRES6_R2_POWER_CONSISTENCY_DIAGNOSTIC",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "BLOCK_FREEZE__AMEND_POWER_CLAUSE",
        "protocol_path": str(PROTOCOL),
        "protocol_sha256": sha256_file(PROTOCOL),
        "simulation_code_path": str(Path(__file__).resolve()),
        "simulation_code_sha256": sha256_file(Path(__file__).resolve()),
        "seed": seed,
        "boundary_ceiling": boundary_ceiling(max(studies, 10_000), seed),
        "score_level_screens": scenarios,
        "required_amendment": {
            "recommended": (
                "Retain the observed promotion gates, but evaluate 80% design power at a planning "
                "alternative strictly greater than 0.03 (to be scientifically justified), then run "
                "a freeze-eligible simulation with the exact analysis and 20,000 island bootstrap."
            ),
            "alternative": (
                "If 0.03 itself is the planning alternative, remove the observed delta>=0.03 gate "
                "and power the positive-CI decision; this changes the scientific decision rule."
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--studies", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "power_consistency_diagnostic.json",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.studies < 10_000:
        raise SystemExit("At least 10,000 studies are required for the saved report")
    report = build_report(args.studies, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "decision": report["decision"],
        "one_take_all_gate_power": report["score_level_screens"][0]["gate_power"]["all"],
        "two_take_all_gate_power": report["score_level_screens"][1]["gate_power"]["all"],
    }, indent=2))


if __name__ == "__main__":
    main()
