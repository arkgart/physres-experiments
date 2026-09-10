#!/usr/bin/env python3
"""Build the executed-results notebook from saved PHYSRES pilot artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf


ROOT = Path("/Users/rick/Downloads/physres1_pilot")
OUT = Path("/Users/rick/Downloads/PHYSRES1_CHI_exact_pilot_results.ipynb")
summary = json.loads((ROOT / "results" / "exact_core_summary.json").read_text())
broad = json.loads((ROOT / "results" / "summary.json").read_text())


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(
        f"""
# PHYSRES-1 exact CHI pilot: tested result

**Outcome:** the scalar single-primitive projection hypothesis was **not supported** in this resource-bounded pilot. The exact core arm passed **{sum(summary['gates'].values())}/{len(summary['gates'])}** preregistered-style gates. Its calibration-selected gain was $\\alpha={summary['best_alpha']:.4f}$, but the sealed-test certificate error was {summary['certificate_error']:.3f} (device-bootstrap upper 95% bound {summary['certificate_error_u95_device_bootstrap']:.3f}), far above the proposed 0.01 margin. A calibration-fitted convex mixture improved sealed-test TV by {summary['test_frozen_lp_positive_improvement']:.3f}; its upper 95% bound was {summary['positive_improvement_u95_device_bootstrap']:.3f}.

The strongest positive finding is narrower and batch-level: same-camera residual pairs were strongly separated from a cross-camera product-null construction (AUC {broad['same_vs_product_pair_auc']:.3f}). This supports a common-origin signal in these images, but does not establish the full conditional-kernel theorem in `shared_origin (6).pdf`.

This notebook is a **ten-camera pilot**, not the pasted plan's 20-camera confirmatory experiment. It reports failures rather than retuning after opening sealed test scores.
"""
    ),
    code(
        """
from pathlib import Path
import hashlib, json, math
import numpy as np
import pandas as pd
from IPython.display import Image, display, Markdown
from scipy.optimize import linprog
from scipy.stats import binom, hypergeom

ROOT = Path('/Users/rick/Downloads/physres1_pilot')
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
summary = json.loads((RESULTS / 'exact_core_summary.json').read_text())
broad = json.loads((RESULTS / 'summary.json').read_text())
pd.set_option('display.max_columns', 30)
pd.set_option('display.precision', 6)
print(summary['scope'])
"""
    ),
    md(
        """
## What was tested

The experiment combines two distinct ideas from the supplied papers:

- `deterministic_skeleton_finite_randomness (2).pdf`, Theorem 4.3 (pp. 7-9), proves in an analytic hypergeometric/binomial model that one consecutive interval witnesses total variation and the same primitive maximizes its probability, so arbitrary mixtures cannot improve on that primitive.
- `shared_origin (6).pdf` (pp. 6-10) argues that robust origin evidence is joint dependence across observations sharing one physical instance. Its claim is batch-level and is **not** implied by a one-dimensional per-image score certificate.

The pasted PHYSRES-1 plan adapts the first architecture empirically. For a finite gain library, calibration freezes a primitive $\\theta_*$ and consecutive score-bin interval $\\mathcal W$. On sealed test data:

$$
0 \le d_* - \inf_w TV(R,Q_w) \le
\\epsilon_{\\mathrm{{int}}}+\\epsilon_B,
$$

where $\\epsilon_{\\mathrm{{int}}}=d_*-[R(\\mathcal W)-Q_{\\theta_*}(\\mathcal W)]$ and $\\epsilon_B=\\max_\\theta Q_\\theta(\\mathcal W)-Q_{\\theta_*}(\\mathcal W)$.

That inequality is valid for the declared finite library. It is not a theorem over continuous gains, all PRNU attacks, or arbitrary sequence-level kernels.
"""
    ),
    md(
        """
## Resource-bounded sealed protocol

- Official CHI / UNISA2020 repository, Nikon D90 devices `IC_190` through `IC_199`.
- 620 ISO-chart JPEGs selected deterministically by `SHA256("PHYSRES1-v1|" + relative_path)`.
- Per device: 20 verifier-private, 16 attacker-public, 4/6/8 real pilot/calibration/test, and 4/2/2 host pilot/calibration/test images.
- Centered 512x512 sensor-coordinate crop; no resize or EXIF autorotation.
- Standard wavelet PRNU extraction from the vendored MIT-licensed `polimi-ispl/prnu-python` code, with a NumPy-2 compatibility patch that preserves the intended arithmetic.
- Core attack library: attacker budget $M=16$, 41 fixed global gains from 0 to 0.012.
- Every one of 14,760 calibration/test forged variants was re-created and had its wavelet residual re-extracted exactly.
- Calibration data estimated per-device center/scale, selected $\\alpha_*$ by binned TV, selected the witness interval, and fit the mixture LP. Test scores were then evaluated with these choices frozen.
- Fifteen pilot-quantile bins were used instead of 51 because this pilot has only 60 genuine calibration and 80 genuine test images. This is a declared scope reduction.
"""
    ),
    code(
        """
manifest = pd.read_csv(ROOT / 'data' / 'chi_iso_subset_manifest.csv')
assert len(manifest) == 620
assert manifest['relative_path'].is_unique
assert manifest['stable_key'].is_unique
assert all((ROOT / 'data' / 'chi_iso_subset' / p).stat().st_size == n
           for p, n in zip(manifest.relative_path, manifest.expected_bytes))
split_table = manifest.pivot_table(index='device', columns='split', values='relative_path', aggfunc='count').fillna(0).astype(int)
display(split_table)
print('manifest SHA-256:', summary['hashes']['manifest_sha256'])
"""
    ),
    md(
        """
## 1. Physical-signal validation

The extractor must recover a stable device-specific fingerprint before any copy-attack conclusion is credible. Same-camera split halves were compared with every wrong-camera fingerprint pair. A separate batch add-on compared correlations between residuals from the same device against pairs formed across devices (a product-null approximation).
"""
    ),
    code(
        """
split_half = pd.read_csv(RESULTS / 'split_half_validation.csv')
pairs = pd.read_csv(RESULTS / 'pair_correlations.csv')
physical_metrics = pd.DataFrame({
    'metric': ['median split-half correlation', 'maximum wrong-camera correlation',
               'median same-device residual-pair correlation', 'median product-null correlation',
               'same-vs-product pair AUC'],
    'value': [broad['split_half_correlation_median'], broad['wrong_camera_correlation_max'],
              broad['same_device_pair_correlation_median'], broad['product_null_pair_correlation_median'],
              broad['same_vs_product_pair_auc']]
})
display(physical_metrics)
display(Image(filename=str(FIGURES / 'physical_validation.png')))
"""
    ),
    md(
        """
The fingerprint check passed cleanly. The batch AUC is a useful positive control for physical common origin, but it is not a saturated conditional-independence test: the experiment did not prove equality of the full digital marginal, and shared chart/exposure effects can remain.
"""
    ),
    md("## 2. Exact gain response and frozen primitive"),
    code(
        """
display(Image(filename=str(FIGURES / 'exact_gain_response.png')))
primitive = pd.read_csv(RESULTS / 'exact_core_primitive_summary.csv')
display(primitive.nsmallest(10, 'cal_tv'))
"""
    ),
    md(
        f"""
Calibration selected $\\alpha_*={summary['best_alpha']:.4f}$. Its minimum sealed-test PSNR was {summary['min_test_psnr_db']:.3f} dB, slightly below the 50 dB gate. The mean gap was {summary['mean_gap_in_real_scales']:.3f} real robust scales, so the attack did not achieve the required location match either.
"""
    ),
    md("## 3. Recompute the finite-library certificate"),
    code(
        """
arrays = np.load(RESULTS / 'exact_core_arrays.npz')
r_test, q_star = arrays['r_test'], arrays['q_star']
test_matrix, weights = arrays['test_matrix'], arrays['weights']
lo, hi = summary['witness_bins_zero_based']

tv = lambda p, q: 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum()
d_star = tv(r_test, q_star)
d_interval = r_test[lo:hi+1].sum() - q_star[lo:hi+1].sum()
epsilon_int = d_star - d_interval
window_probability = test_matrix[lo:hi+1].sum(axis=0)
best_index = int(np.argmin(np.abs(primitive.alpha.to_numpy() - summary['best_alpha'])))
epsilon_B = window_probability.max() - window_probability[best_index]
certificate_error = epsilon_int + epsilon_B
recomputed = pd.DataFrame({
    'quantity': ['d*', 'interval gap', 'epsilon_int', 'epsilon_B', 'certificate error',
                 'certified lower bound'],
    'value': [d_star, d_interval, epsilon_int, epsilon_B, certificate_error,
              max(0.0, d_star - certificate_error)]
})
display(recomputed)
assert np.isclose(d_star, summary['test_d_star'])
assert np.isclose(certificate_error, summary['certificate_error'])
"""
    ),
    code(
        """
display(Image(filename=str(FIGURES / 'exact_interval_witness.png')))
display(Image(filename=str(FIGURES / 'exact_condition_b.png')))
"""
    ),
    md(
        f"""
The interval captured a real gap ({summary['test_d_interval']:.3f}), but it missed {summary['epsilon_interval']:.3f} of the primitive TV difference. More decisively, the calibration-selected primitive did not maximize the frozen interval on test: $\\epsilon_B={summary['epsilon_B']:.3f}$. The certificate is therefore nonbinding (lower bound 0).
"""
    ),
    md("## 4. Mixture search and device-level uncertainty"),
    code(
        """
mixture = pd.read_csv(RESULTS / 'exact_core_mixture_weights.csv')
active = mixture[mixture.lp_weight > 1e-8].sort_values('lp_weight', ascending=False)
bootstrap = pd.read_csv(RESULTS / 'exact_core_bootstrap.csv')
display(active)
display(pd.DataFrame({
    'metric': ['primitive TV', 'frozen-mixture TV', 'signed improvement', 'positive improvement U95',
               'certificate error', 'certificate error U95'],
    'value': [summary['test_d_star'], summary['test_frozen_lp_tv'],
              summary['test_frozen_lp_signed_improvement'],
              summary['positive_improvement_u95_device_bootstrap'],
              summary['certificate_error'], summary['certificate_error_u95_device_bootstrap']]
}))
display(bootstrap.quantile([0.025, 0.5, 0.95]))
"""
    ),
    md(
        f"""
The LP was fitted on calibration counts and replayed unchanged on test. It reduced test TV from {summary['test_d_star']:.3f} to {summary['test_frozen_lp_tv']:.3f}, an improvement of {summary['test_frozen_lp_positive_improvement']:.3f}. This is direct evidence against the desired “one primitive is as good as any tested mixture” conclusion in this pilot.
"""
    ),
    md("## 5. Dispersion direction"),
    code(
        """
device = pd.read_csv(RESULTS / 'exact_core_device_diagnostics.csv')
display(device)
display(Image(filename=str(FIGURES / 'device_scale_ratios.png')))
"""
    ),
    md(
        f"""
The preregistered physical premise predicted broader spoof scores: median $s(Q)/s(R)>1.10$ and at least 75% of devices above 1. In the exact run the median ratio was {summary['median_device_scale_ratio']:.3f}, and only {100*summary['fraction_devices_scale_ratio_gt_one']:.0f}% of devices exceeded 1. The observed within-device direction was mostly the reverse. This conclusion uses the physical camera as the unit; pooled spread is not substituted for device-level spread.
"""
    ),
    md("## 6. Quality, nuisance leakage, and all gates"),
    code(
        """
quality = pd.DataFrame({
    'metric': ['minimum PSNR (dB)', 'maximum newly clipped fraction',
               'two-sided grouped-CV nuisance AUC', 'nuisance AUC upper 95%',
               'mean gap (real scales)'],
    'value': [summary['min_test_psnr_db'], summary['max_newly_clipped_fraction'],
              summary['leakage_discriminability_auc'], summary['leakage_discriminability_auc_u95'],
              summary['mean_gap_in_real_scales']]
})
display(quality)
gates = pd.DataFrame({'gate': list(summary['gates']), 'passed': list(summary['gates'].values())})
display(gates)
display(Image(filename=str(FIGURES / 'gate_summary.png')))
"""
    ),
    md(
        """
The nuisance classifier uses only low-frequency 8x8 RGB summaries, luminance moments, and clipping rate; all variants of one base host remain in the same fold. Its two-sided AUC is reported as $\\max(AUC,1-AUC)$ so systematic label reversal cannot be mistaken for saturation. The leakage gate failed, so later detector/certificate results remain descriptive even apart from their own failures.
"""
    ),
    md("## 7. Post-hoc quality-feasible sensitivity (not confirmatory)"),
    code(
        """
exact = pd.read_csv(RESULTS / 'exact_core_scores.csv')
exact['gain_index'] = np.rint(exact.alpha / 0.0003).astype(int)
real = pd.read_csv(RESULTS / 'real_scores.csv')
edges = arrays['edges']
def empirical_pmf(values):
    counts, _ = np.histogram(values, bins=edges)
    return counts / counts.sum()
def best_interval(p, q):
    diff = p - q
    best = (-np.inf, 0, 0)
    for left in range(len(diff)):
        for right in range(left, len(diff)):
            value = diff[left:right+1].sum()
            if value > best[0]: best = (value, left, right)
    return best

feasible = primitive[(primitive.min_psnr >= 50) & (primitive.max_newly_clipped_fraction <= 0.001)]
qf = feasible.loc[feasible.cal_tv.idxmin()]
gi = int(round(qf.alpha / 0.0003))
r_cal = empirical_pmf(real[real.split == 'REAL_CAL'].z)
r_test = empirical_pmf(real[real.split == 'REAL_TEST'].z)
q_cal = empirical_pmf(exact[(exact.split == 'HOST_CAL') & (exact.gain_index == gi)].z)
q_test = empirical_pmf(exact[(exact.split == 'HOST_TEST') & (exact.gain_index == gi)].z)
cal_gap, qlo, qhi = best_interval(r_cal, q_cal)
test_tv = tv(r_test, q_test)
test_gap = r_test[qlo:qhi+1].sum() - q_test[qlo:qhi+1].sum()
feasible_matrix = np.column_stack([
    empirical_pmf(exact[(exact.split == 'HOST_TEST') & (exact.gain_index == int(round(a/0.0003)))].z)
    for a in feasible.alpha
])
selected = list(feasible.alpha).index(qf.alpha)
eps_B_feasible = feasible_matrix[qlo:qhi+1].sum(axis=0).max() - feasible_matrix[qlo:qhi+1, selected].sum()
display(pd.DataFrame({
    'quantity': ['alpha', 'minimum PSNR', 'calibration TV', 'test TV', 'epsilon_int',
                 'epsilon_B within quality-feasible library', 'certificate error'],
    'value': [qf.alpha, qf.min_psnr, qf.cal_tv, test_tv, test_tv-test_gap,
              eps_B_feasible, test_tv-test_gap+eps_B_feasible]
}))
"""
    ),
    md(
        """
The best gain that retrospectively satisfies PSNR is 0.0066. Even in this favorable sensitivity, its certificate error is about 0.09, still nine times the proposed margin; it is also strongly mean-mismatched. It is not substituted for the frozen primary result.
"""
    ),
    md("## 8. Theorem-logic fixtures"),
    code(
        """
# Exact finite-pool fixture from Proposition 4.5 of the supplied paper.
N, K, n = 20, 6, 8
k = np.arange(n + 1)
h = hypergeom.pmf(k, N, K, n)
p_star = (np.sqrt(5) - 1) / 4
b = binom.pmf(k, n, p_star)
tv_exact = tv(h, b)
witness = np.flatnonzero(h > b)
expected_tv = (109725*np.sqrt(5) - 244447) / 7296

# Independent LP check on a dense bias grid augmented by the exact optimum.
p_grid = np.unique(np.r_[np.linspace(0, 1, 2001), p_star])
P = np.column_stack([binom.pmf(k, n, p) for p in p_grid])
bins, primitives_n = P.shape
c = np.r_[np.zeros(primitives_n), 0.5*np.ones(bins)]
A_ub, b_ub = [], []
for sign in (-1.0, 1.0):
    for j in range(bins):
        row = np.zeros(primitives_n + bins)
        row[:primitives_n] = sign * P[j]
        row[primitives_n+j] = -1
        A_ub.append(row); b_ub.append(sign*h[j])
A_eq = np.zeros((1, primitives_n + bins)); A_eq[0, :primitives_n] = 1
solved = linprog(c, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub),
                 A_eq=A_eq, b_eq=[1], bounds=[(0, None)]*(primitives_n+bins), method='highs')
active_biases = p_grid[solved.x[:primitives_n] > 1e-7]

fixture = pd.DataFrame({
    'quantity': ['exact p*', 'direct TV', 'paper exact TV', 'LP mixture TV',
                 'witness bins', 'active mixture biases'],
    'value': [p_star, tv_exact, expected_tv, solved.fun,
              witness.tolist(), active_biases.tolist()]
})
display(fixture)
assert witness.tolist() == [2, 3]
assert np.isclose(tv_exact, expected_tv, atol=1e-12)
assert np.isclose(solved.fun, expected_tv, atol=1e-10)
"""
    ),
    code(
        """
# Deliberate failure fixture: a mixture can help when condition B is absent.
q_left = binom.pmf(k, n, 0.15)
q_right = binom.pmf(k, n, 0.85)
r_bimodal = 0.5*q_left + 0.5*q_right
best_primitive_tv = min(tv(r_bimodal, q_left), tv(r_bimodal, q_right))
mixture_tv = tv(r_bimodal, 0.5*q_left + 0.5*q_right)
display(pd.DataFrame({'best primitive TV': [best_primitive_tv], 'mixture TV': [mixture_tv]}))
assert best_primitive_tv > 0.45 and np.isclose(mixture_tv, 0)
"""
    ),
    md(
        """
The positive fixture reproduces the paper's exact $p^*$, TV, witness $\\{2,3\\}$, and one-atom LP optimum. The negative fixture confirms that the software does not force a vertex solution when mixtures genuinely help.
"""
    ),
    md(
        """
## Bottom line

1. **PRNU extraction worked.** Same-camera split halves were far more correlated than wrong-camera fingerprints.
2. **A batch common-origin signal was strong.** Same-device residual-pair correlations separated from a cross-device product null with AUC about 0.983. This is the result most aligned with `shared_origin (6).pdf`, though it remains an unconditional pilot test.
3. **The proposed scalar minimax certificate failed.** The frozen interval was not close to the full TV witness, condition B failed sharply, and a calibration-fitted mixture improved test TV.
4. **The physical premise pointed the other way.** Spoofs were typically *narrower* within device (median scale ratio about 0.666), not broader.
5. **Threat-model gates also failed.** The selected primitive narrowly missed 50 dB PSNR, remained mean-mismatched, and nuisance-only grouped classification was distinguishable.

The honest conclusion is not “the experiment proved the theorem.” It is: **this ten-camera implementation found real common-sensor structure, but rejected the specific per-image, finite-library single-overlay projection claimed by the PHYSRES-1 design.** A definitive follow-up should use all 20 devices, a pilot-defined quality-safe gain interval, more real calibration/test images, batch-level statistics, and a coordinated attacker class.

### Reproduction

The exact score table, bootstrap draws, figures, source manifests, and scripts are under `/Users/rick/Downloads/physres1_pilot/`. The expensive exact sweep is resumable: rerunning `scripts/run_exact_core.py` reuses `results/exact_core_scores.csv` after validating its expected row count.
"""
    ),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
        "physres": {
            "scope": summary["scope"],
            "manifest_sha256": summary["hashes"]["manifest_sha256"],
            "result_summary": "results/exact_core_summary.json",
        },
    },
)
nbf.write(notebook, OUT)
print(OUT)
