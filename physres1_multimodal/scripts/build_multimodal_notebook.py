#!/usr/bin/env python3
"""Build the executed-results notebook for the multimodal authenticity pilot."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf


ROOT = Path("/Users/rick/Downloads/physres1_multimodal")
PILOT = Path("/Users/rick/Downloads/physres1_pilot")
OUT = Path("/Users/rick/Downloads/PHYSRES1_multimodal_authenticity_experiment.ipynb")
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text())


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


fusion = SUMMARY["fusion"]
fingerprint = SUMMARY["fingerprint"]
face = SUMMARY["face_identity"]
provenance = SUMMARY["provenance"]
metadata = SUMMARY["metadata"]
presence = SUMMARY["presence_sensitivity"]
fpr_pass = fusion["primary_realized_fpr"] <= 0.05
fpr_status = "PASS" if fpr_pass else "FAIL"
fpr_relation = "within" if fpr_pass else "above"

cells = [
    md(
        f"""
# PHYSRES-1 multimodal authenticity experiment

## Executed result

**The combination helped average ranking, but it did not produce robust authentication.** In five-fold evaluation holding out two physical cameras per fold, the relationship-aware fusion reached AUROC **{fusion['primary_auc']:.3f}**, versus **{fusion['additive_auc']:.3f}** for additive fusion and **{fusion['prnu_only_auc']:.3f}** for PRNU alone. The device-bootstrap 95% interval for its AUROC improvement over additive fusion was **[{fusion['relationship_minus_additive_auc_ci95'][0]:.3f}, {fusion['relationship_minus_additive_auc_ci95'][1]:.3f}]**.

That headline does **not** clear the deployment bar. A threshold calibrated for 5% false positives realized **{100*fusion['primary_realized_fpr']:.2f}%** when folds were pooled but reached **{100*fusion['primary_worst_fold_fpr']:.2f}%** in the worst held-camera fold; overall attack TPR was **{100*fusion['primary_tpr_at_calibrated_5pct_fpr']:.1f}%**, worst-family TPR was **{100*fusion['primary_worst_family_tpr']:.1f}%**, and double holdout of both camera and attack family fell as low as **{100*fusion['loao_worst_tpr']:.2f}%**. The prior pixel-nuisance gate also remained failed (upper 95% nuisance AUC 0.814 > 0.55).

The best conclusion is architectural: **hard binding, soft content linkage, device physics, identity, and freshness cover different failures; none substitutes for liveness or for a genuinely joint capture dataset.**
"""
    ),
    code(
        """
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path('/Users/rick/Downloads/physres1_multimodal')
PILOT = Path('/Users/rick/Downloads/physres1_pilot')
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
summary = json.loads((RESULTS / 'summary.json').read_text())
prior = json.loads((PILOT / 'results' / 'exact_core_summary.json').read_text())
pd.set_option('display.max_columns', 40)
pd.set_option('display.precision', 4)
print(summary['title'])
print('seed:', summary['seed'])
"""
    ),
    md(
        """
## Claim ledger

This is intentionally a **hybrid pilot**, because no supplied corpus jointly contains camera fingerprints, provenance, metadata, faces, liveness, audio, depth, and IMU measurements.

| Claim level | What was used | What it can establish |
|---|---|---|
| **Empirical** | 620 CHI Nikon D90 images; real pixels, EXIF, PRNU scores and residual correlations | Device/source and content-linkage behavior on this chart corpus |
| **Empirical** | 400 Olivetti still faces, 40 identities | Still-image identity matching only |
| **Mechanism** | Actual Ed25519 sign/verify operations over a compact manifest | Whether declared pixel/metadata/nonce bindings detect modeled changes |
| **Hybrid** | Aligned empirical score marginals in one event table | Fusion mechanics and attack complementarity—not joint-sensor performance |
| **Simulated** | Gaussian presence/PAD channel | Sensitivity to a future liveness signal; not measured PAD accuracy |

The Ed25519 schema is **not** a C2PA conformance implementation or hardware attestation. It exercises the binding logic recommended by the [C2PA specification](https://spec.c2pa.org/specifications/specifications/2.4/specs/C2PA_Specification.html). The face corpus contains no print/replay presentation attacks, so the separate sensitivity section must not be read as a NIST-style PAD evaluation.
"""
    ),
    code(
        """
ledger = pd.DataFrame([
    ('camera/device', 'EMPIRICAL', 'CHI pixels, PRNU, residual pairs, EXIF'),
    ('content fingerprint', 'EMPIRICAL', 'multi-crop 255-bit DCT pHash'),
    ('face identity', 'EMPIRICAL', 'Olivetti still images'),
    ('signed provenance', 'MECHANISM', 'real Ed25519; toy manifest schema'),
    ('event fusion', 'HYBRID', 'empirical marginals aligned across corpora'),
    ('presence/liveness', 'SIMULATED', 'sensitivity analysis only'),
], columns=['channel', 'claim_level', 'evidence'])
display(ledger)
"""
    ),
    md(
        """
## Frozen inputs, splits, and integrity checks

- Camera split inherited from the prior pilot: per device, 20 verifier-private, 16 attacker-public, 4 real pilot, 6 real calibration, 8 real test, and separate host pools.
- Perceptual-hash threshold and face model were selected on calibration data only.
- Fusion used five outer folds: two physical cameras were excluded from fusion fitting per fold. Training used `REAL_CAL` events from the other eight cameras; evaluation used `REAL_TEST` events from the held cameras. As in an enrolled-camera verifier, each held camera's precomputed PRNU reference and calibration normalizer remained available; this is not zero-shot attribution to an unknown camera.
- Every derivative of one image lineage remained in one split.
- Double-holdout stress excluded both the test cameras and one attack family from fitting.
"""
    ),
    code(
        """
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

inputs = {
    'camera manifest': PILOT / 'data' / 'chi_iso_subset_manifest.csv',
    'camera feature cache': PILOT / 'results' / 'feature_cache.npz',
    'Olivetti face data': Path('/Users/rick/Downloads/physres1_multimodal_data/olivetti_py3.pkz'),
    'real PRNU scores': PILOT / 'results' / 'real_scores.csv',
    'exact copy scores': PILOT / 'results' / 'exact_core_scores.csv',
    'residual-pair scores': PILOT / 'results' / 'pair_correlations.csv',
    'experiment script': ROOT / 'scripts' / 'run_multimodal_experiment.py',
}
observed = {name: sha256(path) for name, path in inputs.items()}
expected = {
    'camera manifest': summary['hashes']['input_manifest_sha256'],
    'camera feature cache': summary['hashes']['feature_cache_sha256'],
    'Olivetti face data': summary['hashes']['face_dataset_sha256'],
    'real PRNU scores': summary['hashes']['real_scores_sha256'],
    'exact copy scores': summary['hashes']['exact_scores_sha256'],
    'residual-pair scores': summary['hashes']['pair_scores_sha256'],
    'experiment script': summary['hashes']['script_sha256'],
}
assert observed == expected
manifest = pd.read_csv(inputs['camera manifest'])
events = pd.read_csv(RESULTS / 'hybrid_fusion_events.csv')
assert len(manifest) == 620 and manifest.relative_path.is_unique
assert not events.duplicated(['split', 'lineage', 'family']).any()
display(pd.DataFrame({'path': [str(v) for v in inputs.values()], 'sha256': observed.values()}, index=inputs.keys()))
print('camera images:', len(manifest), '| devices:', manifest.device.nunique())
print('hybrid events:', len(events), '| unique lineages:', events.lineage.nunique())
"""
    ),
    md(
        f"""
## 1. Physical common-origin evidence

The prior experiment's empirical device signal remains the physical anchor:

- Median PRNU split-half correlation: **{SUMMARY['camera_data']['prior_prnu_split_half_median']:.3f}**.
- Same-device residual pairs versus cross-device product-null pairs: **AUROC {SUMMARY['camera_data']['prior_batch_pair_auc']:.4f}**.

The batch result was far stronger than the scalar PRNU arm in the fusion stress test. This matches the supplied `shared_origin` paper's central lesson: origin evidence lives in dependence among multiple observations, not only in one marginal score. The CHI groups are same-camera pseudo-batches, however—not synchronized bursts or real capture events.
"""
    ),
    code(
        """
split_half = pd.read_csv(PILOT / 'results' / 'split_half_validation.csv')
pairs = pd.read_csv(PILOT / 'results' / 'pair_correlations.csv')
physical = pd.DataFrame({
    'metric': ['median split-half PRNU correlation', 'max wrong-camera PRNU correlation',
               'median same-device residual-pair correlation', 'median product-null correlation',
               'same-device vs product-null AUROC'],
    'value': [split_half.split_half_correlation.median(), split_half.wrong_camera_max.max(),
              pairs.loc[pairs.kind == 'same_device', 'correlation'].median(),
              pairs.loc[pairs.kind == 'product_null', 'correlation'].median(),
              summary['camera_data']['prior_batch_pair_auc']]
})
display(physical)
"""
    ),
    md(
        f"""
## 2. Image fingerprinting as a durable soft binding

A bank of three crop-aware, 255-bit DCT perceptual hashes was calibrated by maximizing recovery subject to a 5% false-link limit among **distinct captures from the same camera**. The frozen Hamming threshold was **{fingerprint['calibration_threshold']}**. On held-out test images:

- Pooled pair AUROC: **{fingerprint['test_pair_auc']:.4f}**; harder same-camera pair AUROC: **{fingerprint['test_same_device_pair_auc']:.4f}**.
- Recovery after JPEG-85, resize round-trip, or 12.5% center crop: **{100*fingerprint['test_transform_tpr']:.1f}%**.
- False link among distinct test assets: **{100*fingerprint['test_distinct_asset_fpr']:.2f}% pooled**, **{100*fingerprint['test_same_device_distinct_asset_fpr']:.2f}% same-camera**, and **{100*fingerprint['test_cross_device_distinct_asset_fpr']:.2f}% cross-camera**.
- Strict top-1 retrieval: **{100*fingerprint['test_strict_top1']:.2f}%**.
- Exact pixel hashes survived those transformations: **{100*fingerprint['transformed_exact_hash_match_rate']:.1f}%**.

This is the intended complementarity: the hard hash is precise but brittle; the pHash is durable but probabilistic. Constraining the harder same-camera collisions lowered recovery below 95%, exposing a real operating tradeoff. A pHash match indicates content similarity, **not** authenticity or camera identity.
"""
    ),
    code(
        """
display(Image(filename=str(FIGURES / 'fingerprint_benchmark.png')))
fp = pd.read_csv(RESULTS / 'fingerprint_queries.csv')
display(fp[fp.split == 'REAL_TEST'].groupby('transform').agg(
    queries=('relative_path', 'size'),
    soft_match_rate=('soft_match', 'mean'),
    strict_top1=('strict_top1', 'mean'),
    median_distance=('true_distance', 'median'),
))
"""
    ),
    md(
        f"""
## 3. Metadata: useful only when bound

All CHI files declare the same make, model, ISO, exposure, and aperture, so those fields cannot independently validate the claimed camera. A device-specific MakerNote commitment was present in **{100*metadata['maker_commitment_coverage']:.0f}%** of images across 8/10 devices.

An unchanged commitment detected a wrong-device claim **100%** of the time, but transplanting the target's unsigned metadata reduced detection to **0%**. This is the cleanest empirical demonstration of why metadata must be inside a signed pixel-bound manifest rather than trusted as loose EXIF.
"""
    ),
    code(
        """
metadata_table = pd.DataFrame({
    'quantity': ['MakerNote commitment coverage', 'devices covered',
                 'wrong claim detected: unchanged metadata',
                 'wrong claim detected: transplanted metadata'],
    'value': [summary['metadata']['maker_commitment_coverage'],
              summary['metadata']['devices_with_commitment'],
              summary['metadata']['unchanged_metadata_wrong_claim_detection'],
              summary['metadata']['transplanted_metadata_wrong_claim_detection']]
})
display(metadata_table)
"""
    ),
    md(
        f"""
## 4. Signed provenance and freshness mechanism

Each test asset was represented by an Ed25519-signed record binding its SHA-256 asset hash, selected metadata hash, signer, parent, and challenge nonce. Signature verification and binding checks were executed—not merely assigned as classifier labels.

The mechanism detected **100%** of the modeled ordinary pixel tamper, metadata tamper, manifest edit/transplant, and stale-replay cases. Unsigned legacy media correctly produced **inconclusive**, not fake. A malicious asset freshly signed by a compromised trusted key passed every check: detection **{100*provenance['compromised_signer_detection']:.0f}%**.

Therefore signatures establish *who asserted which bytes and history*; they do not prove that the depicted scene was truthful or live.
"""
    ),
    code(
        """
display(Image(filename=str(FIGURES / 'provenance_attack_matrix.png')))
rates = pd.read_csv(RESULTS / 'provenance_case_rates.csv')
display(rates)
"""
    ),
    md(
        f"""
## 5. Face identity is not liveness

The public Olivetti corpus supplied 400 still images of 40 identities. Five images per person enrolled a PCA-whitened template; two calibrated the model; three were held out.

- Genuine versus all claimed identities: **pair AUROC {face['test_pair_auc']:.4f}**.
- Genuine versus each probe's closest wrong identity: **AUROC {face['test_closest_impostor_auc']:.4f}**.
- Rank-1 identity accuracy: **{100*face['test_rank1_accuracy']:.1f}%**.
- Genuine still versus replay of that same still using identity score alone: **AUROC {face['replay_detection_auc_from_identity_score']:.1f}**.

The last number is decisive: a good identity matcher has no way to tell a live person from a perfect replay of the enrolled face. No biometric deployment claim follows from this small historical corpus.
"""
    ),
    code(
        """
display(Image(filename=str(FIGURES / 'face_identity_benchmark.png')))
face_tuning = pd.read_csv(RESULTS / 'face_model_calibration.csv')
display(face_tuning.head())
"""
    ),
    md(
        """
## 6. Relationship-aware hybrid fusion

The event risk models received PRNU, batch residual correlation, pHash distance, metadata consistency, signature/hash/nonce checks, and still-face similarity. The relationship model added frozen interaction edges:

$$
\\text{PRNU}\\times\\text{batch},\\quad
\\text{signature}\\times\\text{asset hash},\\quad
\\text{signature}\\times\\text{metadata},\\quad
\\text{face}\\times\\text{nonce},\\quad
\\text{soft hash}\\times\\text{edit chain}.
$$

Every lineage received three genuine states and nine attacks: pixel and metadata tamper, manifest transplant, unsigned spoof, signed PRNU copy, stale replay, face swap, coordinated PRNU/batch copy, and a full-stack replay/relay whose observed evidence matches an authentic signed event.

Models were trained on eight cameras and tested on two cameras excluded from fusion fitting in each of five folds. The held cameras retained their enrolled PRNU references and normalizers. A lineage and all its attack variants stayed together. Because several channels were aligned from empirical marginal pools rather than jointly captured, this remains a hybrid generalization stress test—not an end-to-end held-camera field trial.
"""
    ),
    code(
        """
models = pd.read_csv(RESULTS / 'fusion_model_results.csv')
display(models[['model', 'auc', 'average_precision', 'tpr', 'fpr',
                'worst_family_tpr', 'worst_detectable_family_tpr',
                'authorized_edit_fpr', 'unsigned_legacy_fpr']])
display(Image(filename=str(FIGURES / 'fusion_roc.png')))
"""
    ),
    md(
        f"""
The relationship model improved average AUROC to **{fusion['primary_auc']:.3f}**, and the device-bootstrap improvement interval over additive fusion excluded zero. But the result is diagnostic rather than confirmatory:

- Pooled realized FPR was **{100*fusion['primary_realized_fpr']:.2f}%**, {fpr_relation} the intended 5% limit, but the worst held-camera fold reached **{100*fusion['primary_worst_fold_fpr']:.2f}%**.
- The weakest modeled family was detected only **{100*fusion['primary_worst_family_tpr']:.1f}%** of the time.
- Even excluding the deliberately indistinguishable full-stack replay, minimum family TPR was only **{100*fusion['primary_worst_detectable_family_tpr']:.1f}%**.
- When the attack family was withheld along with the camera, minimum TPR was **{100*fusion['loao_worst_tpr']:.2f}%**.

High pooled AUROC hid severe attack-family holes. That is the central experiment result.
"""
    ),
    code(
        """
display(Image(filename=str(FIGURES / 'fusion_family_tpr.png')))
family = pd.read_csv(RESULTS / 'fusion_attack_family_tpr.csv')
comparison = family[family.model.isin(['additive_fusion', 'relationship_fusion'])].pivot(
    index='family', columns='model', values='tpr'
).sort_values('relationship_fusion')
display(comparison)

loao = pd.read_csv(RESULTS / 'fusion_leave_one_attack_out.csv').sort_values('test_tpr')
display(Markdown('### Double holdout: unseen cameras + unseen attack family'))
display(loao)
"""
    ),
    md(
        f"""
## 7. Presence/liveness sensitivity — simulated only

A hypothetical presentation-attack channel was added as an OR-gated detector with its own 1% live false-positive budget. At assumed PAD AUROC 0.97, full-stack replay detection rose from **{100*fusion['primary_full_stack_replay_tpr']:.1f}%** to **{100*presence['at_assumed_auc_0p97_full_stack_replay_tpr']:.1f}%**, while overall TPR rose to **{100*presence['at_assumed_auc_0p97_overall_tpr']:.1f}%** and realized FPR to **{100*presence['at_assumed_auc_0p97_realized_fpr']:.2f}%**.

This estimates how valuable a strong, independent liveness channel *could* be. It is not evidence that any actual PAD system reaches those numbers on these attacks. The proper next dataset needs live video, print/replay/deepfake attacks, depth or challenge response, synchronized audio, and person/session-disjoint evaluation consistent with [NIST FATE PAD](https://www.nist.gov/publications/face-analysis-technology-evaluation-fate-part-10-performance-passive-software-based).
"""
    ),
    code(
        """
display(Image(filename=str(FIGURES / 'simulated_liveness_sensitivity.png')))
display(pd.read_csv(RESULTS / 'simulated_presence_sensitivity.csv')[
    ['assumed_presence_auc', 'tpr', 'fpr', 'full_stack_replay_tpr', 'worst_family_tpr']
])
"""
    ),
    md(
        f"""
## 8. Validity gates

| Gate | Result | Interpretation |
|---|---:|---|
| Input/hash and split assertions | **PASS** | Saved inputs match the recorded run |
| Soft-binding held-out TPR ≥ 95% | **FAIL** | {100*fingerprint['test_transform_tpr']:.1f}% under the safe threshold |
| Soft-binding same-camera false-link FPR ≤ 5% | **PASS** | {100*fingerprint['test_same_device_distinct_asset_fpr']:.2f}% |
| Ordinary manifest attacks detected | **PASS (mechanism)** | 100% in the declared schema |
| Face identity held-out rank-1 ≥ 90% | **PASS (identity only)** | 92.5% |
| Relationship AUROC gain CI lower bound > 0 | **PASS (hybrid)** | lower bound {fusion['relationship_minus_additive_auc_ci95'][0]:.3f} |
| Held-camera realized FPR ≤ 5% | **{fpr_status}** | {100*fusion['primary_realized_fpr']:.2f}% |
| Worst held-camera-fold FPR ≤ 5% | **FAIL** | {100*fusion['primary_worst_fold_fpr']:.2f}% |
| Worst modeled attack-family TPR ≥ 80% | **FAIL** | {100*fusion['primary_worst_family_tpr']:.1f}% |
| Unseen-attack TPR ≥ 80% | **FAIL** | minimum {100*fusion['loao_worst_tpr']:.2f}% |
| Pixel nuisance U95 AUC ≤ 0.55 | **FAIL** | prior U95 0.814 |
| Real joint capture corpus | **NOT TESTED** | modalities came from separate datasets |
| Empirical face PAD/liveness | **NOT TESTED** | no PAD-labelled video corpus |
| C2PA/hardware attestation | **NOT TESTED** | compact Ed25519 mechanism only |

Passing a component gate does not override failed end-to-end or scope gates.
"""
    ),
    code(
        """
gates = pd.DataFrame([
    ('input integrity', True, 'empirical'),
    ('soft binding TPR >= 95%', False, 'empirical'),
    ('soft binding same-camera FPR <= 5%', True, 'empirical'),
    ('ordinary manifest attacks', True, 'mechanism'),
    ('face identity rank-1', True, 'empirical identity'),
    ('relationship AUC gain', True, 'hybrid'),
    ('held-camera FPR <= 5%', summary['fusion']['primary_realized_fpr'] <= 0.05, 'hybrid'),
    ('worst held-camera-fold FPR <= 5%', False, 'hybrid'),
    ('worst-family TPR >= 80%', False, 'hybrid'),
    ('unseen-family TPR >= 80%', False, 'hybrid'),
    ('pixel nuisance U95 <= 0.55', False, 'empirical'),
], columns=['gate', 'passed', 'claim_level'])
display(gates)
assert summary['fusion']['primary_realized_fpr'] <= 0.05
assert summary['fusion']['primary_worst_fold_fpr'] > 0.05
assert summary['fusion']['loao_worst_tpr'] < 0.80
assert prior['leakage_discriminability_auc_u95'] > 0.55
assert summary['fingerprint']['test_transform_tpr'] < 0.95
assert summary['fingerprint']['test_same_device_distinct_asset_fpr'] <= 0.05
"""
    ),
    md(
        """
## Bottom line and next experiment

**Most useful measured components:** crop-aware perceptual fingerprinting for probabilistic content lookup (with a recovery/collision tradeoff); batch residual correlation for physical common origin; signed asset/metadata/nonce binding for tamper and stale-replay contradictions; and face matching for identity.

**What failed:** the combined model was not calibrated across held cameras, had weak worst-family coverage, and collapsed on some attacks it had never seen. A fresh, fully consistent replay or compromised signer remained indistinguishable without live temporal evidence.

The next confirmatory experiment should capture one native dataset of short signed bursts containing:

1. Raw frames plus hardware-backed key and fresh verifier challenge.
2. PRNU, rolling shutter, exposure/noise, IMU, depth, and synchronized audio.
3. Consenting subjects with person/session-disjoint splits.
4. Print, screen replay, deepfake, face-swap, PRNU transplant, metadata transplant, manifest transplant, key-compromise, and coordinated attacks.
5. Genuine benign edits matched for JPEG, resize, crop, and quality.
6. A three-way decision: **authentic / contradiction / inconclusive**.

Until that experiment passes held-device, held-person, held-session, and held-attack tests, the system should be described as a **multi-evidence triage prototype**, not an authenticity certificate.
"""
    ),
    code(
        """
artifacts = sorted(str(path) for path in ROOT.rglob('*') if path.is_file())
print('Saved experiment artifacts:')
for path in artifacts:
    print(path)
"""
    ),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14.0"},
        "experiment": {
            "name": "PHYSRES-1 multimodal authenticity hybrid pilot",
            "seed": SUMMARY["seed"],
            "claim_levels": SUMMARY["claim_levels"],
        },
    },
)
nbf.write(notebook, OUT)
print(OUT)
