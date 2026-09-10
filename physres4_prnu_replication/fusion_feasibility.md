# PAD versus PAD+PRNU fusion: feasibility audit

Audit date: 2026-08-13

## Verdict

The existing PHYSRES2/PHYSRES3 files **cannot support the requested confirmatory claim**: a genuinely nested PAD-versus-PAD+PRNU test with independently held-out physical acquisition devices, playback displays, subjects, operators, and sessions.

They can support a smaller **exploratory, metadata-model-disjoint continuity experiment** after all models are refit under one new split. That experiment must not be described as physical-device-disjoint, session-disjoint, an independent replication, or a general liveness result.

Accordingly, this audit does not create or run `pad_prnu_fusion.py`. The preconditions for its intended confirmatory interpretation are absent.

## What is actually joinable

| Item | Evidence in the current files |
|---|---:|
| PHYSRES2 total clip/sequence rows | 197 |
| PHYSRES2 independent source groups | 44 |
| UniqueData rows with video PAD features | 60: 30 live + 30 replay |
| NUAA rows | 137; no matching PHYSRES3 video-PRNU record |
| PHYSRES3 PRNU-eligible paired sources | 29 |
| Exact PAD/PRNU intersection | 58 clips from 29 sources: 29 live + 29 replay |
| Missing pair | One source excluded because its live video is 176 x 144, below the fixed 320-pixel crop |
| PAD feature bundles available | `still_center` 65-D, `still_full` 65-D, `multi_static` 130-D, `temporal` 203-D, `temporal_full` 203-D, `relationship` 560-D |
| Raw PRNU records available | Exactly one record for each of the 58 source/probe pairs |

The join is one-to-one on `(source_id, label)`. The relevant inputs are:

- `/Users/rick/Downloads/physres2_real_pad/artifacts/manifest.csv`
- `/Users/rick/Downloads/physres2_real_pad/artifacts/features_v3.npz`
- `/Users/rick/Downloads/physres3_prnu_heat_transfer/artifacts/video_continuity/manifest.csv`
- `/Users/rick/Downloads/physres3_prnu_heat_transfer/artifacts/video_continuity/raw_clip_scores.csv`
- `/Users/rick/Downloads/physres3_prnu_heat_transfer/artifacts/video_continuity/provenance.json`

The raw PRNU table exposes PCE, local-peak NCC, aligned zero-lag NCC, a fixed-shift zero-lag control, aligned-minus-shifted NCC, and peak displacement. These features can be recombined without reusing the existing trained PRNU classifier.

## Why the requested strict test is not identifiable

### 1. Hardware is represented by free-text model names, not unit identities

For the 58 intersecting clips, the PAD manifest contains 54 raw acquisition-phone strings (49 after conservative Unicode/case/punctuation normalization) and 28 playback-phone strings. It contains no physical acquisition-unit ID, playback-display-unit ID, serial hash, or independently collected unit fingerprint. Thus two rows with the same model can be different units, while spelling variants can be the same unit. A model-name split cannot prove that a physical device was held out.

This is not merely theoretical. The existing PHYSRES3 folds separate identity types and use exact case/whitespace-normalized strings. Under a conservative cross-role normalization, **eight hardware labels cross its outer folds**, including aliases of iPhone 11, Samsung A51, Samsung Galaxy A22, Oppo, Redmi, and Xiaomi Redmi Note 8. Therefore the existing PRNU out-of-fold scores do not meet the stricter hardware-model boundary either.

### 2. There is no independent enrollment/probe session

PHYSRES3 estimates a fingerprint from 12 frames in the first 30% of a live video and tests it against 12 frames in the last 30% of that **same video**. Its provenance file correctly labels the result `exploratory_same_video_same_session_feasibility` and states that one video per enrolled device prevents session-disjoint validation.

Container, stabilization, denoising, compression, scene, and temperature effects can persist across those two segments. They cannot be separated from stable sensor PRNU with this design.

### 3. Recorder continuity is confounded with the PAD label

For each source, the live probe is recorded by the same phone/session as its enrollment segment, while the replay probe is a separately recorded video. Therefore PRNU can improve classification simply by detecting “same recorder as enrollment” versus “different recorder,” even if it has learned nothing about liveness or display replay artifacts.

A valid fusion study must make recorder identity non-predictive of the PAD label: every acquisition unit must record both bona-fide and replay attempts, and its PRNU reference must come from a separate enrollment session.

### 4. The existing PAD and PRNU OOF predictions cannot be stacked

Only 2 of the 29 shared sources have the same old PAD and PRNU fold number; 27 differ. Training a fusion layer directly on those two OOF files would not be nested stacking: a base learner contributing one meta-training row can have seen another row later used as meta-test data. The PAD learner, PRNU calibration, modality selection, score scaling, fusion learner, and threshold would all have to be refit inside one common outer split.

### 5. This corpus has already informed method development

PHYSRES2 selected PAD representations on these records, and PHYSRES3 developed and audited its temporal/PRNU protocol on the same 29 eligible pairs. Even perfect resplitting now is an internal exploratory estimate, not a preregistered independent replication.

## What a downgraded exploratory analysis could do

If a model-label-disjoint pilot is still useful, use all 29 paired sources and rebuild the split before fitting anything:

1. Normalize identifiers with Unicode NFKC, case-folding, whitespace collapse, and punctuation removal.
2. Make one undirected graph whose source nodes are joined whenever they share a declared subject, capture operator, acquisition-phone label, or playback-phone label. Hardware labels must share one namespace across acquisition and playback roles.
3. This yields 16 connected components with source counts `5, 4, 3, 3, 2, 2`, plus ten singletons. Assign intact components, largest first with a locked seed, to five folds of approximately 5–6 sources.
4. For each outer fold, generate inner component-disjoint OOF PAD scores on the other four folds. Select any PAD feature bundle only from those inner OOF predictions.
5. Fit the fusion layer on inner OOF PAD scores plus raw, label-independent PRNU features. Refit the selected PAD base learner on all outer-training rows, then score the untouched outer fold once.
6. Never use subject, operator, phone, display, file/container metadata, fold ID, or source ID as a predictor. They are grouping variables only.

Even this repaired analysis must be titled “same-session recorder-continuity fusion feasibility.” Its 29 paired source clusters are too few for a stable 5% BPCER operating point; AUC should be primary and thresholded error rates descriptive.

## Exact confirmatory acquisition design

Use **10 mutually disjoint acquisition islands**. Each island contains identifiers never reused by another island:

- 2 physical acquisition units, giving 20 units total at minimum;
- 2 physical playback displays;
- at least 5 subjects;
- at least 2 capture operators;
- at least 2 temporally separated sessions per acquisition unit.

Within every island, each acquisition unit must record both classes for each subject:

- bona-fide presentation;
- screen replay on each island display.

Collect PRNU enrollment material in session A. Collect all PAD probes in session B or later. Include repeat days, lighting states, and device temperatures when practical. Record native probes plus real processing paths for JPEG, H.264, crop, scale, stabilization, and low light; do not simulate every condition from a common decoded derivative.

Required manifest fields:

`attempt_id`, `lineage_id`, `source_media_id`, `label`, `attack_family`, `subject_id`, `operator_id`, `acquisition_unit_id`, `acquisition_model_id`, `display_unit_id`, `display_model_id`, `enrollment_session_id`, `probe_session_id`, `capture_timestamp`, `condition`, `codec`, `codec_parameters`, `crop`, `scale`, `stabilization`, `illumination`, and file SHA-256.

Unit IDs should be blinded salted hashes. Model names remain descriptive metadata and are not substitutes for unit IDs.

## Predeclared nested folds

1. Lock the ten islands and a seed before labels are analyzed.
2. Pair islands into five balanced outer folds using only preregistered sample counts, never outcome scores.
3. At outer fold `f`, its two islands are test-only. The other eight islands form four inner folds of two islands each.
4. All feature selection, missing-value handling, standardization, regularization, PRNU-method selection, fusion fitting, score calibration, and threshold selection occur within the inner loop.
5. The outer test fold is scored once. No test-derived exclusion, alignment choice, crop choice, or threshold update is permitted.
6. Before fitting, assert zero overlap across train/dev/test for physical acquisition unit, display unit, subject, operator, session, source lineage, and derived-file lineage.

For an unseen-but-enrolled-device protocol, a test device's session-A PRNU reference may be used to score that same device's session-B test attempt. No data from that device may train or tune a population-level classifier.

## Locked models for PAD versus fusion

Use the same outer attempts for every comparison.

- **PAD-only:** a predeclared PAD model, with any representation choice made only in the inner loop.
- **PRNU-only controls:** classic NCC, empirical cutoff, and Gaussian weighting evaluated separately. Designate one as primary before running; do not select the winner on outer results.
- **PAD+PRNU:** ridge logistic stacking with inputs `[inner-OOF PAD score, PRNU score]`. Fit the stacker only on inner OOF base scores. Use a fixed regularization value or tune it only in an additional training-only layer.

If Gaussian weighting is the preregistered primary, classic NCC and empirical cutoff are secondary controls. Report all three regardless of direction.

## Metrics and uncertainty

The unit of analysis is a complete capture attempt, never a frame.

Primary endpoint:

- paired change in pooled outer-OOF ROC AUC, `AUC(PAD+Gaussian PRNU) - AUC(PAD)`.

Secondary endpoints:

- partial AUC at BPCER <= 5%;
- APCER at a threshold locked from inner-OOF bona-fide scores;
- BPCER at that same locked threshold;
- EER, Brier score, and calibration slope;
- per-condition and per-attack-family AUC/APCER;
- worst-island and worst-condition results;
- PAD+NCC and PAD+empirical-cutoff paired deltas.

Bootstrap specification:

1. Save one final outer-OOF prediction table containing every model score for every attempt.
2. Draw 10,000 paired hierarchical replicates with the locked seed.
3. Resample the ten acquisition islands with replacement and retain every attempt and both model scores inside each selected island. Give repeated island draws synthetic cluster IDs. Do not perform a naive second-stage resample because subjects and acquisition units are crossed, not nested, within an island.
4. Recompute each metric and its paired fusion-minus-PAD difference. Do not resample frames.
5. Report percentile 95% intervals and the complete replicate table.
6. Treat Gaussian fusion as the sole primary hypothesis. Apply Holm correction if confirmatory claims are made for the two secondary PRNU filters or multiple degradation conditions.

A defensible preregistered success gate is: primary AUC gain at least 0.03, its paired 95% interval excludes zero, clean-condition BPCER is non-inferior within 0.01 absolute, and no preregistered attack/condition suffers an AUC loss greater than 0.03. With only 20 acquisition units, emphasize the interval rather than a binary p-value.

## Leakage assertions that must pass before execution

- No acquisition unit, display unit, subject, operator, probe session, source lineage, or derivative lineage crosses an outer boundary.
- The analogous assertion passes for every inner split.
- Every acquisition unit contributes both bona-fide and attack probes.
- Every PRNU enrollment session differs from its probe session.
- Transform parameters and exclusion rules are label-independent and locked before scoring.
- Fingerprints use enrollment material only; PAD frames and probe residuals never enter the fingerprint estimate.
- Base-model OOF scores used to train the fusion layer come from models that never saw that row's connected component.
- Thresholds and score scaling use inner-training/validation records only.
- All decoded inputs, manifests, code, environment, predictions, and bootstrap replicates are checksum-pinned.

## Reproducibility anchors for this audit

| File | SHA-256 |
|---|---|
| PHYSRES2 `manifest.csv` | `f379ba85ff91631781ac02b01050c8b951e9b8332eab5f9742b6d9538cf2dfab` |
| PHYSRES2 `features_v3.npz` | `d8a44d9e65852639405fedd8daae378e2680a055525b65df388db47fa5882c6b` |
| PHYSRES3 video `manifest.csv` | `032a848273527afd03e89460ac42aac18c04e8a3889d750b0db69d76159e7502` |
| PHYSRES3 `raw_clip_scores.csv` | `b7515086e7de59b7a382771fc5738e0a931b17e8512a677c59e9508b7a849f67` |
| PHYSRES3 video `provenance.json` | `80a90122474fcd2e027dc5fb56aa0ab1051bc7d7321ef4dbf5f13d9fd4c285ee` |

## Decision

Do not present a fusion number from the current OOF artifacts. Acquire the missing physical-unit and independent-session data first. If a fast hypothesis-generating result is desired, explicitly authorize the downgraded 29-source model-string-disjoint protocol above and keep its conclusion limited to recorder continuity on this already-used sample.
