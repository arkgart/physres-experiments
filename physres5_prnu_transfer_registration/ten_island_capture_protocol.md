# Prospective ten-island physical capture protocol

Protocol label: **PHYSRES5-ARM-B-10I-R2-TEMPLATE**  
Status: **preregistration-ready template; not yet frozen, approved, or executed**  
Primary comparison: **nested outer-out-of-fold PAD versus PAD + classic centered spatial NCC**

This document becomes a preregistration only after every `FREEZE[...]` field in Section 15 is filled, the protocol and referenced artifacts are checksum-pinned, and the signed freeze record says `FROZEN_BEFORE_E`. Until then, phrases such as “fixed,” “locked,” and “predeclared” describe the required final design, not a claim that a freeze has already occurred. No outcome-bearing probe may be captured, decoded, or scored before that record exists.

## 1. Purpose and claim boundary

This arm tests whether a conventional PRNU match score adds generalizable value to face presentation-attack detection (PAD) under independent acquisition islands, genuinely separate sessions, measured physical low light, native camera stabilization, and replay attacks shown on identified physical displays.

An outer test fold contains two entire islands. Capture units, displays, subjects, operators, rooms, source media, and all derivatives from those islands are absent from PAD fitting, calibration, fusion fitting, hyperparameter selection, and threshold selection. Enrollment media from a held-out capture unit may form that unit's prespecified PRNU template, as in an enrolled authenticator, but no held-out probe may update that template or any fitted parameter.

The arm can support claims only about the enrolled units, display-replay attacks, light ranges, stabilization modes, and procedures represented here. It does not establish face identity recognition, resistance to print or mask attacks, attribution to an unenrolled sensor, or generalization to unrepresented attack instruments. Pixel darkening, synthetic noise, post hoc warping, and software stabilization do not count as low light or native stabilization.

Classic globally centered spatial normalized cross-correlation (NCC) is the sole confirmatory PRNU scorer. Adaptive radial weights, empirical cutoffs, Gaussian weights, PCE, learned PRNU embeddings, metadata features, and test-time transform searches are excluded from confirmatory fusion. They may appear only in a separately labeled exploratory appendix whose results cannot promote the system.

## 2. Ten independent acquisition islands

Create islands `I01` through `I10`. Each island contains exactly:

- two individually serialized capture units, `Ixx-C01` and `Ixx-C02` (20 units total);
- two individually serialized displays, `Ixx-DP01` and `Ixx-DP02` (20 replay instruments total);
- one source-media unit, `Ixx-SRC01`, never used as a probe recorder or enrolled PRNU target;
- five consenting adult subjects, `Ixx-P01` through `Ixx-P05` (50 subjects total);
- two operators, `Ixx-O01` and `Ixx-O02`, who perform no work in another island; and
- one room or curtained acquisition bay, mounting kit, media store, and platform account not used by another island.

Within an island, `C01` and `C02` must be the same manufacturer, model, camera module, native 1920×1080 readout mode, firmware, and camera-application version, but have different verified serial numbers. An island therefore tests two physical units of one model rather than confounding unit identity with model. Prefer a different model in every island; if a model is repeated across islands, the repeated-model map must be recorded in `FREEZE[CAPTURE_INVENTORY]` and cannot be used to alter folds after capture.

Both units must expose a verifiable native electronic-stabilization off/on control. Fixed optical stabilization is inventoried and held constant. A unit that cannot expose or reliably record the requested state is replaced before the freeze. Replacement after `E` creates a new unit ID and requires the entire island to restart before any probe; old and replacement media are never pooled.

Nothing may cross islands: capture or source units, displays, subjects, operators, rooms, accounts, source clips, calibration files, mounting kits, fitted preprocessing, PAD checkpoints trained on study data, score calibrators, fusion coefficients, or decision thresholds. Frames or encodes descended from the same source clip remain in one island. Validation never splits by frame, clip, unit, subject, or display in place of the island.

## 3. Ethics, privacy, and safety gate

No face capture begins until the responsible institution documents the applicable human-subject, biometric-data, consent, retention, withdrawal, and incident-response requirements. Consent must explicitly cover bona fide video, replay construction, PAD/PRNU analysis, controlled low light, retention duration, authorized viewers, and whether de-identified derivatives may be shared.

Keep the name-to-pseudonym key encrypted outside the analysis store. Analysis manifests contain only protocol IDs. A withdrawal is handled under the approved process and logged; a subject is not silently replaced after outcomes are available. Recognizable media are not released unless the consent and institutional determination expressly permit it. Code and nonidentifying manifests should be released by default.

Screen content is screened for photosensitive-epilepsy risk; no flashing challenge is used. Walkways retain safe illumination even when the face plane is at 5 lux. Stop a session for participant discomfort, unsafe heat, damaged equipment, or an uncorrectable lighting or electrical hazard.

## 4. Sessions and temporal independence

Each island follows exactly three acquisition sessions:

| Session | Minimum timing | Required work |
|---|---:|---|
| `E` | baseline | PRNU enrollment only: 40 bright flat stills and four 12-second native flat-field videos per capture unit, plus diagnostics |
| `P1` | at least 48 hours after `E` | session-specific source clips, then randomized bona fide and replay probes |
| `P2` | at least 7 full days after `P1` | new session-specific source clips, then an independently randomized probe replicate |

Intervals are verified from synchronized host timestamps. At the start of every session, power-cycle each unit, remove and remount it, start a new immutable media directory, verify serial/module/firmware, resynchronize clocks, and remeasure geometry, light, and display settings. `P2` cannot be a continuation of `P1`. Enrollment material is never collected during a probe session, and a probe frame never updates an enrolled fingerprint.

Both exclusive operators participate in both probe sessions and record both classes. The checksum-pinned schedule balances their assignments across subjects, units, light, stabilization, and replay display; operator never determines class.

## 5. Frozen acquisition modes

### 5.1 Native video and motion

Acquire native 1920×1080, nominal 30 fps, landscape, 12.00-second video using the same module and native codec/profile on both units of an island. Record container, codec, profile, level, pixel format, nominal and measured frame rate, bitrate, GOP, rotation, color metadata, OS, firmware, and camera-app version with `ffprobe` plus the equipment ledger. Do not transcode before the original byte length and SHA-256 are archived.

Disable beauty filters, portrait effects, background replacement, digital zoom, HDR bracketing, and automatic post-capture enhancement when the native interface permits. Record any control that cannot be disabled. Auto-exposure and auto-white-balance may remain enabled only under the same frozen policy for every class and session.

Both stabilization conditions use the same handheld motion path: a 10-degree horizontal pan in each direction plus a 5-degree vertical return during the scored interval, paced by an inaudible visual metronome outside the field of view. The two conditions are:

- `EIS_OFF`: native electronic stabilization off;
- `EIS_ON`: native electronic stabilization on.

No tripod or software-stabilized condition enters the confirmatory matrix. Photograph the camera UI or retain an API log proving the requested state before each block. Frame-transform and crop trajectories are manipulation checks; they may flag `SETTING_UNVERIFIED` but may not relabel a clip based on PAD or NCC performance.

### 5.2 Measured light

The two physical light strata are:

- `NORMAL`: 500 ± 50 lux, hence 450–550 lux inclusive;
- `LOW`: 5 ± 1 lux, hence 4–6 lux inclusive.

Measure incident illuminance at the face plane immediately before and after every clip with a calibrated lux meter facing the camera; both readings must fall inside the scheduled range. Record meter manufacturer, model, serial, calibration certificate/date/due date, and correlated color temperature if supported. Before each block, measure left, center, and right face-plane positions; maximum deviation from their mean must be at most 15%.

For replay, measure ambient incident light with the display temporarily black, then restore its frozen playback state. Measure display white luminance separately and hold it at 150 ± 15 cd/m². Emitted screen light is not reported as ambient lux. Digital darkening cannot repair an out-of-range capture.

### 5.3 Displays

Inventory display manufacturer, model, serial, panel technology, dimensions, native resolution, refresh rate, color mode, brightness, white luminance, and playback application/version. Use native resolution, 100% scale, no frame interpolation, no dynamic contrast, and no automatic brightness. Photograph the serial label and settings at `P1` and `P2`.

`DP01` and `DP02` define the two attack classes within an island. They should differ in manufacturer or panel technology where feasible, but neither display nor a derivative played on it may leave the island.

## 6. Session-matched replay sources and face challenge

For every `subject × probe session × light × stabilization` cell, record an immutable source clip on `SRC01` before that session's randomized probe block. A `P1` source is used only for `P1`; a `P2` source is newly recorded and used only for `P2`. Preserve source bytes and SHA-256. The same source clip is replayed on `DP01` and `DP02` for both capture units in its matched cell.

The bona fide performance and its two display replays use the same preassigned motion script and the same session-randomized four-digit prompt. Prompt IDs are balanced across the three classes by construction, and audio is excluded from PAD input. Thus PAD cannot win merely because bona fide and replay clips contain different prompts or because old replay sources are reused in only one probe session. A source or prompt substitution is a protocol deviation, not an interchangeable replacement.

The 12-second script is:

1. neutral frontal pose;
2. blink twice;
3. turn left and return, then right and return; and
4. read the scheduled four-digit prompt.

Replay is noninteractive. A synchronized slate precedes, but is excluded from, the scored content. The scored window is seconds 2.0 through 10.0 after the verified first content frame.

## 7. Confirmatory acquisition matrix and volume

There are exactly three class levels: `BONA_FIDE`, `REPLAY_DP01`, and `REPLAY_DP02`. The planned unit is one outcome-blind scheduled take for every cell:

`2 capture units × 5 subjects × 2 probe sessions × 2 light levels × 2 native-stabilization levels × 3 classes = 240 clips/island`.

Across ten islands, the one-take design contains **2,400 probe clips**. A second scheduled take may be used only if `FREEZE[TAKES_PER_CELL] = 2` is selected from the design-only power report before `E`; it doubles the total to **4,800 probe clips**. Technical retakes are lineage-preserved corrections, not analytic repetitions and not additions to the planned volume.

Every acquisition unit records all three classes in every session, light, and stabilization stratum. No unit, display, subject, session, light, stabilization, or operator is class-confounded.

## 8. Randomization and immutable schema

Generate the complete schedule before `E` with `FREEZE[RANDOMIZATION_GENERATOR_VERSION]` and `FREEZE[RANDOMIZATION_SEED]`; write it to an immutable table whose SHA-256 is `FREEZE[RANDOMIZATION_SCHEDULE_SHA256]`. Within each island and session, constrained block randomization must:

- permute the three class clips within each matched subject/unit/light/stabilization triplet;
- balance `O01` and `O02` across class, unit, subject, light, stabilization, and early/late order;
- balance prompt IDs across class by using the matched prompt in all three clips;
- alternate light and stabilization block order across subjects without requiring unsafe rapid relighting; and
- prevent operator, display, prompt, or source ID from serving as a class shortcut.

Rest breaks are allowed, but operators may not reorder clips believed to be difficult. The station never displays PAD, NCC, or derived quality scores.

Use an immutable clip ID:

`Ixx-Pyy-Czz-Sn-LIGHT-EIS-CLASS-Rr-Tt`

where `Sn ∈ {P1,P2}`, `Rr` is scheduled take 1 or the preregistered take 2, and `Tt` is original `T0` or the single permitted technical retake `T1`. Use `DP01` or `DP02` in `CLASS`; bona fide uses `BONA_FIDE`. IDs are manifest values, never inferred from directory names.

The signed original-media schema must include, at minimum:

- protocol revision; island, subject, capture-unit, source-unit, display, operator, room, session, block, take, prompt, and schedule-order IDs;
- scheduled and observed class, light, stabilization, start/end UTC, clock offset, path, bytes, SHA-256, and parent source SHA-256;
- width, height, nominal/measured fps, decoded frames, duration, container, codec/profile/level, pixel format, bitrate, GOP, rotation, and color fields;
- module, firmware, app, focus/exposure/white-balance policy, effects, requested EIS, EIS evidence, motion-path checks, geometry, pre/post lux, lux-meter ID, and spatial-uniformity result;
- display serial/settings/luminance, source-session and prompt match, consent code, capture status, QC flags, retake reason, operator signature, and ingest UTC.

Every derivative adds parent and derivative SHA-256, exact command/config, code commit, environment digest, creation UTC, and purpose. The lineage graph is explicit:

`subject performance → session-specific source → physical display → native capture → decoded frame → face crop/residual → PAD/NCC score → calibrated outer-fold prediction`.

## 9. PRNU enrollment and classic-NCC feature

At `E`, acquire per capture unit:

- 40 bright, defocused, spatially flat 1920×1080 stills in the exact probe readout mode;
- four 12-second native bright flat-field videos, two with each requested EIS state, for repeatability/manipulation diagnostics; and
- one lens-capped diagnostic for hot/dead-pixel QC, never used as fingerprint input.

Enrollment stills are ordered by immutable acquisition ID. A still passes only if it decodes at 1920×1080 RGB, has no duplicate SHA-256, mean 8-bit luminance in `[64, 217]`, at most 0.10% of pixels at `≤2` or `≥253`, coefficient of variation of 16×16 block means at most 0.10, and 8-bit grayscale Laplacian variance at most 20. These thresholds and the implementation hash must be confirmed in `FREEZE[QC_SPEC]` using a nonstudy phantom rehearsal.

If fewer than 40 of the scheduled stills pass, acquire exactly one outcome-blind supplemental block of 10 stills before `P1`, append their immutable IDs, and use the earliest 40 passing stills. If fewer than 40 pass after that single block, the unit fails enrollment readiness: replace it and restart `E` for the whole island before any probe. After `P1` starts, no supplemental enrollment, replacement template, or probe-informed selection is permitted. This is the complete deterministic shortfall rule.

Freeze the exact `extract_multiple_aligned` implementation and code SHA, denoiser/wavelet, levels, sigma, channel handling, numerical precision, intensity weighting, and enrolled fingerprint SHA-256 in `FREEZE[PRNU_EXTRACTOR]`. Enrollment and probe residuals use the same extractor family and exact 1920×1080 resolution.

For each probe, leave its residual untouched. On the predeclared common support with a fixed 64-pixel border removed on all sides, compute globally centered spatial NCC between the residual and the intensity-weighted enrolled fingerprint. There is no wraparound shift, query-specific crop/scale, inverse-registration search, or radial weighting. Sample the frame nearest each integer second from 2 through 10 inclusive (nine target frames), clip each finite NCC to `[-1 + 1e-7, 1 - 1e-7]`, apply Fisher's `atanh`, and average the nine transformed values. This mean Fisher-z classic-NCC score to the declared recorder is the only PRNU fusion feature.

Score each probe against the full 20-unit gallery for descriptive top-1 rank, genuine-minus-best-impostor margin, and same-model impostor checks. Gallery outputs are secondary and do not replace the declared-recorder feature.

## 10. PAD freeze and model-input firewall

Before `E`, fill and hash all of:

- `FREEZE[PAD_ARCHITECTURE_AND_SOURCE]`: architecture, source repository/commit, license, and task head;
- `FREEZE[PAD_PRETRAINED_CHECKPOINT_SHA256]`: immutable initialization checkpoint and provenance;
- `FREEZE[PAD_INPUT_PIPELINE]`: frame times, decoder, color conversion, face detector/checkpoint, crop expansion, resize, normalization, augmentation, and audio-disabled setting;
- `FREEZE[PAD_TRAINING_RECIPE]`: loss, optimizer, learning-rate schedule, batch construction, epochs, early-stopping rule, seeds, and checkpoint-selection rule; and
- `FREEZE[PAD_CODE_AND_ENVIRONMENT]`: code commit, dependency lock, and container/environment digest.

Study-trained PAD weights are fit anew inside each nested split from the frozen initialization and recipe. The checkpoint selected for an outer fold uses only its eight training islands and inner-fold evidence. A held-out island cannot influence checkpoint choice, early stopping, preprocessing, or calibration.

PAD may ingest only the frozen pixel-derived face tensor. It may not ingest path, filename, island, unit, display, operator, source, prompt, session timestamp, codec metadata, PRNU output, or a proxy for those variables. `PAD` and `PAD+NCC` receive exactly the same outer-fold PAD logit.

## 11. Numeric QC, technical retakes, and missing scores

All acquisition QC is outcome-blind and implemented by `FREEZE[QC_CODE_SHA256]`. A probe original passes acquisition QC only if:

- it is the scheduled serialized unit/module, native 1920×1080, and requested native EIS state is evidenced;
- duration is 11.75–12.25 seconds, measured frame rate is 29.5–30.5 fps, at least 350 frames decode, and each of the nine target times has a decoded frame within 50 ms;
- both lux readings are within 450–550 for `NORMAL` or 4–6 for `LOW`, spatial light nonuniformity is at most 15%, and replay luminance is 135–165 cd/m²;
- the immutable file hash is unique, source/prompt/display lineage matches the schedule, and no corruption, truncation, rotation, or resolution mismatch exists; and
- the frozen detector finds the scheduled face in at least seven of nine target frames, with median box width 25–55% of frame width and median center within 15% of the frame center in each axis.

A failure that can be detected without PAD or NCC scores triggers at most one immediate same-session technical retake. Keep both originals. Select the first passing take in the order `T0`, then `T1`; if neither passes, the scheduled cell is missing. No recollection occurs after leaving the session unless the entire island/session is recollected under a dated, outcome-blind amendment.

For a protocol-valid clip, at least seven of nine finite frame scores are required for the PAD aggregate and independently for the PRNU aggregate; average all available finite scheduled frames when the requirement is met. Fewer than seven makes that feature missing. No clip is removed because its score is small, large, or inconvenient.

The primary prediction table retains one row for every scheduled cell, including acquisition failures. For each outer fold, impute a missing PAD logit with the median cross-fitted PAD logit from its eight training islands and impute a missing Fisher-z NCC with the corresponding training-island median. Do not add a missingness indicator or use a label-, condition-, or test-island-specific value. Both methods receive the identical imputed PAD value. If an entire training feature is nonfinite or constant, the fold fails closed and the confirmatory verdict is `NO PROMOTION`. Report protocol-valid, imputed, and missing counts by island and every condition; complete-case results are sensitivity analyses only.

## 12. Five-by-four nested island evaluation

### 12.1 Outer folds

Use exactly five outer folds, each holding out two complete islands. The pairing is generated before `E`, recorded in `FREEZE[OUTER_FOLD_MAP]`, and never changed. Each island appears in one outer test fold. The remaining eight islands are the outer-training set.

Held-out enrollment flats may create only the two prespecified enrolled templates for each held-out island. They do not fit PAD, feature standardization, imputation, calibration, fusion, regularization, or operating thresholds. Open outer-fold predictions only after a fold-specific freeze artifact records all training hashes, the chosen PAD checkpoint, transformations, coefficients, thresholds, template hashes, and analysis-code SHA.

### 12.2 Four inner folds and cross-fitted logits

Within each outer-training set, use four inner folds, each holding out two of its eight islands according to `FREEZE[INNER_FOLD_MAPS]`. Train PAD on six islands and predict the untouched inner pair. Concatenating the four inner predictions yields one cross-fitted PAD logit for every outer-training clip. No in-sample PAD logit is used to choose calibration, regularization, fusion, or a threshold.

After inner selection, refit the frozen PAD recipe on all eight outer-training islands and produce one logit for each clip in the held-out outer pair. No global refit, recalibration, or threshold adjustment follows concatenation of the five outer test tables.

### 12.3 Calibration and fusion

The attack class is positive. Fit both prespecified ridge-logistic models to the same outer-training cross-fitted rows:

- `PAD`: intercept plus standardized PAD logit (Platt/ridge calibration);
- `PAD+NCC`: intercept plus standardized PAD logit plus standardized mean Fisher-z classic NCC.

Within an outer fold, apply training-only median imputation, then training-only mean/standard-deviation scaling. Use L2 logistic regression with intercept unpenalized, class weights fixed to empirical inverse class frequency, maximum 10,000 iterations, and inverse-penalty grid `C ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10, 100}`. Select `C` by mean inner-island log loss; within `1e-12` choose the smaller `C` (stronger regularization). Solver, software version, tolerance, and seed are recorded in `FREEZE[CALIBRATION_AND_REGULARIZATION]`. Isotonic calibration, nonlinear interactions, metadata, and additional fusion features are not permitted.

For the BPCER gate, derive a separate threshold for each method from the eight-island cross-fitted training predictions: choose the largest score threshold whose empirical APCER is at most 5%; if no finite threshold qualifies, use the fail-closed all-attack boundary. Apply that threshold unchanged to the held-out pair. Ties follow the frozen `score >= threshold` attack rule.

## 13. Confirmatory endpoint, uncertainty, and promotion gate

Concatenate the five untouched outer-fold prediction tables once. The primary endpoint is the pooled outer-OOF ROC AUC gain:

`ΔAUC = AUC(PAD+NCC) − AUC(PAD)`.

Estimate uncertainty with exactly 20,000 paired bootstrap replicates that resample the ten islands with replacement and carry all scheduled rows of a sampled island together. Use `FREEZE[BOOTSTRAP_SEED]` and the percentile two-sided 95% interval. Never bootstrap frames, clips, subjects, or rows as if independent. Also report the ten leave-one-island-out deltas because ten clusters provide limited tail resolution.

Promotion requires every gate:

- pooled outer-OOF `ΔAUC ≥ 0.03`;
- the 95% paired island-bootstrap lower confidence bound for `ΔAUC` is greater than zero;
- `BPCER(PAD+NCC) − BPCER(PAD) ≤ 0.01` at the training-derived 5%-APCER operating points; and
- no preregistered condition has `AUC(PAD+NCC) − AUC(PAD) < -0.03`.

The condition gate is evaluated for `P1` and `P2`, `NORMAL` and `LOW`, `EIS_OFF` and `EIS_ON`, each capture-unit position (`C01`, `C02`), and each replay display using that display's attacks plus its matched bona fide rows. A condition without both labels is reported nonestimable and causes `NO PROMOTION`, not silent omission.

If any gate fails, the verdict is `NO PROMOTION`. Secondary metrics—APCER, BPCER, ACER, EER, TPR at fixed FPR, log loss, Brier score, and calibration slope/intercept—remain descriptive. Report them overall and by island, session, unit, subject, operator, light, stabilization, and display without selecting a favorable subgroup.

## 14. Prospective power report

Before `E`, create and checksum `FREEZE[POWER_REPORT]` from design-only simulation. It must state the one- or two-take choice, assumed PAD AUC, target fusion AUC, PAD–fusion score correlation, class prevalence, island/subject/unit intraclass correlations, condition effects, attrition and missing-score rates, score-distribution generator, randomization seed, code SHA, and software environment. Use at least 10,000 simulated studies and report Monte Carlo uncertainty.

Power is the simulated probability of passing all four promotion gates, not merely obtaining a nominal AUC p-value. The chosen design must have at least 80% estimated power for a true `ΔAUC = 0.03`, with a Monte Carlo 95% half-width no greater than 0.01. If the one-take design fails, choose the predeclared second take or add islands before acquisition. If the resulting design still fails, label the arm feasibility/exploratory before `E`; do not weaken the gate after capture. Increasing within-island clips cannot be presented as replacing independent-island power.

## 15. Required freeze record and audit trail

Before `E`, one signed machine-readable freeze record must instantiate and SHA-256 pin:

- `FREEZE[PROTOCOL_SHA256]`, revision, date/time, registrant, ethics/consent determination, and every amendment;
- `FREEZE[CAPTURE_INVENTORY]`, display/source/operator/room inventories, firmware/apps, calibration certificates, and replacement rule acknowledgment;
- `FREEZE[TAKES_PER_CELL]`, `FREEZE[POWER_REPORT]`, and its simulation code/environment;
- `FREEZE[OUTER_FOLD_MAP]`, `FREEZE[INNER_FOLD_MAPS]`, `FREEZE[RANDOMIZATION_GENERATOR_VERSION]`, `FREEZE[RANDOMIZATION_SEED]`, and `FREEZE[RANDOMIZATION_SCHEDULE_SHA256]`;
- `FREEZE[MANIFEST_SCHEMA]`, `FREEZE[QC_SPEC]`, `FREEZE[QC_CODE_SHA256]`, retake rule, missing-score rule, and capture-station software;
- `FREEZE[PRNU_EXTRACTOR]`, common support, frame sampler, enrollment estimator, and numerical environment;
- `FREEZE[PAD_ARCHITECTURE_AND_SOURCE]`, `FREEZE[PAD_PRETRAINED_CHECKPOINT_SHA256]`, `FREEZE[PAD_INPUT_PIPELINE]`, `FREEZE[PAD_TRAINING_RECIPE]`, and `FREEZE[PAD_CODE_AND_ENVIRONMENT]`;
- `FREEZE[CALIBRATION_AND_REGULARIZATION]`, operating-point implementation, `FREEZE[BOOTSTRAP_SEED]`, metric code, and statistical-report skeleton; and
- encrypted-storage capacity, backup plan, time synchronization, access control, retention/destruction schedule, and release policy.

Before the first island, run a nonstudy phantom rehearsal through capture, hashing, ingest, QC, extraction, nested-split code, and report generation. Permanently exclude rehearsal media from study fitting and evaluation. The rehearsal can reveal implementation faults but cannot supply a favorable scientific threshold.

Before scoring each outer test pair, write a fold freeze artifact containing the eight training-island hashes, selected PAD checkpoint, training-only imputation/scaling values, selected `C`, calibrator/fusion coefficients, thresholds, held-out enrollment-template hashes, and analysis-code SHA. An independent verifier must reconstruct expected versus observed cells, confirm zero island-identifier overlap, recompute every metric from the released prediction table, verify the 20-unit descriptive gallery, and confirm that no post-freeze file entered fitting.

The final report includes every scheduled cell, technical retake, missing or imputed score, exact tie, protocol deviation, failed manipulation check, and adverse subgroup. Media remain encrypted and are released only when consent and governing terms allow it.

## 16. Mandatory falsification and manipulation checks

Report these checks without using them for model selection:

- genuine classic NCC versus the same fingerprint displaced by a fixed, nonwrapping offset on identical support;
- declared-recorder NCC versus wrong-recorder gallery scores, including the paired same-model unit;
- enrollment repeatability from the four reserved native flat-field videos;
- requested EIS state versus measured frame-transform and crop trajectories;
- normal versus low measured lux, exposure metadata, residual noise, and saturation summaries;
- display/source lineage hashes and display-frequency or moiré summaries;
- PAD performance after verifying that all metadata and audio channels are absent; and
- a label-permutation run through the complete nested pipeline.

A failed falsification or manipulation check constrains interpretation even if the numerical gate passes. Fusion is not credited to sensor PRNU if NCC is primarily predictable from codec, path, resolution, class imbalance, prompt, display lineage, or another metadata proxy.
