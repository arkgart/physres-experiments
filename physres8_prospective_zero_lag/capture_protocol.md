# PHYSRES8 prospective registered zero-lag PRNU protocol

Protocol: `PHYSRES8-PROSPECTIVE-R1`  
Registration/scorer: `PHYSRES8-REGISTRATION-R1`  
State of this document: software-ready draft; **not yet a signed freeze and not an experimental result**

## Question and claim boundary

The confirmatory question is whether one Session-A still-image PRNU enrollment can identify the same physical camera in Session-B native video using a visible-target still→video transform and exactly zero displacement. The physical replay arm asks whether this recorder-continuity score adds evidence to a separately frozen face PAD model.

A positive result would support cross-session recorder provenance for the enrolled devices, tested codecs, lighting, stabilization states, and physical display attacks. It would not prove face identity, general liveness, cryptographic provenance, resistance to an enrolled camera recording its own display, or performance on arbitrary unseen cameras and transformations.

This design directly addresses two known obstacles: still and video pipelines can use different crops/resolutions, and native stabilization can move video relative to a static sensor fingerprint. The VISION dataset paper documents native/social media images and videos from the same devices and highlights the difficulty introduced by real processing pipelines ([VISION paper](https://link.springer.com/article/10.1186/s13635-017-0067-2)). Prior multi-format work specifically reports that still/video resolution and crop misalignment can defeat ordinary camera attribution ([multi-format camera-identification paper](https://www.sciencedirect.com/science/article/abs/pii/S0167865520303998)). Stabilization therefore remains a declared stress condition, not a reason to align each probe after looking at PRNU ([block-based PRNU study](https://www.sciencedirect.com/science/article/pii/S2666281725000125)).

## Physical cohorts and independent units

| Cohort | Cameras | Same-model pairs | Analysis use |
|---|---:|---:|---|
| Development | 10 | 5 | Tune only the declared extractor/QC/registration constants, set the failure floor, fit PAD calibration/fusion, then freeze |
| Sealed test | 20 new units | 10 | One-time confirmatory scoring with frozen code and coefficients |

- Every pair contains two genuinely distinct physical cameras of exactly the same model.
- Five sealed pairs use model families represented in development but new physical units. Five use model families absent from development.
- Each pair has three pair-exclusive adult subjects, two pair-exclusive operators, two pair-exclusive rooms/lighting profiles, one physical LCD display, and one physical OLED display.
- No camera, display, subject, operator, source clip, or raw storage tree crosses pairs or the development/test boundary.
- The inferential unit is the same-model physical pair: 5 development units and 10 sealed units. Files, frames, faces, and display repetitions are repeated measurements, not independent samples.
- A replacement camera receives a new ID and restarts both sessions for the whole pair.

Inventory identifiers use `HMAC-SHA256(secret_project_key, normalized manufacturer + serial)`. Raw serials and the HMAC key must not be stored in this experiment directory. Photograph and retain the serial/module evidence in the controlled study record.

## Ethics and privacy gate

Before any face capture, obtain an approved adult consent record for every subject and operator. Keep the consent mapping outside this analysis directory. Do not capture minors, bystanders, private screens, audio, location data, or account notifications. Disable audio at acquisition when possible; otherwise strip it only in checksum-linked descendants while retaining the sealed native original under controlled access. If local review or institutional approval is required, it must be complete before capture.

## Sessions

Sessions A and B for a camera are 168–336 hours apart. Before both sessions, record firmware, OS, app version, camera-facing/lens ID, time synchronization, and ambient light. Power-cycle the camera before capture. Between sessions, remove/remount it, change operator, room, and lighting profile, then verify the same physical unit and camera module.

### Session A: enrollment and frozen registration

For each camera, acquire in the exact order in `templates/capture_plan.csv`:

1. Fifty native bright, defocused flat-field still JPEGs. Frozen QC retains the first 40 passing images; it never chooses images by PRNU score.
2. Twenty native natural-scene stills for a prespecified secondary operational-enrollment arm.
3. For `EIS_OFF`, three no-movement calibration replicates. Each replicate is one native still of the supplied four-color target followed immediately by one 6-second native chart video.
4. Repeat the three calibration replicates for `EIS_ON`.

Print `assets/PHYSRES8_four_color_registration_target.svg` at 100% on matte A4/A3 stock. The chart should fill roughly 60–75% of both fields of view. Mount camera and chart rigidly; do not move either while switching still/video mode. Lock orientation, focus, exposure, and zoom where the native app permits. Calibration media never enter enrollment or PAD.

The three Session-A replicate transforms are combined by the component-wise median of log scale, angle, and translations. All three must pass. Frozen gates are:

- all four color components detected in the required quadrants;
- orientation-preserving similarity transform only;
- scale `0.10–1.25` and absolute rotation at most `3°`;
- aggregate fiducial RMS at most `3 px`;
- replicate relative-scale MAD at most `0.003`, angle MAD at most `0.08°`, and either translation MAD at most `1.5 px`;
- at least 95% valid overlap of the fixed central `320×320` video ROI before the frozen 16-pixel border is removed.

No PRNU residual, class label, probe, NCC, PCE, face, device-model predictor, or outcome may enter transform estimation. No RANSAC removal, transform family upgrade, query-specific refit, or favorable replicate selection is allowed.

### Session B: sealed probes

Acquire the Session-B drift target first but do not use it to update the primary transform. It is opened only after the primary score file is hashed.

For each source camera:

`3 subjects × 2 light levels × 2 stabilization states = 12 live clips`

The light targets are `500±50 lux` and `5±1 lux`. Each clip is 12 seconds, native `1920×1080` H.264 at nominal 30 fps, with the frozen head/pan motion script and front-primary camera. The normal-light, EIS-off, native representation is primary.

For each live source, the same-model mate records it once from the pair's LCD and once from its OLED at `150±15 cd/m²`:

`12 sources × 2 displays = 24 replay clips per claimed source camera`

Thus every camera records 12 live clips and 24 mate-source replay clips; every pair yields 72 native probe clips. Development has 360 and sealed test has 720 probe clips. Across enrollment, calibration, drift audit, and probes, the deterministic plan contains 1,300 development files and 2,600 sealed files.

Do not overwrite an original. Compute SHA-256 immediately, probe container/codec/dimensions/fps/frame count/duration from bytes, and populate `templates/captures.csv`. Crop/scale/transcode descendants belong in a separate artifact manifest and retain parent hashes.

## Frozen PRNU score

For each target device and EIS mode:

1. Estimate its transform from its three Session-A visible-target still/video pairs only.
2. Estimate the primary fingerprint from the first 40 flat-field stills passing development-frozen acquisition-integrity QC.
3. Warp that gallery fingerprint once into native video coordinates. Persist and hash it. The exact same gallery array and transform are used for every Session-B genuine and impostor probe for that target.
4. Decode the 16 fixed native-video times `2.0, 2.5, …, 9.5 s`. No best-frame rule is permitted.
5. Extract the fixed PRNU residual at each time, use the identical finite central ROI, remove the 16-pixel border, calculate mean-centered NCC only at offset `(0,0)`, Fisher-transform the 16 NCCs, average, and inverse-transform for reporting.

The primary score is higher for the same physical recorder. The code may evaluate exactly one primary coordinate. It may not search shifts, scales, rotations, crops, frames, optical flow, phase correlation, PCE peaks, or device-specific thresholds.

Frozen controls:

1. Unregistered central-crop zero-lag NCC with the same scorer.
2. Registered gallery shifted non-wrapping by exactly `(y=+73, x=+101)` on identical support.
3. The same-model mate gallery.
4. A deterministic different-model gallery.
5. Classic PCE as secondary only; never as registration.
6. Session-B recalibration only after primary scores are hashed, labeled drift sensitivity.
7. Central-80%, 50%-scale, and crop-then-scale descendants as processing stresses, not new independent observations.

Registration failures stay in the denominator. Development fixes one label-independent floor value before the sealed phase; that value is recorded in the signed freeze. Complete-case results are secondary.

## PAD and fusion

PAD sees decoded RGB face crops only. Filenames, device IDs/models, codec, resolution, display, operator, subject, time, EXIF, and PRNU registration diagnostics are prohibited predictors.

Use pair-held-out development predictions to fit calibration and the PAD+PRNU coefficient. Freeze the PAD model, PRNU transform/scorer, normalization, intercept, coefficient, and decision threshold before sealed capture. Apply them once to all sealed pairs. Report PAD alone and the identical PAD score plus PRNU; do not select which PAD representation or PRNU arm to fuse based on sealed results.

## Confirmatory endpoint and inference

For target device `d`, subject `s`, and the primary normal-light/EIS-off/native condition:

`margin(d,s) = registered_NCC(live d,s) − mean(registered_NCC(replay on LCD), registered_NCC(replay on OLED))`

Average the three subjects within camera, the two cameras within same-model pair, then the ten sealed pairs.

Report:

- mean pair-level live-minus-replay margin;
- registered zero-lag ROC AUC over the 180 primary sealed trials;
- registered-minus-unregistered ΔAUC;
- registered-minus-shift margin and ΔAUC;
- all 10 leave-one-pair-out results;
- low-light, EIS-on, display, seen-model, and unseen-model strata without promotion of a favorable subset.

Use exactly 20,000 deterministic PCG64 bootstrap draws of the ten sealed pairs, carrying every repeated observation and multiplicity. Use all `2^10 = 1,024` exact pair-level sign assignments for the margin tests. Never bootstrap frames or clips.

The PRNU scorer is promoted only if every condition holds:

- registered AUC is at least `0.80`;
- its pair-bootstrap 95% lower bound exceeds `0.50`;
- the pair-margin lower bound exceeds `0`;
- registered-minus-shift AUC and margin lower bounds exceed `0`.

A registration-improvement claim additionally requires registered-minus-unregistered `ΔAUC ≥ 0.03` and its 95% lower bound above `0`.

## Freeze and one-time opening

1. Populate physical inventory and complete all 10 development devices.
2. Run the validator; resolve every hard failure. Tune only declared constants using development pairs.
3. Record the failure floor, PAD/fusion coefficients, package/environment hashes, development manifest hash, timestamp, and operator signature in `freeze_record.json`.
4. Capture the 20 sealed devices only after `freeze_utc`.
5. Hash the sealed manifest and raw archive before opening the private trial key or Session-B calibration.
6. Run the frozen scorer once, hash `scores.csv`, then join the key and run `analyze_results.py`.
7. Report every planned sealed pair, registration failure, protocol deviation, and missing file.

With a completed physical manifest, `physical_scorer.py --split dev` prepares the Session-A galleries and scores all development trials. After the signed freeze, the identical command with `--split sealed_test --failure-floor <frozen value>` produces the sealed score file. The physical scorer hashes every input, gallery, residual sequence, and code snapshot and caches probes by physical capture ID.

Until step 4 supplies new physical media, the only valid package status is `SOFTWARE_READY_AWAITING_PHYSICAL_CAPTURE`.
