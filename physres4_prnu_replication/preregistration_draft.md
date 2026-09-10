# PHYSRES-4 frozen PRNU replication preregistration (draft)

Protocol family: `PHYSRES4-PRNU-R1`; locked Arm A ID: `PHYSRES4-PRNUBENCH-R1`  
Analysis seed: `20260814`  
Status: **Arm A is machine-locked by `locked_replication_config.json`; Arm B remains DRAFT and may not be scored until every lock item in Section 16 is complete.**

Outcome-blind implementation amendment: before any complete score cache or result table existed, static code review found that an initial Arm A runner encoded the prose formula below as a filtered global NCC even though `frozen_weights.json` had been fitted to PHYSRES-3's individually normalized radial-band correlations. The incomplete run was interrupted and produced no result artifacts. Section 8 now states the authoritative semantics already fixed by the locked `method_formulas_source` and the frozen fitting script. No weight, condition, cohort, exclusion, endpoint, or decision gate changed. The hashes and chronology are recorded in `outcome_blind_amendment.md`.

## 1. Decision being tested

This is a prospective, device-held-out replication of three and only three PRNU scorers:

1. classic spatial normalized cross-correlation (`NCC`);
2. the PHYSRES-3 discriminative empirical radial cutoff (`EC`); and
3. the PHYSRES-3 discriminative Gaussian radial weighting (`GW`).

The primary claim is narrow: on a gallery of at least 20 previously unseen physical cameras, does `GW` improve device-identification rank-1 accuracy over `NCC` by at least 5 percentage points across a fixed stress-condition macro-average, without materially reducing clean performance? `EC` is a second confirmatory comparison against `NCC`. No winner will be selected after viewing confirmatory results.

PRNU here is evidence about the acquisition sensor. It is **not** evidence of scene liveness, face identity, metadata truth, consent, or cryptographic provenance. A replay filmed through an enrolled camera can carry valid PRNU from that camera.

## 2. Outcome-blind audit of PHYSRES-3

The replication closes the following gaps found in the preceding code audit:

- PHYSRES-3 used two non-equivalent meanings of “Gaussian” and “empirical cutoff.” The CHI experiment used discriminative band-effect weights; the small PRNU-Bench experiment used an estimated forward attenuation followed by regularized inverse weighting. This protocol freezes the **CHI definitions**, because the reported exploratory rank-1 gain came from that implementation. The inverse-filter versions are outside this confirmatory experiment.
- The CHI stressors were deterministic in-memory transformations. They did not test independently captured low light, a real H.264 encode/transcode, or stabilization.
- The CHI uncertainty calculation resampled queries, not physical devices. Repeated queries from one sensor therefore could not establish new-device generalization. PHYSRES-4 uses the physical device as the primary bootstrap cluster.
- Cutoff selection in PHYSRES-3 maximized calibration pair AUC over many correlated query–gallery pairs. PHYSRES-4 selects it by device-grouped development cross-validation and never on confirmatory devices.
- PHYSRES-3 computed descriptive EER thresholds on evaluation scores. PHYSRES-4 fits every threshold on development data only; rank-1, which needs no threshold, is primary.
- The two CHI folds contained one camera model. PHYSRES-4 requires multiple models and same-model hard negatives.
- Geometry can dominate PRNU under crop, scale, and stabilization. PHYSRES-4 applies one shared, predeclared registration result to all three scorers and reports controlled-transform and blind-registration tracks separately.

The audit does **not** authorize changing any method after confirmatory outcomes are revealed.

## 3. Two-arm execution plan

### 3.1 Arm A — bounded existing-data replication that can run now

Arm A is a fixed 20-sensor, full-gallery replication on the official PRNU-Bench evaluation partition. Its authoritative machine-readable lock is `locked_replication_config.json` (`PHYSRES4-PRNUBENCH-R1`; SHA-256 `66a68aaa6761e6b0837d3b657a1ca9f4dedd1def6f0fc5e113e5561314f3cfcc`). It is an economical independent-device check of the three scorers; it is **not** the full real-world acquisition study in Arm B.

Dataset revision: `3cd515c8e989c9f7b1f2c8b8af232a6f341714dd`.

The frozen selection rule is: take the lowest numeric sensor IDs in the official evaluation partition, exclude prior pilot sensors `camera_19` and `camera_21`, and require both views with at least five lexicographically sortable files per view. It yields exactly:

1. `camera_2`
2. `camera_3`
3. `camera_4`
4. `camera_5`
5. `camera_6`
6. `camera_8`
7. `camera_9`
8. `camera_11`
9. `camera_13`
10. `camera_15`
11. `camera_16`
12. `camera_22`
13. `camera_23`
14. `camera_25`
15. `camera_26`
16. `camera_27`
17. `camera_30`
18. `camera_32`
19. `camera_33`
20. `camera_35`

The cohort contains seven Trust Tyro Full HD sensors (`2,3,4,5,6,8,9`) and thirteen Hama C-400 sensors (`11,13,15,16,22,23,25,26,27,30,32,33,35`). Selection uses only official split availability and metadata, never a PRNU score. Overall full-gallery rank-1 is primary; same-model-only rank-1 is secondary.

For each sensor, sort paths lexicographically and select exactly:

- enrollment: the first five PNGs in `view_1`;
- sealed query set: the first four PNGs in `view_2`.

The gallery always contains all 20 enrollment fingerprints, including for every derivative condition. There are 80 sealed source-image queries and 1,600 query–target scores per still condition. A strict tie for the highest score is an attribution failure.

Arm A uses the locked top-left common native canvas of `1920 × 1080`, with no content- or outcome-dependent crop. Enrollment uses the vendored `extract_multiple_aligned` estimator with one process; residual extraction is db4, 4 levels, sigma 5, with 20 radial bands. The verified 180-file manifest is `data/prnu_bench_20/manifest.json` (SHA-256 `9f264387655e9f895195e703e2bba1ce9a06dfa1fae4a4fc9e492a5a7c66f84e`).

`view_1` and `view_2` are distinct dataset views. They must **not** be described as independently timed sessions, 48-hour sessions, separate operators, or independent recaptures unless the dataset documentation establishes those facts. Arm A therefore supports unseen-sensor/distinct-view generalization only.

### 3.2 Arm A parameter freeze and permitted data access

The following actions were frozen before downloading or decoding any of the 180 selected Arm A payloads:

1. Refit the CHI-form `EC` and `GW` formulas in Section 8 using only the already available PHYSRES-3 CHI development cache and `REAL_CAL` rows.
2. Serialize and hash the 20-band weights for exactly `clean`, `jpeg70`, `jpeg30`, `h264_crf23`, `h264_crf35`, `crop80`, and `scale50`.
3. Freeze the PRNU extractor, score code, derivative commands, method order, bootstrap seed, gates, and selected PRNU-Bench path list.
4. Create the timestamped `locked_replication_config.json` containing all hashes and commands.

The selected Arm A pixels, residuals, correlations, and scores are forbidden during fitting. The five `view_1` images may estimate each new sensor's enrollment fingerprint after the lock; this is device enrollment, not global method fitting. No `view_2` image may alter a fingerprint, `m`, `tau`, radial weight, registration setting, threshold, or routing rule.

Condition routing is fixed as follows:

- source PNG → frozen `clean` weights;
- JPEG quality 70 → frozen `jpeg70` weights;
- JPEG quality 30 → frozen `jpeg30` weights;
- H.264 CRF23 → frozen `h264_crf23` weights, copied before testing from the CHI JPEG70 development fit as declared in `frozen_weights.json`;
- H.264 CRF35 → frozen `h264_crf35` weights, copied before testing from the CHI JPEG30 development fit as declared in `frozen_weights.json`;
- centered crop 80% → frozen `crop80` weights fitted on the CHI development crop proxy; and
- scale 50% → frozen `scale50` weights fitted on the CHI development scale proxy.

`NCC` has no learned weights. No Arm A condition is allowed to select whichever PHYSRES-3 weight works best on its test scores.

### 3.3 Arm A file-derived conditions

Each selected `view_2` PNG is retained as the source condition. Derivatives are written to disk, hashed, decoded from the resulting file or stream, and then scored:

| Family | Frozen Arm A levels | Honest interpretation |
|---|---|---|
| Source | original PNG | PRNU-Bench source image; not a new time session |
| JPEG | real 4:2:0 JPEG files at Q70 and Q30, optimize off, non-progressive | actual JPEG codec derivative of the same source pixels |
| Crop | centered 80% of each axis retained, restored with Lanczos | controlled geometric derivative (`crop80`) |
| Scale | 50% downsample then restore with Lanczos | controlled resampling derivative (`scale50`) |
| H.264 | encode each still query as a two-frame yuv420p libx264 MP4 at CRF23 or CRF35, preset medium, GOP1, no B frames; decode the derivative | actual intra-coded H.264 encode/decode path on still content, but **not native camera video or an independent temporal capture** |

The exact encoder binaries, full commands, pixel formats, frame rate, interpolation implementation, and output hashes are placed in the Arm A lock. H.264 must not be simulated by adding noise or blur.

Arm A contains no genuine low-light acquisition and no genuine stabilized capture. Synthetic darkening, blur, affine warp, or a software transform applied after the fact must not be labeled “low light” or “camera stabilization.” Those claims are reserved for Arm B using VISION or a new controlled physical collection with verified acquisition metadata. A post-processing stabilization derivative may be explored but must be named exactly that and cannot satisfy the stabilization gate.

### 3.4 Arm A endpoints, uncertainty, and gate

Arm A's primary stress macro rank-1 gives equal weight to each physical sensor and each of the six locked stress conditions: `jpeg70`, `jpeg30`, `h264_crf23`, `h264_crf35`, `crop80`, and `scale50`. Source PNG is the clean guardrail. The locked Arm A gates are:

1. primary `GW − NCC` stress macro rank-1 is at least `+0.05`;
2. its paired sensor-cluster percentile 95% CI lower endpoint is greater than 0;
3. clean `GW − NCC` rank-1 is at least `−0.01`;
4. no one of the six stress-condition point deltas is below `−0.05`;
5. aligned-minus-shifted coordinate-control CI lower endpoint is greater than 0; and
6. all 20 frozen sensors and four source queries per sensor are valid.

Use 20,000 paired sensor-cluster replicates with seed `20260814`, retaining all four queries and all derivatives for a sampled sensor. `GW − NCC` is primary; `EC − NCC` is the locked secondary confirmatory comparison and is reported with the same percentile 95% interval, without relabeling it as the primary hypothesis. Genuine independent sessions, stabilization, and low light are explicitly `NOT TESTED`. Any Arm A `GO` applies only to this distinct-view, file-derivative setting and cannot substitute for Arm B.

### 3.5 Arm B — prospective physical-capture replication

Arm B is the full multi-model, independently timed, multi-session study for genuine JPEG/H.264 capture, crop, scale, stabilization, and measured low light. Sections 4–17 define Arm B. It begins only after a separate Arm B lock; Arm A outcomes cannot be used to alter Arm B methods or gates without declaring Arm B a new exploratory protocol version.

## 4. Arm B study partitions and minimum sample

### 4.1 Development partition

- At least 8 physical devices from at least 4 camera models.
- These devices may be existing development devices or newly collected development devices, but they may not appear in the confirmatory partition.
- All global score weights, Gaussian parameters, empirical cutoffs, quality-routing rules, thresholds, and fusion parameters are learned here and serialized before confirmatory scoring.
- Development acquisition must use the same protocol and condition families as confirmatory acquisition. A condition absent from development is ineligible for condition-specific fitting; it must use the frozen universal stress weights described in Section 8.5.

### 4.2 Confirmatory partition

- Minimum: 20 physical devices. Target: 24–30.
- Every physical unit must be absent from PHYSRES-1, PHYSRES-2, PHYSRES-3, and the development partition.
- At least 5 camera models, with at least 2 physical units of every included model. Target balance is 4 units per model.
- The confirmatory sample size is fixed before test labels are opened. There is no outcome-based sample-size extension or early stopping.
- Each device contributes one enrollment session and two independent test sessions.

### 4.3 Independent sessions

- `E`: enrollment.
- `T1`: at least 48 hours after `E`.
- `T2`: at least 7 days after `T1`.
- The device is removed and remounted, the camera application is restarted, and scene order is rerandomized for every session.
- `T1` and `T2` use different operators whenever staffing permits. Operator identity is recorded; a same-operator exception is declared before scoring and never decided from image quality or performance.

The physical device—not a file, image, frame, clip, or session—is the population-level experimental unit.

## 5. Arm B acquisition

### 5.1 Common settings

- Still and video pipelines are enrolled separately. A still fingerprint is never silently reused for video.
- Still analysis uses a centered native-pixel `1024 × 1024` canvas. Source files must be at least this large; the baseline canvas is cropped without resampling.
- Video is captured at `1920 × 1080`, 30 fps, H.264/AVC, with a centered `1024 × 1024` analysis canvas. A device that cannot supply this mode is excluded before enrollment and replaced under the fixed replacement rule.
- Default manufacturer processing is retained except that flash, beauty filters, portrait blur, HDR bracketing, and computational night mode are disabled.
- Focus and exposure may run automatically. ISO, exposure time, focal length, codec metadata, software version, and stabilization setting are recorded when available.
- Enrollment and test files preserve original bytes. Every source and derivative receives a SHA-256 digest.

### 5.2 Enrollment session `E`

For each device and each media pipeline:

- still: 40 bright, defocused, approximately uniform images;
- video: 4 bright, defocused, approximately uniform 12-second clips.

Enrollment fingerprints use only `E`. Test frames never update, denoise, select, or otherwise modify a fingerprint. The enrollment acceptance rule is applied before test acquisition: at least 36/40 stills and 3/4 clips must decode and pass the fixed file-integrity checks. One blind reacquisition is allowed. A second failure excludes and replaces the device before confirmatory scoring.

### 5.3 Test sessions `T1` and `T2`

Per device and session:

- 12 bright natural-scene still source captures;
- 6 bright natural-scene 12-second video source clips with stabilization disabled and 6 matched clips with stabilization enabled;
- 12 genuinely low-light still source captures; and
- 6 genuinely low-light 12-second video source clips with stabilization disabled and 6 matched clips with stabilization enabled.

Normal illumination is `500 ± 50 lux`. Low light is `5 ± 1 lux`, measured at the scene plane with a logged meter. An optional `1 ± 0.25 lux` challenge stratum may be collected, but it is secondary unless included in the signed lock file before any scoring.

Scene IDs and capture order are counterbalanced across device model, physical unit, session, and operator. No test query is a pixel-identical reuse of an enrollment scene.

## 6. Arm B frozen condition families

All derivative operations are applied to a source capture once, saved as real files, decoded again, and then analyzed. Multiple derivatives of one source share `base_capture_id` and are never treated as independent samples.

| Family | Locked levels | Media | Role |
|---|---|---|---|
| Clean | native in-camera JPEG; native H.264 | still, video | clean noninferiority |
| JPEG | libjpeg-compatible 4:2:0 re-encode at quality 70 and 30, non-progressive, optimize off | still | stress primary |
| H.264 | native clip transcoded with x264, `yuv420p`, preset `medium`, CRF 23 and 35, GOP 60 | video | stress primary |
| Crop | retain centered 80% and 60% of each axis; resize back to the analysis canvas with Lanczos | still, video | stress primary |
| Scale | downsample to 75% and 50%; resize back with Lanczos | still, video | stress primary |
| Stabilization | matched native video captures with device EIS/OIS disabled and enabled, using a documented toggle; remount/order randomized | video | stress primary, blind-registration track |
| Low light | native files captured at `5 ± 1 lux` | still, video | stress primary |

Before lock, the executable path, version string, full command, and container/environment digest for the JPEG encoder, x264 encoder, resampler, and any secondary software stabilizer are inserted into `protocol_config.json`. Native stabilization records device firmware, application, camera ID, mode, and toggle state. Changing an encoder build, preset, pixel format, filter order, stabilization mode, or algorithm after lock creates a new protocol version.

Genuine H.264, stabilization, and low-light claims require either documented VISION data or the new physical capture specified here. Re-encoding still PNGs, applying synthetic affine warps, darkening pixels, adding noise, or blurring does not create native video, camera stabilization, or genuine low light and is never labeled as such.

An optional “compound severe” condition (genuine low light with native stabilization enabled → scale 50% → H.264 CRF 35) is a secondary challenge result. It is not pooled into the primary stress macro-average.

## 7. Shared PRNU extraction and geometry

### 7.1 Residual and fingerprint

These values are fixed for all methods:

- grayscale conversion: the vendored `prnu.rgb2gray` implementation;
- denoising residual: db4 wavelet, 4 levels, noise sigma 5;
- enrollment fingerprint: first compute `K0 = sum_j(W_j * I_j) / (sum_j(I_j^2) + 1)`, then apply `K = wiener_dft(zero_mean_total(K0))`;

- radial bands: 20 equal-width bands over normalized FFT radius `[0, 1]` with center `r_b = (b + 0.5) / 20`;
- expected probe pattern for target `d`: `X_qd = I_q * K_d`;
- all score calculations use float64 accumulators and `epsilon = 1e-20` only in denominators.

Enrollment uses all accepted files, not a subset chosen for stronger correlations.

### 7.2 Registration

Two tracks are kept separate:

1. **Controlled-transform track (confirmatory for crop/scale and secondary software stabilization):** use only the transform recorded by the derivative pipeline. Apply the inverse transform and score the common non-padded intersection. No PRNU score participates in transform estimation.
2. **Blind-registration track (secondary):** use one fixed candidate transform grid and select the transform with classic, unweighted registration NCC. The selected transform is then reused unchanged for `NCC`, `EC`, and `GW`. Search limits, interpolation, and tie-breaking are frozen in the config.

Native camera stabilization is confined to the blind-registration track unless the acquisition source provides independently recorded transforms. Registration failure is not manually rescued: every method receives the same fixed failure score and the query counts as a rank-1 failure.

## 8. Three frozen scorers

For query `q`, target fingerprint `d`, and radial band `b`, define

- `C_b = sum Re(FFT(W_q) * conj(FFT(X_qd)))` within band `b`;
- `O_b = sum |FFT(W_q)|^2` within band `b`; and
- `P_b = sum |FFT(X_qd)|^2` within band `b`.

Define the individually normalized band feature

`z_b = C_b / sqrt(O_b P_b + epsilon)`.

For a frozen nonnegative radial weight vector `w`, the adaptive score is

`S_adaptive(w) = sum_b(w_b z_b)`.

This is the PHYSRES-3 CHI convention used to fit every vector in `frozen_weights.json`: EC and GW are linear scores over individually normalized radial-band correlations. The expected pattern for these features is raw grayscale intensity times the enrolled fingerprint; it is not separately passed through `zero_mean_total`.

### 8.1 Classic NCC (`NCC`)

`S_NCC` is the separate baseline: direct spatial normalized cross-correlation of globally centered `W_q` and `X_qd` on the common valid support. It is not the sum of 20 bandwise NCCs and does not use the serialized adaptive-weight vectors.

### 8.2 Development effect vector

For each locked condition family `f`, development positive and impostor band-NCC vectors are constructed. Impostors are macro-balanced so that each query device and target device contributes equal total weight; repeated gallery pairs do not receive independent-sample weight.

For band `b`:

`v_b = 0.5 * (Var_pos,b + Var_neg,b) + 1e-8`

`e_b = (Mean_pos,b - Mean_neg,b) / sqrt(v_b)`.

All moments are calculated on development devices only. To avoid circular tuning, hyperparameters use leave-one-physical-device-out grouped cross-validation. A held-out fold may use that device's enrollment fingerprint to score its queries—enrollment is required at deployment—but neither its fingerprint pairs nor queries contribute to the global `e_b`, `v_b`, cutoff, or Gaussian fit used in that fold.

### 8.3 Empirical cutoff (`EC`)

For cutoff `m`,

`w_EC,b(m) = max(e_b, 0) / sqrt(v_b)` for `b < m`, and `0` otherwise.

Candidate cutoffs are the integers `1, …, 20`. Choose `m_f` by highest mean device-macro rank-1 across the grouped development folds. Ties within `1e-12` select the **smallest** cutoff. Refit `e_b` and `v_b` on all development devices using the selected `m_f`, serialize the resulting 20 weights, and never refit on confirmatory devices.

### 8.4 Gaussian weighting (`GW`)

Normalize `t_b = max(e_b, 0) / (max_b max(e_b, 0) + 1e-12)`. Candidate parameters are 500 log-spaced values from `0.01` through `300`, inclusive. For each `tau`, define `g_b(tau) = exp(-tau * r_b^2)` and an intercept `a(tau) = mean_b(t_b - g_b(tau))`. Select

`tau_f = argmin_tau mean_b((t_b - (g_b(tau) + a(tau)))^2)`.

Ties within `1e-15` select the **smallest** `tau`. The final weights are

`w_GW,b = max(e_b, 0) * g_b(tau_f)`.

This reproduces the PHYSRES-3 CHI Gaussian definition. It is a phenomenological radial prior, not an exact physical inverse of JPEG, H.264, resizing, or stabilization.

### 8.5 Condition routing and universal fallback

- Confirmatory replication uses a condition-family label assigned by the acquisition manifest before scoring; it selects the corresponding frozen development weight vector.
- A universal stress vector is also fitted by giving each development family equal weight. It is used whenever a condition was not present in development and is reported as a secondary no-oracle-routing track.
- No visual inspection, EXIF field, codec statistic, test label, or test score may be used to choose among weight vectors after lock.
- `NCC` receives the same valid-support mask and registration as the adaptive methods.

### 8.6 Video score

After discarding the first and last 0.5 seconds, sample 32 frame indices uniformly in presentation-time order. Decode exactly those indices for every method. Compute the frame score, clip to `[-1 + 1e-12, 1 - 1e-12]`, apply Fisher `atanh`, take the median over valid frames, and transform back with `tanh`. If fewer than 24/32 frames decode, assign the common failure score rather than selecting replacement frames.

### 8.7 Parameter-provenance firewall

| Parameter class | May come from development? | May come from a new device's enrollment? | May come from confirmatory queries/outcomes? |
|---|---:|---:|---:|
| extractor code, db4 level 4, sigma 5, 20 bands, canvases, formulas, grids, tie rules, transform search, frame indices, failure rule, bootstrap and gates | frozen before development scoring | no | no |
| `EC` cutoff `m_f`, `e_b`, `v_b`, final 20 weights, universal weights | yes; grouped development only | no | no |
| `GW` `tau_f`, intercept, `e_b`, final 20 weights, universal weights | yes; grouped development only | no | no |
| verification thresholds and score direction | yes; grouped development only | no | no |
| device fingerprint `K_d` and its accepted enrollment-file list | no | yes; session `E` or Arm A `view_1` only | no |
| query residual, intensity, manifest condition route, logged transform, fixed frame indices | no learning | no | deterministic probe processing only; never selected from truth or performance |
| method winner, omitted conditions, exclusions, retuned codecs, alternate weights or thresholds | no | no | prohibited |

All learned artifacts are serialized before confirmatory payload access. “Freeze the training procedure and refit after seeing test data” is not a valid freeze.

## 9. Blinding and lock sequence

The data custodian creates opaque confirmatory query IDs, strips or withholds filenames and metadata that reveal the true physical device, and retains the query-to-device key separately.

The analyst must complete this sequence:

1. Freeze code, dependencies, acquisition manifest schema, method config, and analysis config.
2. Train `EC` and `GW` using development devices only.
3. Serialize per-family weights, `m`, `tau`, universal weights, registration settings, and any verification thresholds.
4. Record SHA-256 hashes for every serialized object, source file, environment lock, and development manifest.
5. Run `protocol_checks.py` and archive its passing JSON report.
6. Score every confirmatory query against the complete anonymized gallery for all three methods.
7. Save and hash the complete score tensor before receiving the query-to-device key.
8. Reveal the key once, compute the preregistered analyses, and publish all conditions and all failures.

No test-driven rerun is allowed. A software crash may be repaired only if the defect and patch are recorded, the patch is independent of labels and outcomes, and all three methods are rerun from scratch under a new code hash.

## 10. Endpoints

### 10.1 Primary endpoint

For each query, rank all physical devices in the complete gallery by score. A strict top-score tie is incorrect. Calculate rank-1 within each physical device × test session × condition level, average levels within each condition family, average the six stress families equally, then average devices equally. This is `stress_macro_rank1`.

The six equally weighted stress families are JPEG, H.264, crop, scale, stabilization, and low light. Still and video sub-results are averaged within a family so a family with more files cannot dominate.

Primary contrasts:

- `Delta_GW = stress_macro_rank1(GW) - stress_macro_rank1(NCC)`;
- `Delta_EC = stress_macro_rank1(EC) - stress_macro_rank1(NCC)`.

### 10.2 Key secondary endpoints

- clean macro rank-1 and its adaptive-minus-NCC contrasts;
- macro mean reciprocal rank;
- same-model-only rank-1, where each true device is ranked only against other units of its model;
- verification ROC AUC, TPR at fixed development FPR 1%, and FPR at fixed development TPR 95%;
- per-family rank-1 contrasts;
- controlled-transform versus blind-registration performance;
- processing-failure rate, with every failure retained in the denominator;
- score calibration using development-fitted thresholds only.

EER and thresholds derived from confirmatory outcomes are descriptive only and cannot satisfy a gate.

## 11. Clustered uncertainty and multiplicity

- Use `20,000` deterministic bootstrap replicates and seed `20260814`.
- Resample physical devices with replacement. Preserve all sessions, base captures, derivatives, gallery scores, and method pairings within each selected device. The identical sampled device indices are used for `NCC`, `EC`, and `GW`.
- The primary point estimate is computed on the original sample, not the bootstrap mean.
- Report paired percentile 95% confidence intervals for every contrast.
- For the two confirmatory adaptive-versus-NCC tests, use the 2.5th percentile as a one-sided 97.5% lower confidence bound for each contrast. This Bonferroni allocation controls family-wise alpha at 0.05.
- A sensitivity analysis uses a nested device → session → base-capture bootstrap. It cannot overturn the primary device-cluster decision.
- Verification pair metrics use a separately labeled two-way cluster bootstrap over query device and gallery target device. They are secondary and cannot replace the rank-1 gate.
- No file-, frame-, derivative-, or query-only bootstrap is reported as evidence of new-device generalization.

## 12. Frozen decision gates

`GW` passes only if **all** of the following hold:

1. `Delta_GW >= +0.05` on stress macro rank-1.
2. The one-sided 97.5% device-cluster lower bound for `Delta_GW` is greater than 0.
3. Clean point loss is no more than 1 percentage point: `clean_rank1(GW) - clean_rank1(NCC) >= -0.01`.
4. The one-sided 95% device-cluster lower bound for the clean contrast is greater than `-0.02`.
5. No stress family has a point contrast below `-0.05` versus `NCC`.
6. On clean positive queries, aligned `GW` scores exceed the mean of the fixed shifted-fingerprint controls with a paired device-cluster 95% lower bound greater than 0.
7. At least 20 valid confirmatory devices and both independent test sessions per device remain after only preregistered, outcome-blind exclusions.

`EC` is evaluated against the identical seven gates with `Delta_EC`. The study decision is reported separately for `GW` and `EC`:

- `GO-GW`, `GO-EC`, both, or neither.

`GW` versus `EC` is a prespecified descriptive contrast. It does not license choosing a new production method unless a later independent study preregisters that direct choice.

## 13. Falsification controls

- Fixed non-wrapping fingerprint displacements on common support: `(37,53)`, `(37,-53)`, `(-37,53)`, `(-37,-53)`, `(73,29)`, `(73,-29)`, `(-73,29)`, and `(-73,-29)` pixels.
- Compare every aligned positive score with the mean score from those eight shifts. Padding or wraparound pixels are excluded.
- Permute enrollment fingerprint identities at the physical-device level 64 times with seed-derived permutations; the true-label score advantage must disappear. This is descriptive falsification, not another optimization target.
- Report missing/failed registration, decode, and extraction counts by method and condition. A method-specific crash is a failure, not a removable outlier.

## 14. Missing data, exclusions, and protocol deviations

Allowed exclusions are limited to:

- device cannot meet the locked resolution/codec requirement, decided before enrollment;
- corrupted or missing original bytes established by decode/hash failure;
- enrollment acceptance failure after the one permitted blind reacquisition; or
- documented hardware loss before both test sessions.

Blur, low PRNU strength, weak correlations, low illumination, compression artifacts, faces, scene content, and poor method performance are not exclusion reasons. Confirmatory query files are never manually cherry-picked. Deviations are listed with opaque IDs before labels are revealed.

If fewer than 20 devices remain, the run is labeled `UNDERPOWERED/INVALID FOR GO`; results may be shown descriptively but no gate can pass.

## 15. PAD + PRNU fusion handoff

Fusion begins only after this PRNU study is locked and its out-of-fold feature generator is frozen.

- Outer folds are connected-component-disjoint across physical camera device, display, subject, and operator. If any entity connects two records, those records remain in one outer fold.
- PRNU features for an outer-test record come from fingerprints and global weights fitted without every outer-test component.
- Fusion scaling, imputation, feature selection, model coefficients, and threshold selection occur only in inner grouped folds.
- Compare identical outer predictions for `PAD` versus `PAD + PRNU`; never compare separately optimized train/test splits.
- PAD primary metrics are ROC AUC and attack TPR at development-fixed BPCER operating points. Use a paired source/connected-component cluster bootstrap.
- PRNU is an auxiliary provenance channel. The fusion claim must not relabel it as liveness.

## 16. Mandatory lock checklist

All boxes must be checked and the resulting document hashed before confirmatory scoring:

- [ ] Development and confirmatory physical-device lists are disjoint and hashed.
- [ ] Confirmatory set contains at least 20 devices, at least 5 models, and at least 2 units/model.
- [ ] `E`, `T1`, and `T2` dates and operator IDs are complete.
- [ ] Codec, resampler, stabilizer, PRNU vendor, and Python environment versions/hashes are filled in.
- [ ] Condition commands and transform-log formats are frozen.
- [ ] `NCC`, `EC`, and `GW` self-tests pass.
- [ ] Development-fitted per-family and universal weight files are serialized and hashed.
- [ ] `m`, `tau`, threshold, score direction, and registration settings are serialized and hashed.
- [ ] Confirmatory query IDs are opaque and the truth key is held by a custodian.
- [ ] Analysis code produces a full score tensor without the truth key.
- [ ] Manifest has no score, prediction, rank, correctness, or post-hoc exclusion fields.
- [ ] `protocol_checks.py` returns `PASS`.
- [ ] Protocol, code commit, environment lock, manifests, and fitted-parameter hashes are timestamped in an immutable lock record.

## 17. Permitted conclusions

- If a method passes all seven gates: “The frozen method improved device attribution by at least the prespecified margin on this multi-device, multi-session stress protocol.”
- If the interval excludes zero but the 5-point margin is missed: “Evidence of a positive effect, but below the prespecified practically important improvement.”
- If the interval includes zero: “No confirmed improvement.”
- If fewer than 20 devices remain or any lock/leakage requirement fails: “Confirmatory claim invalid; descriptive results only.”

No result from this experiment, positive or negative, establishes liveness or authenticates the face/scene depicted in the media.
