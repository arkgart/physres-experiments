# PHYSRES5-ARM-B-10I-R3 execution amendment — draft

Status: **DRAFT; BLOCKED BEFORE `FROZEN_BEFORE_E`; NO STUDY CAPTURE AUTHORIZED**  
Parent protocol: `/Users/rick/Downloads/physres5_prnu_transfer_registration/ten_island_capture_protocol.md`  
Parent SHA-256: `adede40fcfde454b35ef2f4e04013ed8e786c251f201db8b44c4e909793f6795`

This amendment preserves the parent protocol and resolves implementation details
that can be settled without study equipment or participants.  It is not signed,
does not instantiate an inventory, and is not a preregistration.

## A. Freeze-blocking power correction

The R2 power clause is internally inconsistent.  Its promotion event includes
`observed ΔAUC >= 0.03`, while its requested planning truth is exactly
`true ΔAUC = 0.03`.  Under a centered continuous sampling distribution, the
point gate alone passes with probability approximately 0.50; the full event is
a subset and cannot honestly have 80% power.

The recommended R3 rule is:

1. retain the practical promotion gate `observed ΔAUC >= 0.03`;
2. report assurance at the boundary `true ΔAUC = 0.03` without demanding 80%;
3. choose and scientifically justify a planning alternative strictly above the
   boundary (proposed default `true ΔAUC = 0.05`); and
4. require at least 80% power at that alternative using the exact final pipeline,
   including all gates and the 20,000-draw paired island bootstrap.

The proposed `0.05` value and one/two-take decision require registrant sign-off.
The existing score-level diagnostic is not the freeze power report.

## B. Exact score aggregation

- Attack is `y=1`; bona fide is `y=0`.
- At target seconds 2 through 10, aggregate PAD by the arithmetic mean of 7–9
  finite **frame logits**.  Never average probabilities and never apply a logit
  after averaging probabilities.
- Independently, clip each finite NCC to
  `[-1 + 1e-7, 1 - 1e-7]`, apply `atanh`, and average 7–9 Fisher-z values.
- Six or fewer finite scheduled values makes that feature missing.  There is no
  best-frame selection.

## C. Nested fusion and thresholding

For each outer pair, the remaining eight islands supply four fixed inner pairs.
The fusion input is a five-slice long table: each scheduled cell occurs once for
each outer analysis fold because its PAD logit and PAD-model provenance differ
by fold. A single global PAD score per scheduled cell is invalid.

Every PAD row references a model receipt. For an inner
validation pair, the receipt must name exactly the other six outer-training
islands as training data and the pair as prediction data. For an outer test
pair, it must name exactly the other eight islands as training data and the pair
as prediction data. The submitted receipt carries the checkpoint hash and a
canonical digest of the predicted cell IDs and logits; code and environment are
bound separately in the signed freeze record. The local analysis verifies exact
split routing and digest consistency and rejects missing, inconsistent, or
overlapping receipts before fitting fusion. It does **not** establish that an
upstream training job ran or that differently named checkpoints were
independently fit. Before any confirmatory claim, an external immutable
fold-freeze receipt must authenticate those training facts and the frozen
code/environment/checkpoint lineage.

For each method and each candidate `C`, repeat four times:

1. hold out one inner pair;
2. compute medians, population means, and population standard deviations from
   the other six islands only;
3. impute/scale the six-island fit rows;
4. fit the ridge-logistic meta-model on those rows; and
5. apply the same preprocessing and model to the untouched inner pair.

Macro-average unweighted log loss over the eight validation islands.  Select
`C` separately for PAD and PAD+NCC; values tied within `1e-12` select the smaller
`C`.  Concatenate the selected-C meta-out-of-fold predictions and derive the
5%-APCER threshold from those predictions.  Refit the selected meta-model on all
eight cross-fitted base-score rows only for prediction of the outer pair.  Never
derive the threshold from meta-model in-sample predictions.

Class weight is `n/(2*n_c)`.  Because this is a balanced-prior objective, outputs
are called **decision scores**, not calibrated probabilities.  Brier score and
calibration intercept/slope, if reported, are explicitly descriptive under the
balanced training prior.

For finite attack training scores `a`, let `k=floor(0.05*n_attack)`.  The
threshold is the largest unique observed attack score `u` for which
`count(a < u) <= k`.  Classify as attack iff `score >= threshold`.  A missing
attack class, nonfinite/constant required training feature, or model convergence
failure fails the fold closed and forces `NO_PROMOTION`.

## D. Exact condition family

The adverse-condition gate contains exactly ten marginal slices:

- `P1`, `P2`;
- `NORMAL`, `LOW`;
- `EIS_OFF`, `EIS_ON`;
- `C01`, `C02`; and
- `DP01`, `DP02`.

A display slice contains that display's replay attacks and their cell-matched
bona fide rows; it excludes the other display's attacks.  The first eight slices
retain both attack-display levels.  Scores are fixed outer-OOF scores; no slice
is refit or recalibrated.  A slice lacking either label is nonestimable and
forces `NO_PROMOTION`.

## E. Numerical conventions

- Standardization uses population standard deviation (`ddof=0`).
- AUC is the Mann–Whitney statistic with exact ties worth 0.5.
- Overall BPCER is micro-pooled over outer rows using each row's fold threshold.
- Equality passes the `ΔAUC >= 0.03`, `ΔBPCER <= 0.01`, and condition
  `ΔAUC >= -0.03` gates.  A bootstrap lower bound equal to zero fails.
- Final bootstrap uses NumPy `Generator(PCG64)`, exactly 20,000 paired draws,
  ten island IDs sampled with replacement, literal multiplicity weights, and
  NumPy percentile quantiles with `method="linear"` at 2.5 and 97.5 percent.
- Duplicate-island bootstrap draws are retained, including draws with few unique
  islands.  Both methods use identical draws.
- Logistic solver, library version, tolerance, objective normalization, seeds,
  and convergence checks remain fields in the signed freeze record.

## F. Scheduled cells and attempts

`scheduled_cell_id` excludes the technical-attempt suffix.  `attempt_id` appends
`T0` or `T1`.  A retake never creates another analytic row.  The primary table
selects the first outcome-blind passing attempt in `T0,T1` order and retains a
missing scheduled row if neither passes.

The confirmatory score routine also receives a checksum-bound schedule contract.
It must match exactly 2,400 or 4,800 unique scheduled IDs and status
`FROZEN_BEFORE_E`; the separate readiness audit validates the file's full
factorial/balance semantics and its inclusion in the signed freeze record. A
draft/synthetic contract can exercise software but can never emit a positive
attribution-aware confirmatory verdict. The score routine's hash comparison
alone does not authenticate the registrant's signature.

For bona fide originals, `parent_source_sha256` is null and
`matched_source_sha256` is mandatory.  For replay originals, both fields equal
the physically played session-specific source hash.

## G. Evidence and falsification consequences

- UI/API evidence of the requested native EIS state is acquisition QC.  Missing
  evidence triggers the single permitted immediate retake.  Measured trajectory
  and crop behavior is a manipulation check and cannot relabel a clip.
- The fixed PRNU displacement falsification uses a nonwrapping translation of
  `(dy=17, dx=23)` pixels on identical intersecting support.
- Metadata and audio columns are rejected by a predictor allowlist; only the
  frozen face tensor enters PAD and only PAD logit/NCC enter the meta-model.
- The label permutation is frozen and performed within
  `island × session × light × EIS × unit` while preserving the 1:2 class ratio.

Final verdicts are separated:

- `PREDICTIVE_PROMOTION_AND_SENSOR_ATTRIBUTION_SUPPORTED`: numerical gates pass
  and all required PRNU attribution/manipulation checks pass;
- `NUMERIC_PASS_ATTRIBUTION_FAILED`: numerical gates pass but at least one
  attribution check fails; no causal PRNU claim is made; or
- `NO_PROMOTION`: any numerical gate, estimability requirement, fold, integrity
  check, or required artifact fails.

## H. Items that still require human/institutional instantiation

Before freeze, fill and verify ethics/consent authority; the 20 serialized camera
units and native EIS controls; 20 displays; 10 source units; 50 participant IDs;
20 exclusive operators; ten isolated rooms/accounts/media stores; lux meters and
calibration certificates; capture/display geometry and playback framing; PAD
architecture/checkpoint/license/training recipe; encrypted storage and access;
retention/withdrawal policy; the planning alternative; takes per cell; allowable
imputation ceiling; and whether an outer APCER noninferiority gate is added.

No `E`, `P1`, or `P2` outcome-bearing media may be acquired until these values,
the exact power report, schedules, code/environment, rehearsal, and all hashes
are signed in a record whose status is `FROZEN_BEFORE_E`.
