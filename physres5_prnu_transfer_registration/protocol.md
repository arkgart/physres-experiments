# PHYSRES5 PRNU weight-transfer and shared-registration protocol

This is a results-aware follow-on to PHYSRES4. The earlier 20-device result is known and motivated the questions, so it is not reused as fresh confirmation. The new evaluation cohort is a previously undownloaded set of 20 official-test Hama C-400 devices. Their pixels stay sealed until development choices are frozen.

## Questions

1. Was the failed spectral-weight transfer largely caused by a pipeline/domain mismatch? The old weights came from a manual 512×512 Nikon D90 path and used JPEG proxies for H.264; the development arm here uses the exact five-image `extract_multiple_aligned` webcam estimator, 1920×1080 canvas, and real condition transforms used at test.
2. Does one condition-level geometric operator, applied identically to all gallery fingerprints, repair the synthetic crop/scale failures while classic centered spatial NCC remains primary?
3. Can the official VISION native/YouTube/WhatsApp arm run without inventing payload provenance or silently substituting simulated platform compression?

## Cohorts and sequence

- DEV20: the 20 lowest numeric official non-test Hama C-400 webcams listed in `locked_config.json`.
- TEST20: the 20 lowest numeric still-unused official-test Hama C-400 webcams, excluding every prior PHYSRES4 and pilot device.
- Per device: the first five lexicographic existing `view_1` PNGs estimate enrollment PRNU; the first four `view_2` PNGs are queries.
- Phase order is enforced: lock protocol → resolve both repository manifests → download/score DEV20 → serialize development choices → download/score TEST20 once.

The claim is Hama-to-Hama, distinct-view transfer. It is not a dated multi-session result and says nothing fresh about Trust Tyro devices.

## Weight-transfer diagnosis

Classic globally centered spatial NCC is the locked primary baseline. Radial methods use 20 individually normalized band-NCC features.

- Legacy CHI empirical/Gaussian weights are negative controls for the known pipeline mismatch.
- `uniform_band_sum` isolates the effect of replacing global NCC with a sum of individually normalized bands.
- `webcam_empirical_cutoff` and `webcam_gaussian` reuse the earlier formulas but are fitted under the exact DEV20 extractor/resolution/codec pipeline.

Five outer development folds contain four physical devices each. A fold's weights see only training-device queries crossed with training-device fingerprints. Held-out queries are ranked against the full 20-device gallery. The candidate selected from OOF development metrics is then refitted on all DEV20 and frozen. All candidates remain in the test report; selection does not displace NCC as primary.

## Shared crop/scale operator

The evidence residual and intensity remain untouched. Each enrolled fingerprint is mapped to query coordinates with the same floating-point Pillow Lanczos operator for every target.

- Crop candidates are retained center fractions 0.70, 0.75, 0.80, 0.85, 0.90, and 1.00. The known manipulation is 0.80.
- Scale candidates apply a matched downsample/restore operator at 0.35, 0.50, 0.65, 0.80, and 1.00. Because downsampling is non-invertible and net geometry is identity, this is called matched forward filtering, not inversion.
- Raw and transformed scores use the identical central support after a fixed 64-pixel border guard.
- One factor per condition is selected on DEV20 by device-macro rank-1, then MRR, then closeness to identity, then numerical order. It is applied unchanged to all TEST20 queries and targets.

Primary crop evidence is paired device-bootstrap change in rank-1 for frozen registered NCC minus raw same-support NCC. The scale arm is a separate matched-operator decision. Exact metadata factors and predeclared wrong factors are manipulation checks, not alternate test-selected winners.

## VISION and physical-capture boundary

VISION D01–D20 is predeclared as five flat references, four natural checks, and one matched indoor-panrot native/YouTube/WhatsApp triplet per device. A live preflight must record server headers and media-use terms, cap download at 8 GiB, and checksum every payload. If the official host is unavailable or terms are unclear, the arm is marked blocked and no simulated platform result is substituted.

VISION can address genuine H.264/platform derivatives and stabilization strata. It cannot supply controlled lux, dated enrollment/probe sessions, physical display IDs, subject/operator separation, or nested PAD fusion. Those require the prospective ten-island acquisition sheet included in the final notebook.

