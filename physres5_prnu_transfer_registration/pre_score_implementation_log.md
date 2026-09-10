# PHYSRES5 pre-score implementation log

Recorded at `2026-08-20T05:35:30Z`, before any PHYSRES5 development residual,
fingerprint, band feature, gallery score, rank, fitted weight, or registration
metric was computed, and before any sealed-test pixel was downloaded.

## Chronology and scope

- The scientific protocol and device/file selection were locked on 2026-08-17.
  The results-aware status and the earlier PHYSRES4 outcomes were already
  disclosed in that protocol.
- Exact DEV20 and TEST20 repository manifests were resolved before development
  scoring. DEV20 pixels were downloaded and checksum/geometry validated, but
  the experiment runner was still being completed. No outcome-bearing image
  features or scores were inspected during implementation.
- TEST20 remains pixel-sealed: its directory contains its manifest and zero PNG
  payloads. The test downloader refuses to open it until development choices
  are serialized and then records an immutable hash anchor before the first
  test byte is written.
- Runner completion implemented only the already-declared OOF selection,
  classic-NCC-primary shared registration, physical-device bootstrap, decision
  gates, exact-tie convention, chronology checks, artifact hashes, and CLI.
  It did not change cohorts, conditions, candidates, factor grids, endpoints,
  thresholds, gates, or their tie order.

## Pre-score verification

- Python compilation: PASS.
- Deterministic unit/smoke test: PASS, including vectorized versus direct
  centered NCC, conservative exact ties, device bootstrap, fingerprint identity,
  weight shapes, and real JPEG/libx264 round trips.
- Synthetic 80-query/20-device integration test: PASS for five-fold OOF weight
  fitting, complete 20-target galleries, candidate selection, registration
  factor selection, and 20,000-draw paired device bootstrap.
- Independent code audit verdict: GO for development extraction.
- DEV20 verification receipt: 180/180 files; 541,236,267 bytes.
- TEST20 pixel count: 0.

## Pre-score hashes

- `experiment.py`: `08691d754a4eda575ec140f58069b8a5b1588c1b1e74dbc306e2097f77944d29`
- `locked_config.json`: `c02b41a66cf5b26edc27f4f469792cda7a3361268c86cde972e23490e89aaa0d`
- `protocol.md`: `f0e67f6973907172bdb208c3979b33ba629a9c4fa1fc95ac62e336b946964da8`
- DEV20 manifest: `7b6b08fc099b16df03c0a6984ccad4057a07098a9c77aee8078324f188431fdf`
- TEST20 manifest: `8a3fe4197620fb420f9f89787df4965e6f1b4ba03391103df6d5a06a84aa656a`
- DEV20 download receipt: `64d21bc6591d51fcf36b86c6729c43ed8210048101160d80632e49566dbebf56`

This log is itself checksum-pinned in the development freeze. The experiment
script must not be edited after development feature extraction begins; its hash
is part of both feature-cache signatures and the frozen-choice artifact.
