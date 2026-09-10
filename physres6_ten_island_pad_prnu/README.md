# Ten-island PAD + PRNU execution package

Current status: **blocked before `FROZEN_BEFORE_E`; no study clips are present or analyzed in this package**.

This package turns the R2 protocol into auditable draft schedules, fail-closed
readiness/QC checks, leakage-safe nested score fusion, a power-consistency
diagnostic, and a synthetic software acceptance test. Synthetic output is never
physical evidence and can never receive a positive attribution-aware
confirmatory verdict.

## Main outputs

- `protocol_R3_execution_amendment.md` — draft corrections and exact numerical rules.
- `freeze_record.template.json` — deliberately incomplete, fail-closed freeze record.
- `inventory.template.json` — IDs for 10 islands, 20 cameras, 20 displays, 10 source units, 50 subjects, and 20 operators; no facts are invented.
- `artifacts/draft_design_1take/` — audited 2,400-cell draft schedule.
- `artifacts/draft_design_2take/` — audited 4,800-cell draft schedule.
- `artifacts/power_consistency_diagnostic.json` — 10,000-study R2 contradiction diagnostic; not a freeze power report.
- `artifacts/synthetic_dry_run/` — artificial five-fold score table and exact 20,000-island-bootstrap acceptance output.
- `artifacts/independent_package_verification.json` — independent schedule/integrity checks and recomputation of emitted synthetic metrics/bootstrap limits without importing the production analysis modules.
- `/Users/rick/Downloads/PHYSRES6_ten_island_PAD_PRNU_execution_readiness.ipynb` — executed report notebook.

## Reproduce the nonphysical checks

From this directory:

```bash
PYTHONPATH=. python3 -m pytest -q
python3 design.py --seed 20260821 --takes-per-cell 1 --output-dir artifacts/draft_design_1take
python3 design.py --seed 20260821 --takes-per-cell 2 --output-dir artifacts/draft_design_2take
python3 power_simulation.py --studies 10000
python3 synthetic_dry_run.py --bootstraps 20000
python3 verify_package.py
```

The power and exact-bootstrap commands take longer than the unit tests.

## Physical handoff gate

`python3 readiness.py <candidate-freeze-record.json>` is a local **precheck
only**. It deliberately returns `ready_for_E: false` even if every local
hash/content check passes because it cannot authenticate a human or
institutional signature or establish the meaning of arbitrary approval files.

Do not collect `E`, `P1`, or `P2` study media until the local precheck has no
ordinary artifact blockers, a trusted external process has authenticated and
approved the freeze, and all of the following exist:

1. institutional ethics/biometric consent and retention approval;
2. verified serialized inventory and calibrated-meter certificates;
3. approved R3 power alternative and an exact freeze-eligible power report;
4. frozen PAD/checkpoint/face detector, PRNU extractor, QC, environments, and
   encrypted storage/access plan;
5. a passed nonstudy phantom rehearsal and exclusion manifest;
6. a checksum-pinned 2,400- or 4,800-cell schedule; and
7. a signed record whose status is exactly `FROZEN_BEFORE_E`.

The local PAD provenance receipts enforce split shape, checkpoint-hash syntax,
and exact prediction-table digests. They do not prove that upstream training
actually ran or that differently named checkpoints were independently fit; the
confirmatory handoff therefore also requires externally authenticated,
immutable fold-training receipts.

After freeze, collect enrollment `E`; wait at least 48 hours before `P1`; wait
at least seven full days after `P1` before `P2`; and write each fold receipt
before opening its two held-out islands.
