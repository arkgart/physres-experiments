# PHYSRES4 Arm A outcome-blind implementation amendment

Amendment time: `2026-08-13T18:29:19-04:00`  
Protocol: `PHYSRES4-PRNUBENCH-R1`  
Disposition: **scoring-semantics corrections were completed before any score artifact existed; a later one-line report-assembly fix was made after a complete extraction but before any numeric outcome or decision was inspected**

## What happened

Two incomplete executions were stopped during progress-only logging. The first exposed that the preregistered coordinate falsification needed identical, non-wrapping common support rather than circular array wrapping. The second was stopped when an outcome-blind static review found that the runner applied the already frozen EC/GW vectors as a weighted global NCC, whereas those vectors had been fitted in PHYSRES3 to individually normalized radial-band correlations. The second review also found that the primary macro and harm guardrail had been collapsed over four named families rather than the six locked stress conditions.

Those first two incomplete executions printed only enrollment/query progress and file paths. Neither created `feature_cache.npz` nor any score, metric, bootstrap, plot, or decision artifact. No adaptive outcome was calculated or inspected before the scoring corrections.

The first complete corrected extraction then processed all 80 queries and wrote its cache and CSV tables, but final summary assembly stopped at `query_metrics.query.nunique()`: pandas resolved `.query` as its dataframe method rather than the column named `query`. No `summary.json` or verdict existed, and no numeric score, rank, metric, interval, gate, or decision value was opened. The entire partial directory was moved intact to `artifacts/invalid_partial_no_summary_20260813T1846`. The sole runner correction was to use the unambiguous column access `query_metrics["query"].nunique()`. Because the runner hash is part of the cache signature, the fixed runner must execute extraction again from a clean result directory rather than reuse the quarantined cache.

## Corrections

The corrected runner:

1. keeps classic NCC as direct, globally centered spatial correlation;
2. applies EC and GW as the dot product of each frozen vector with 20 individually normalized radial-band NCC features, matching `freeze_weights.py` and the locked `method_formulas_source`;
3. uses raw grayscale intensity times the enrolled fingerprint for those expected patterns, matching the frozen fitting feature;
4. compares aligned and displaced fingerprints on identical non-padded, non-wrapping support, using scorer-specific semantics;
5. weights each sensor and each of the six stress conditions equally in the primary endpoint;
6. applies the harm guardrail separately to all six stress conditions;
7. uses a target-ID-independent conservative tie rank, aligns bootstrap pivots explicitly by sensor, enforces 20,000 locked replicates, and fails closed on incomplete or nonfinite score tensors; and
8. hashes codec derivatives, decoded pixels, software, the feature cache, and every result table.

No frozen weight, cohort, source file, transform level, method role, endpoint, bootstrap seed, exclusion rule, success margin, or decision gate changed.

## Hash chronology

| Item | SHA-256 |
|---|---|
| Locked config, unchanged | `66a68aaa6761e6b0837d3b657a1ca9f4dedd1def6f0fc5e113e5561314f3cfcc` |
| Input manifest, unchanged | `9f264387655e9f895195e703e2bba1ce9a06dfa1fae4a4fc9e492a5a7c66f84e` |
| Frozen weights, unchanged | `f86e0d592445bc1151bdaba2628c15861b76ed25b7fc6651e70ee2c3bdd45199` |
| Last recorded invalid pre-correction runner | `777e00928422e9384abf11343698968c45f5730fb64b66f5d10501d270703781` |
| Corrected runner approved for the complete run | `a0d88a918497fd2955a2b2a43e38e9075b0f53192de9e63a37891cae8c363e0f` |
| One-line report-assembly fix approved for the clean rerun | `cc15b02ce212b2504de028b65810c6e72de476b3cfba8aec2f2cbaaa6d376777` |
| Original prose draft | `0c3b2803fbe2085c7673744b5aa0f1000e155bf9b9626923651d5ef7371eaba7` |
| Prose draft with scorer erratum | `3e06823c684a9e7721000767666d7e01e086a700a2dda78f2cf9402461a71d41` |
| Outcome-blind protocol checker | `0483aaad726037bdcf481e624b4dffef85fe6e6a894063a3312cfbfe06eb899f` |

The corrected runner passed Python compilation and its scorer/tie/common-support self-tests. The protocol checker then returned `PASS`, with 180/180 payloads verified and zero findings. The clean complete rerun may begin only from the final one-line-fix runner hash `cc15b02ce212b2504de028b65810c6e72de476b3cfba8aec2f2cbaaa6d376777`.
