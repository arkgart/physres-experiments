#!/usr/bin/env python3
"""Build the immutable-results notebook for the ten-island execution package."""

from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
OUTPUT = Path("/Users/rick/Downloads/PHYSRES6_ten_island_PAD_PRNU_execution_readiness.ipynb")


def md(source: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def code(source: str):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


cells = [
    md(
        """
        # Ten-island PAD + PRNU experiment

        ## Execution readiness, power audit, and software acceptance

        **Outcome first:** no physical study media were supplied or analyzed,
        and the 2,400/4,800-clip experiment is **not authorized to start** from
        this notebook. The
        acquisition protocol remains a template because ethics/consent,
        serialized inventory, PAD/checkpoint choices, a phantom rehearsal, and
        a consistent power clause are not frozen.

        This executed notebook reports four real preparation results:

        1. an internal contradiction was found in the R2 power requirement;
        2. deterministic one- and two-take schedules were generated and audited;
        3. the five-by-four score-fusion software passed a labeled synthetic
           acceptance run; and
        4. an independent verifier checked draft artifact integrity and
           recomputed reported synthetic metrics and bootstrap limits from the
           emitted out-of-fold table.

        **Synthetic scores below are a software fixture, not participant,
        camera, replay, PAD, PRNU, or performance evidence.**
        """
    ),
    code(
        """
        from pathlib import Path
        import json, hashlib
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display, Markdown

        get_ipython().run_line_magic('matplotlib', 'inline')

        ROOT = Path('/Users/rick/Downloads/physres6_ten_island_pad_prnu')
        assert ROOT.is_dir()

        def load_json(path):
            return json.loads(Path(path).read_text(encoding='utf-8'))

        def sha256_file(path):
            digest = hashlib.sha256()
            with Path(path).open('rb') as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b''):
                    digest.update(chunk)
            return digest.hexdigest()

        power = load_json(ROOT / 'artifacts/power_consistency_diagnostic.json')
        one = load_json(ROOT / 'artifacts/draft_design_1take/draft_design_audit.json')
        two = load_json(ROOT / 'artifacts/draft_design_2take/draft_design_audit.json')
        synthetic = load_json(ROOT / 'artifacts/synthetic_dry_run/synthetic_analysis.json')
        verification = load_json(ROOT / 'artifacts/independent_package_verification.json')
        display(pd.DataFrame([{
            'package_status': 'BLOCKED_BEFORE_FREEZE',
            'physical_probe_clips_analyzed_here': 0,
            'draft_schedules_validated': 2,
            'synthetic_acceptance_status': synthetic['status'],
            'synthetic_pipeline_verdict': synthetic['analysis']['verdict'],
            'independent_verification': verification['status'],
        }]))
        """
    ),
    md(
        """
        ## 1. Why capture is blocked before `E`

        R2 requires at least 80% probability of passing **all** promotion gates
        when the true AUC gain is exactly `0.03`. One of those gates is itself
        `observed ΔAUC >= 0.03`. If a continuous estimator is centered at the
        true value, the probability of landing on or above its own center is
        approximately one half before the confidence, BPCER, and condition gates
        are applied.

        The R3 draft amendment therefore preserves the observed `0.03` practical
        gate but proposes powering at a scientifically justified alternative
        above it (proposed default `0.05`). That choice still needs registrant
        approval and an exact freeze-eligible power run.
        """
    ),
    code(
        """
        power_rows = []
        for screen in power['score_level_screens']:
            all_gate = screen['gate_power']['all']
            point = screen['gate_power']['point']
            observed = screen['observed_distributions']
            power_rows.append({
                'takes': screen['takes_per_cell'],
                'clips': screen['rows_per_study'],
                'simulated_studies': screen['studies'],
                'mean_PAD_AUC': observed['pad_auc']['mean'],
                'mean_fusion_AUC': observed['fusion_auc']['mean'],
                'mean_delta_AUC': observed['delta_auc']['mean'],
                'point_gate_pass': point['estimate'],
                'all_gate_pass': all_gate['estimate'],
                'MC_95_half_width': all_gate['normal_95_half_width'],
            })
        power_table = pd.DataFrame(power_rows)
        display(power_table.style.format({
            'mean_PAD_AUC': '{:.4f}', 'mean_fusion_AUC': '{:.4f}',
            'mean_delta_AUC': '{:.4f}', 'point_gate_pass': '{:.1%}',
            'all_gate_pass': '{:.1%}', 'MC_95_half_width': '{:.4f}',
        }))

        ax = power_table.plot.bar(
            x='takes', y=['point_gate_pass', 'all_gate_pass'],
            figsize=(7, 4), color=['#6c8ebf', '#d79b00']
        )
        ax.axhline(0.8, color='black', linestyle='--', linewidth=1, label='required 80%')
        ax.set_ylim(0, 1); ax.set_ylabel('Simulated probability')
        ax.set_xlabel('Scheduled takes per cell'); ax.set_title('R2 boundary assurance, not freeze power')
        ax.legend(loc='upper right'); plt.tight_layout(); plt.show()
        """
    ),
    md(
        """
        The observed all-gate rates were **48.1%** (one take) and **47.4%**
        (two takes), each with Monte Carlo 95% half-width below `0.01` across
        10,000 score-level studies. The difference between layouts is Monte
        Carlo variation around the same boundary limitation. This diagnostic
        uses an optimistic zero-attrition generator and an approximate
        delete-one-island confidence screen, so it is deliberately marked
        **not freeze eligible**. The final power run must use the exact nested
        pipeline and 20,000-draw island bootstrap.
        """
    ),
    md("## 2. Deterministic acquisition schedules"),
    code(
        """
        design_table = pd.DataFrame([
            {
                'layout': 'one take', 'rows': one['total_rows'],
                'rows_per_island': one['rows_per_island'],
                'matched_source_cells': one['matched_source_prompt_cells'],
                'operator_balance': one['operator_balance'],
                'zero_fold_overlap': one['fold_validation']['zero_island_overlap'],
                'canonical_schedule_sha256': one['schedule_sha256'],
                'JSONL_sha256': one['jsonl_file_sha256'],
            },
            {
                'layout': 'two takes', 'rows': two['total_rows'],
                'rows_per_island': two['rows_per_island'],
                'matched_source_cells': two['matched_source_prompt_cells'],
                'operator_balance': two['operator_balance'],
                'zero_fold_overlap': two['fold_validation']['zero_island_overlap'],
                'canonical_schedule_sha256': two['schedule_sha256'],
                'JSONL_sha256': two['jsonl_file_sha256'],
            },
        ])
        display(design_table)
        """
    ),
    code(
        """
        folds = load_json(ROOT / 'artifacts/draft_design_1take/draft_fold_maps.json')
        fold_rows = []
        for outer in folds['outer_folds']:
            fold_rows.append({
                'outer_fold': outer['outer_fold_id'],
                'test_islands': ', '.join(outer['test_islands']),
                'training_islands': ', '.join(outer['training_islands']),
                'inner_validation_pairs': ' | '.join(','.join(item['validation_islands']) for item in outer['inner_folds']),
            })
        display(pd.DataFrame(fold_rows))
        """
    ),
    md(
        """
        Both files are **draft schedules**, not signed acquisition orders. Each
        scheduled analytic cell has a stable ID without `T0/T1`; its attempt ID
        appends `T0`, and a permitted technical retake would append `T1` without
        adding another analytic row. Prompts and sources are matched across the
        bona fide and two replay classes; operators are balanced; every island
        is outer test exactly once; and every outer-training island is inner
        validation exactly once.
        """
    ),
    md("## 3. Freeze and physical-resource readiness"),
    code(
        """
        import sys
        sys.path.insert(0, str(ROOT))
        from readiness import audit_freeze_record
        from inventory import audit_inventory

        readiness = audit_freeze_record(ROOT / 'freeze_record.template.json')
        inventory = audit_inventory(load_json(ROOT / 'inventory.template.json'))
        display(pd.DataFrame([{
            'audit_scope': readiness['audit_scope'],
            'local_precheck_passed': readiness['local_artifact_precheck_passed'],
            'ready_for_E': readiness['ready_for_E'],
            'external_authorization_required': readiness['external_authorization_required'],
            'freeze_blockers': readiness['blocker_count'],
            'safe_action': readiness['safe_action'],
            'inventory_islands': inventory['counts']['islands'],
            'capture_units_required': inventory['counts']['capture_units'],
            'displays_required': inventory['counts']['displays'],
            'subjects_required': inventory['counts']['subjects'],
            'operators_required': inventory['counts']['operators'],
        }]))
        display(pd.DataFrame({'first_freeze_blockers': readiness['blockers'][:15]}))
        """
    ),
    md(
        """
        The inventory has the exact ID topology but intentionally contains no
        invented serials, people, rooms, calibration certificates, or approvals.
        The displayed blocker count is computed from the current templates; it
        is not hard-coded. This local audit is deliberately `PRECHECK_ONLY`: it
        can verify hashes and typed design facts but cannot authenticate the
        signer or the meaning of arbitrary approval files, so `ready_for_E`
        remains false until a trusted external process authorizes the freeze.
        This is the point where software must stop and the real study team must
        supply institutional and physical facts.
        """
    ),
    md("## 4. Fixed numerical QC and aggregation acceptance checks"),
    code(
        """
        from qc import aggregate_pad_logits, aggregate_ncc_fisher

        qc_examples = pd.DataFrame([
            {
                'case': 'PAD 6/9 finite',
                'aggregate': aggregate_pad_logits([1.0]*6 + [np.nan]*3),
                'expected': 'missing',
            },
            {
                'case': 'PAD 7/9 finite',
                'aggregate': aggregate_pad_logits([1.0]*7 + [np.nan]*2),
                'expected': '1.0',
            },
            {
                'case': 'NCC ±1 clipping + mean Fisher-z',
                'aggregate': aggregate_ncc_fisher([-1, 1, .1, .2, .3, .4, .5, np.nan, np.nan]),
                'expected': 'finite',
            },
        ])
        display(qc_examples)
        """
    ),
    md(
        """
        The package implements the protocol's 7-of-9 rule, mean of PAD frame
        logits, independent mean Fisher-z NCC, fixed 64-pixel common support,
        deterministic `T0` then `T1` selection, flat-field QC, and fail-closed
        probe QC. It does not decode or score study media in this notebook.
        """
    ),
    md(
        """
        ## 5. Leakage-safe five-by-four fusion path

        For each outer fold, PAD must produce a separate fold-specific score
        slice. Each scheduled cell therefore appears five times in the fusion
        input: four inner-cross-fitted training uses and one outer-held-out use
        across the five analyses. Only the held-out pair from each slice is
        emitted, so the final outer-OOF table again has one row per scheduled
        cell.

        ```text
        10 islands
          └─ 5 outer folds × 2 held-out islands
               └─ remaining 8 islands
                    └─ 4 inner pairs × 2 validation islands
                         ├─ select PAD checkpoint without validation pair
                         ├─ select fusion C by pair-held-out log loss
                         └─ derive 5%-APCER threshold from meta-OOF scores
        ```

        The code requires 25 split-specific PAD model receipts, checkpoint
        hashes, prediction digests, and the exact hash-bound schedule artifact.
        It rejects a single global model ID or unsliced PAD table, inconsistent
        NCC or metadata across fold copies, island overlap, in-sample meta
        thresholds, unapproved predictor columns, and nonfinite/constant
        training features. These self-attested receipts prove the submitted
        table's split structure and binding; they cannot by themselves prove
        that upstream checkpoint training ran or that differently named models
        were independently fit. External, immutable training receipts remain a
        physical-execution requirement.
        """
    ),
    md("## 6. Synthetic software acceptance run"),
    code(
        """
        syn = synthetic['analysis']
        syn_metrics = pd.DataFrame([
            {'method': 'PAD', 'AUC': syn['metrics']['auc_pad'], 'BPCER': syn['metrics']['bpcer_pad'], 'APCER': syn['metrics']['apcer_pad']},
            {'method': 'PAD+NCC', 'AUC': syn['metrics']['auc_fusion'], 'BPCER': syn['metrics']['bpcer_fusion'], 'APCER': syn['metrics']['apcer_fusion']},
        ])
        display(syn_metrics.style.format({'AUC':'{:.4f}','BPCER':'{:.4f}','APCER':'{:.4f}'}))
        display(pd.DataFrame([{
            'synthetic_verdict': syn['verdict'],
            'delta_AUC': syn['metrics']['delta_auc'],
            'bootstrap_95_low': syn['bootstrap']['lower_95'],
            'bootstrap_95_high': syn['bootstrap']['upper_95'],
            'delta_BPCER': syn['metrics']['bpcer_delta'],
            'valid_bootstraps': syn['bootstrap']['valid_replicates'],
        }]).style.format({
            'delta_AUC':'{:.4f}', 'bootstrap_95_low':'{:.4f}',
            'bootstrap_95_high':'{:.4f}', 'delta_BPCER':'{:.4f}'
        }))

        ax = syn_metrics.set_index('method')[['AUC','BPCER','APCER']].plot.bar(
            figsize=(8,4), color=['#82b366','#d6b656','#b85450']
        )
        ax.set_ylim(0,1); ax.set_ylabel('Rate'); ax.set_title('Synthetic acceptance fixture only')
        ax.tick_params(axis='x', rotation=0); plt.tight_layout(); plt.show()
        """
    ),
    code(
        """
        conditions = pd.DataFrame(syn['condition_deltas'])
        conditions['slice'] = conditions['dimension'] + '=' + conditions['level']
        display(conditions[['slice','n_rows','n_bona_fide','n_attack','delta_auc','estimable']].style.format({'delta_auc':'{:.4f}'}))
        ax = conditions.plot.bar(x='slice', y='delta_auc', legend=False, figsize=(10,4), color='#9673a6')
        ax.axhline(-0.03, color='red', linestyle='--', linewidth=1)
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_ylabel('Synthetic ΔAUC'); ax.set_title('Ten preregistered marginal slices — fixture only')
        plt.xticks(rotation=45, ha='right'); plt.tight_layout(); plt.show()
        """
    ),
    md(
        """
        The fixture deliberately injected a strong class-related NCC attenuation
        so that every positive-path gate could be exercised. Synthetic mode can
        emit only `SYNTHETIC_PIPELINE_PASS` or `SYNTHETIC_PIPELINE_FAIL`; it can
        never emit a positive attribution-aware confirmatory verdict. A pass proves only that
        routing, structural provenance checks, nested preprocessing,
        thresholding, condition gates, and the exact 20,000-draw paired island
        bootstrap behave as expected on known artificial inputs. **It is not a
        forecast and must never be quoted as an experimental finding.**
        """
    ),
    md("## 7. Independent output verification and integrity"),
    code(
        """
        display(pd.DataFrame([{
            'verification_status': verification['status'],
            'failures': len(verification['failures']),
            'scope': verification['scope'],
            'one_take_rows': verification['design_one_take']['rows'],
            'two_take_rows': verification['design_two_take']['rows'],
            'synthetic_rows': verification['synthetic']['rows'],
            'synthetic_delta_recomputed': verification['synthetic']['delta_auc'],
            'synthetic_bootstrap_low_recomputed': verification['synthetic']['bootstrap_lower_95'],
        }]).style.format({
            'synthetic_delta_recomputed':'{:.4f}',
            'synthetic_bootstrap_low_recomputed':'{:.4f}',
        }))
        """
    ),
    code(
        """
        artifact_paths = [
            ROOT / 'protocol_R3_execution_amendment.md',
            ROOT / 'power_simulation.py',
            ROOT / 'artifacts/power_consistency_diagnostic.json',
            ROOT / 'design.py',
            ROOT / 'fusion.py',
            ROOT / 'qc.py',
            ROOT / 'readiness.py',
            ROOT / 'inventory.py',
            ROOT / 'schemas/original_media.schema.json',
            ROOT / 'synthetic_dry_run.py',
            ROOT / 'verify_package.py',
            ROOT / 'artifacts/independent_package_verification.json',
            ROOT / 'freeze_record.template.json',
            ROOT / 'inventory.template.json',
        ]
        integrity_table = pd.DataFrame([
            {'artifact': path.name, 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
            for path in artifact_paths
        ])
        display(integrity_table)
        """
    ),
    md(
        """
        ## 8. What must happen next

        1. Approve the R3 power correction and a planning alternative above
           `0.03`; decide whether to add an imputation ceiling and outer APCER
           noninferiority gate.
        2. Supply the real serialized hardware/display/source inventory,
           calibrated meter records, exclusive operators/sites, and capture
           geometry.
        3. Obtain and record the applicable human-subject and biometric consent,
           retention, withdrawal, security, and incident-response approvals.
        4. Freeze the PAD architecture/checkpoint, face detector, pixel-only input
           path, training/checkpoint-selection recipe, PRNU extractor, QC code,
           exact environment, and storage plan.
        5. Run a nonstudy phantom through capture, hashing, ingest, timestamp
           selection, QC, PAD, PRNU, nested fusion, and report generation.
        6. Run the exact freeze-eligible power analysis. Select 2,400 or 4,800
           only from that report, then sign `FROZEN_BEFORE_E`.
        7. Capture `E`, wait at least 48 hours for `P1`, then at least seven full
           days for `P2`. Open each outer pair only after its fold receipt is
           written.

        Until those steps are complete, the scientifically correct report is:
        **the labeled synthetic software path passes; the physical PAD + PRNU
        experiment remains unexecuted here and has no empirical performance
        result.**
        """
    ),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
        "physres_status": "BLOCKED_BEFORE_FREEZE__NO_PHYSICAL_RESULTS",
    },
)
nbf.write(notebook, OUTPUT)
print(OUTPUT)
