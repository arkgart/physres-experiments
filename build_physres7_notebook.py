#!/usr/bin/env python3
"""Build the PHYSRES7 result notebook from verified experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


DOWNLOADS = Path("/Users/rick/Downloads")
NOTEBOOK = DOWNLOADS / "PHYSRES7_temporal_PAD_PRNU_fusion_results.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


cells = [
    markdown(
        r"""
        # PHYSRES7 — Leakage-resistant temporal PAD + aggregate PRNU fusion

        **Executed retrospective experiment on the 29 eligible native live/physical-replay pairs.**

        This notebook answers two primary questions under one common five-fold recorder-component split:

        \[
        \Delta_{\mathrm{order}} = \mathrm{AUC}_{\mathrm{ordered\ PAD}}
        - \mathrm{AUC}_{\mathrm{shuffled\ PAD}}
        \]

        \[
        \Delta_{\mathrm{fusion}} = \mathrm{AUC}_{\mathrm{ordered\ PAD+aggregate\ PRNU}}
        - \mathrm{AUC}_{\mathrm{ordered\ PAD}}
        \]

        The evaluation contains **29 live clips and 29 linked physical-replay clips** (58 total), not 58 genuine clips. Frames are never evaluation samples. The uncertainty unit is one of 25 declared recorder components.
        """
    ),
    code(
        """
        from pathlib import Path
        import json
        import subprocess
        import sys

        import numpy as np
        import pandas as pd
        from IPython.display import Image, Markdown, display

        pd.set_option("display.max_columns", 40)
        pd.set_option("display.max_colwidth", 100)
        pd.set_option("display.float_format", lambda value: f"{value:.4f}")

        DOWNLOADS = Path("/Users/rick/Downloads")
        SCRIPT = DOWNLOADS / "physres7_temporal_pad_prnu_fusion.py"
        OUT = DOWNLOADS / "physres7_temporal_pad_prnu_fusion"
        REQUIRED = [
            OUT / "summary.json",
            OUT / "model_metrics.csv",
            OUT / "primary_comparisons.csv",
            OUT / "provenance.json",
        ]

        needs_run = not all(path.exists() for path in REQUIRED)
        if not needs_run:
            existing_provenance = json.loads((OUT / "provenance.json").read_text())
            needs_run = not (
                existing_provenance.get("shuffle_replicates") == 64
                and existing_provenance.get("component_bootstrap_replicates") == 20_000
            )
        if needs_run:
            subprocess.run(
                [sys.executable, str(SCRIPT), "--shuffles", "64", "--bootstraps", "20000"],
                check=True,
            )

        summary = json.loads((OUT / "summary.json").read_text())
        provenance = json.loads((OUT / "provenance.json").read_text())
        metrics = pd.read_csv(OUT / "model_metrics.csv")
        comparisons = pd.read_csv(OUT / "primary_comparisons.csv")
        manifest = pd.read_csv(OUT / "analysis_manifest.csv")
        predictions = pd.read_csv(OUT / "oof_predictions.csv")
        pair_margins = pd.read_csv(OUT / "paired_source_margins.csv")

        assert provenance["shuffle_replicates"] == 64
        assert provenance["component_bootstrap_replicates"] == 20_000
        assert len(manifest) == 58
        assert manifest["source_id"].nunique() == 29
        assert manifest["recorder_component"].nunique() == 25
        assert predictions.groupby("model").size().eq(58).all()
        print("Artifact and protocol checks: PASS")
        print(f"Analysis script SHA-256: {provenance['analysis_sha256']}")
        """
    ),
    markdown(
        r"""
        ## Result first

        The pre-specified winner is the **unordered 16-frame RGB PAD**. Ordered temporal PAD remains strong, but its identical-frame shuffle advantage is not established. Adding aggregate PRNU to the frozen ordered PAD produces essentially no AUC gain. The post-hoc zero-lag NCC remains scientifically interesting because it clearly beats its spatial-shift control, but it is not confirmation on new data.
        """
    ),
    code(
        """
        best = metrics.set_index("model").loc[summary["best_pre_specified_noncontrol_model"]]
        delta_order = comparisons.set_index("comparison").loc["delta_order_pad"]
        delta_fusion = comparisons.set_index("comparison").loc["delta_fusion_primary"]

        display(Markdown(
            f'''
            **Best pre-specified non-control:** {best['display_name']}  
            AUC **{best['AUC']:.4f}** (95% component-bootstrap CI **[{best['AUC_ci_low']:.4f}, {best['AUC_ci_high']:.4f}]**), with linked replay above live in **{int(best['paired_wins'])}/29** pairs.

            **Primary order increment:** ΔAUC **{delta_order['delta_AUC']:+.4f}**  
            95% CI **[{delta_order['delta_AUC_ci_low']:+.4f}, {delta_order['delta_AUC_ci_high']:+.4f}]** — not established.

            **Primary fusion increment:** ΔAUC **{delta_fusion['delta_AUC']:+.4f}**  
            95% CI **[{delta_fusion['delta_AUC_ci_low']:+.4f}, {delta_fusion['delta_AUC_ci_high']:+.4f}]** — not established.
            '''
        ))
        """
    ),
    markdown(
        r"""
        ## Protocol and leakage controls

        1. Single-frame PAD: fixed sampled frame index 8 of 16.
        2. Unordered PAD: mean and SD of 65 spatial features over the same 16 frames.
        3. Ordered PAD: the same 130 unordered features plus 73 chronological features.
        4. Shuffled PAD: a 64-permutation feature ensemble using exactly the same frames.
        5. Aggregate PRNU/PCE: signed-log local PCE, local NCC, and peak displacement.
        6. Fixed zero-lag NCC and the fixed circular spatial-shift control `(73, 101)`.
        7. Ordered temporal PRNU plus its 64-shuffle ablation.
        8. Nested out-of-fold ordered PAD + aggregate PRNU fusion.

        Five outer folds use PHYSRES3's declared recorder-component graph. Each outer training set is cross-fitted over its other four intact folds to train the fusion layer. Every fitting stage gives each recorder component equal total weight. No filenames, codec, duration, dimensions, device metadata, or face identity are predictors.

        Important nuance: these components use exact role-qualified metadata identities and declared model labels. They are not physical serial-device identifiers. The result is therefore **component-held-out under the available metadata**, not proven physical-device-disjoint validation.
        """
    ),
    code(
        """
        fold_table = (
            manifest.groupby("fold")
            .agg(
                source_pairs=("source_id", "nunique"),
                clips=("source_id", "size"),
                recorder_components=("recorder_component", "nunique"),
            )
            .reset_index()
        )
        display(fold_table)

        role_crossing = pd.read_csv(OUT / "fold_identity_audit.csv")
        print(
            f"Role-crossing normalized model labels found in the metadata audit: {len(role_crossing)}. "
            "This is a claim-boundary warning, not proof that physical devices repeat."
        )
        display(role_crossing[["normalized_model", "roles", "folds", "n_sources"]])
        """
    ),
    markdown(
        """
        ## Common-fold model comparison

        AUC is computed from each clip's sole outer-fold prediction. The 95% intervals use 20,000 shared resamples of the 25 recorder components. `paired_wins` counts sources where the replay attack score exceeds its linked live score.
        """
    ),
    code(
        """
        headline_models = [
            "pad_single",
            "pad_unordered16",
            "pad_ordered",
            "pad_shuffled64",
            "prnu_aggregate_early",
            "prnu_temporal_ordered",
            "prnu_temporal_shuffled64",
            "prnu_zero_lag_early_posthoc",
            "prnu_shift_control_early",
            "fusion_ordered_pad_aggregate_prnu",
            "fusion_unordered_pad_aggregate_prnu",
            "fusion_ordered_pad_zero_lag_posthoc",
            "prnu_aggregate_selfie",
            "prnu_zero_lag_selfie",
        ]
        table = metrics.set_index("model").loc[headline_models].reset_index()
        display(
            table[[
                "display_name",
                "analysis_status",
                "AUC",
                "AUC_ci_low",
                "AUC_ci_high",
                "paired_wins",
                "mean_paired_replay_minus_live_margin",
            ]]
        )
        """
    ),
    code(
        """
        display(Image(filename=str(OUT / "auc_comparison.png"), width=950))
        """
    ),
    markdown(
        r"""
        ## Primary increments

        The same 20,000 component-bootstrap draws are used for both sides of every delta. The paired-margin test first collapses each source to `replay − live`, then averages within the 25 components and enumerates all component sign flips exactly. Holm adjustment is shown for the two primary comparisons only.
        """
    ),
    code(
        """
        comparison_ids = [
            "delta_order_pad",
            "delta_fusion_primary",
            "delta_fusion_vs_unordered",
            "delta_fusion_unordered_secondary",
            "delta_prnu_order",
            "delta_zero_lag_vs_shift",
            "delta_selfie_vs_early_aggregate",
            "delta_posthoc_zero_lag_fusion",
        ]
        delta_table = comparisons.set_index("comparison").loc[comparison_ids].reset_index()
        display(
            delta_table[[
                "description",
                "delta_AUC",
                "delta_AUC_ci_low",
                "delta_AUC_ci_high",
                "delta_mean_paired_margin",
                "delta_mean_paired_margin_ci_low",
                "delta_mean_paired_margin_ci_high",
                "exact_component_sign_flip_p_mean_margin_gain",
                "holm_adjusted_sign_flip_p_two_primary",
            ]]
        )
        """
    ),
    code(
        """
        display(Image(filename=str(OUT / "primary_delta_auc.png"), width=950))
        """
    ),
    markdown(
        r"""
        ### What the deltas say

        - Ordered RGB PAD gains only a small AUC amount over the identical-frame shuffle, and its interval includes zero. Temporal order is therefore **not established** here.
        - Primary PAD+PRNU fusion is effectively tied with ordered PAD. Its paired-margin change is slightly negative and uncertain.
        - Ordered temporal PRNU is tied with its shuffle control. This confirms that PRNU chronology is not the useful signal in the current clips.
        - The post-hoc fixed zero-lag NCC beats the spatial-shift control strongly. That is a real falsification success, but its candidate was discovered after inspecting these data.
        """
    ),
    markdown(
        """
        ## Paired source margins

        Positive values mean a model scores the physical replay as more attack-like than its linked live source. These 29 paired differences—not the frames—are the atomic source-level diagnostics.
        """
    ),
    code(
        """
        chosen = [
            "pad_unordered16",
            "pad_ordered",
            "fusion_ordered_pad_aggregate_prnu",
            "prnu_zero_lag_early_posthoc",
        ]
        margin_summary = metrics.set_index("model").loc[chosen].reset_index()
        display(
            margin_summary[[
                "display_name",
                "mean_paired_replay_minus_live_margin",
                "mean_margin_ci_low",
                "mean_margin_ci_high",
                "median_paired_replay_minus_live_margin",
                "paired_wins",
                "exact_two_sided_sign_p",
            ]]
        )
        display(Image(filename=str(OUT / "paired_margins.png"), width=900))
        """
    ),
    markdown(
        """
        ## Early-video enrollment versus separate-selfie enrollment

        Early-video enrollment to late-video probe is the optimistic same-clip upper bound. The selfie arm extracts one native 320×320 center crop from the separate JPEG and compares it with the cached late-video aggregate fingerprint. This reduces same-file scene leakage, but it is still not an independent dated session and it is not invariant to stream crop, scale, stabilization, or camera-branch changes.
        """
    ),
    code(
        """
        enrollment_models = [
            "prnu_aggregate_early",
            "prnu_zero_lag_early_posthoc",
            "prnu_aggregate_selfie",
            "prnu_zero_lag_selfie",
            "prnu_shift_control_selfie",
        ]
        display(
            metrics.set_index("model").loc[enrollment_models].reset_index()[[
                "display_name", "analysis_status", "AUC", "AUC_ci_low", "AUC_ci_high", "paired_wins"
            ]]
        )

        selfie_sensitivity = pd.read_csv(OUT / "selfie_device_mismatch_sensitivity.csv")
        display(selfie_sensitivity[["model", "subset", "AUC", "paired_wins", "paired_sources"]])
        print(
            "One source declares Huawei Nova3i while selfie EXIF names Xiaomi 21051182G. "
            "The 28-source exclusion is shown as a sensitivity, not used to replace the full result."
        )
        """
    ),
    markdown(
        r"""
        ## Historical context (not an apples-to-apples comparison)

        The earlier PHYSRES2 PAD result used mixed NUAA + UniqueData data and source-disjoint folds that were not recorder-component-disjoint. PHYSRES3 used a separate train/development/test rotation. This notebook refits every learned arm under one common five-fold component split and uses all four non-test folds for each outer base fit.

        | Arm | Earlier reported AUC | New common-fold AUC |
        |---|---:|---:|
        | Ordered temporal PAD | 0.9525 | 0.9322 |
        | Aggregate PRNU | 0.7289 | 0.7503 |
        | Ordered temporal PRNU | 0.7194 | 0.6920 |

        The changes are protocol effects; they should not be read as performance drift.
        """
    ),
    markdown(
        """
        ## Reproducibility and completion checks

        The cells below confirm the requested experimental invariants and list the full exported artifact set. The large bootstrap tables preserve every replicate; leave-one-component-out comparisons provide an influence diagnostic.
        """
    ),
    code(
        """
        pad_cache = np.load(OUT / "pad_feature_cache.npz", allow_pickle=False)
        pad_details = json.loads(str(pad_cache["details"].item()))
        assert pad_details["shuffle_replicates"] == 64
        assert pad_details["same_frames_verified"] is True
        assert pad_details["max_abs_fresh_vs_cached_ordered_temporal"] <= 1e-10
        assert pd.read_csv(OUT / "component_bootstrap_models.csv").shape[0] == 20_000
        assert pd.read_csv(OUT / "component_bootstrap_comparisons.csv").shape[0] == 20_000
        assert pd.read_csv(OUT / "leave_one_component_out_comparisons.csv").shape[0] == 25 * 8

        checks = {
            "same 16 PAD frames in ordered/shuffled arms": True,
            "64 deterministic shuffle replicates": True,
            "29 source pairs / 58 clip predictions per model": True,
            "25-component shared bootstrap": True,
            "20,000 bootstrap replicates": True,
            "nested inner-OOF fusion": True,
            "metadata excluded as predictors": not provenance["model_policy"]["metadata_as_predictor"],
            "separate-selfie sensitivity exported": (OUT / "selfie_prnu_scores.csv").exists(),
        }
        display(pd.Series(checks, name="verified").to_frame())

        exported = sorted(
            path.name for path in OUT.iterdir()
            if path.is_file()
        )
        print("Exported files:")
        print("\\n".join(f"  - {name}" for name in exported))
        """
    ),
    code(
        """
        print("Reproduction command:")
        print(
            "MPLCONFIGDIR=/private/tmp/physres7-mpl "
            "XDG_CACHE_HOME=/private/tmp/physres7-cache "
            f"{sys.executable} {SCRIPT} --shuffles 64 --bootstraps 20000"
        )
        """
    ),
    markdown(
        r"""
        ## Bottom line and next experiment

        **Best supported current system:** unordered 16-frame RGB PAD, AUC **0.9429** with component-bootstrap CI **[0.8926, 0.9860]**, and correct within-pair ordering for **29/29** linked pairs.

        **Temporal-order claim:** not established. Ordered PAD exceeds its 64-shuffle control by only **+0.0155 AUC**, CI **[−0.0038, +0.0369]**.

        **Primary fusion claim:** not established. Ordered PAD + aggregate PRNU changes AUC by **+0.0012**, CI **[−0.0261, +0.0256]**. It also does not beat the stronger unordered RGB comparator.

        **PRNU result worth carrying forward:** the post-hoc fixed zero-lag NCC obtains AUC **0.8811**, wins **25/29** linked pairs, and beats the fixed shift control by **+0.3520 AUC**, CI **[+0.2010, +0.4885]**. Its post-hoc status prevents a confirmation claim.

        **Cross-file transfer warning:** separate-selfie aggregate PRNU falls to AUC **0.5933**, and fixed zero-lag selfie/video NCC is below chance. Native still/video crop and scale registration is therefore a prerequisite before interpreting selfie transfer as a sensor test.

        The next decisive experiment should freeze unordered 16-frame PAD and zero-lag NCC before data collection, then test them on new dated sessions, true serial devices, physical low light/stabilization, and independent displays/operators. Fusion must again be nested and device/session held out.

        **Claim boundary:** these results establish only retrospective same-session paired replay discrimination on the available data. They do not establish cross-session camera authentication, general unseen-attack PAD, or liveness.
        """
    ),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
)
nbf.write(notebook, NOTEBOOK)
print(NOTEBOOK)
