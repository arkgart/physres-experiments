from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat as nbf


PROJECT = Path("/Users/rick/Downloads/physres3_prnu_heat_transfer")
OUTPUT = Path("/Users/rick/Downloads/PHYSRES3_PRNU_heat_temporal_validation.ipynb")


def md(value: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(value).strip())


def code(value: str):
    return nbf.v4.new_code_cell(textwrap.dedent(value).strip())


notebook = nbf.v4.new_notebook()
notebook["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14"},
}


notebook["cells"] = [
    md(
        """
        # PHYSRES3 — Can backward-heat regularization and temporal transfer improve PRNU?

        **Executed, leakage-audited experiment.** This notebook tests two supplied mathematical ideas against real sensor-fingerprint evidence:

        1. transfer the *stability principle* of the backward-heat paper into frequency-aware PRNU matching, while separately falsifying its exact (G), Bernoulli, and Pochhammer symbols as phenomenological codec models;
        2. transfer the temporal-pattern paper into predeclared order-aware motifs over frame-level PRNU evidence, with recorder-disjoint folds and within-clip permutation controls.

        The outcome is intentionally not forced positive. The exact finite-sampling inverse is not a physical model of JPEG/H.264 or camera processing. The strongest actionable idea is **bounded empirical or Gaussian spectral weighting**; unregularized inversion is unsafe. The current temporal motifs do not establish an improvement. PRNU remains a capture-sensor provenance channel, not a liveness proof.

        Three complementary tests are reported:

        - ten same-model Nikon D90 sensors from the local CHI ISO pilot, with sensor-held-out transfer fitting;
        - an independently downloaded, checksum-pinned PRNU-Bench subset with disjoint views and a same-model/different-sensor hard negative;
        - 29 native-resolution live/replay pairs, using early-live enrollment and late-live/replay probes with a 40% temporal guard.
        """
    ),
    code(
        """
        from pathlib import Path
        import hashlib, json, platform, sys
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display, Markdown

        PROJECT = Path('/Users/rick/Downloads/physres3_prnu_heat_transfer')
        CHI = PROJECT / 'artifacts'
        BENCH = PROJECT / 'artifacts' / 'prnu_bench_validation'
        VIDEO = PROJECT / 'artifacts' / 'video_continuity'
        OLD_PAD = Path('/Users/rick/Downloads/physres2_real_pad/artifacts')

        def sha256_file(path, chunk_size=1 << 20):
            digest = hashlib.sha256()
            with Path(path).open('rb') as stream:
                for chunk in iter(lambda: stream.read(chunk_size), b''):
                    digest.update(chunk)
            return digest.hexdigest()

        pd.set_option('display.max_columns', 40)
        pd.set_option('display.precision', 4)
        plt.style.use('seaborn-v0_8-whitegrid')
        required = [
            CHI / 'chi_summary.json', CHI / 'chi_method_summary.csv',
            BENCH / 'summary.json', BENCH / 'method_metrics.csv',
            VIDEO / 'provenance.json', VIDEO / 'model_metrics.csv',
        ]
        missing = [str(path) for path in required if not path.exists()]
        assert not missing, f'Missing executed artifacts: {missing}'
        print('Artifact check: PASS')
        print('Python:', sys.version.split()[0], '| platform:', platform.platform())
        """
    ),
    md(
        """
        ## Claim map and security boundary

        | Channel | What is tested | What it can support | What it cannot establish |
        |---|---|---|---|
        | Acquisition-device PRNU | Does a query retain the enrolled camera's coordinate-fixed sensor pattern? | Camera continuity / source attribution | A live person; a replay filmed by the trusted camera also carries its PRNU |
        | Inherited/source residual | Does previously captured content retain a second residual layer after display recapture? | Known-content linkage, possibly replay evidence | Open-set liveness or proof of the original camera without controlled enrollment |
        | Backward-heat transfer | Do bounded spectral cutoffs or fitted radial priors improve degraded PRNU matching? | More robust matching under a declared degradation family | Exact inversion of JPEG/H.264; the paper's Bernstein operator is not a codec model |
        | Temporal transfer | Do persistence/recovery motifs add information beyond aggregate PRNU scores? | Sequence-level evidence if it beats shuffled-order controls | Valid discovery from test-mined motifs or an IID lift calculation on autocorrelated video |
        | Face / PAD / signed metadata | Identity, presentation evidence, payload integrity and freshness | Complementary gates | Any single channel proving all three properties |

        The classical PRNU baseline uses a db4 wavelet residual, row/column/parity mean suppression, Fourier Wiener cleanup, intensity-weighted multi-image fingerprint estimation, and NCC/PCE scoring. The implementation is the same vendored MIT-licensed extractor used in the earlier physical-residual pilot.
        """
    ),
    md(
        """
        ## What transfers from the two papers

        **Backward Heat Before the Limit.** Its exact multiplier and Bernoulli–zeta corrections are derived for a Bernstein finite-sampling operator. There is no derivation identifying JPEG, H.264, resizing, stabilization, denoising, or a sensor pipeline with that operator. Accordingly, the experiment treats (G), (G+B_2), (G+B_2+B_4), and the continuous-gamma Pochhammer curve only as falsifiable one-parameter radial priors. The defensible transfer is the paper's separation of symbol accuracy from inverse stability: estimate attenuation on calibration cameras, retain identifiable bands, cap gain, and compare to an intentionally unstable inverse.

        **Near-Linear Transfer Operators for Temporal Pattern Discovery.** Its recurrences can count predeclared persistence, recovery, and gap motifs efficiently. Video frames violate the paper's independent stationary null, so lift is not computed from marginal atom frequencies. Thresholds are learned on outer training data only, and temporal benefit is tested against deterministic within-clip permutations that destroy PRNU order/coupling while preserving each clip's marginal evidence.

        Source PDFs: `Backward_Heat_Before_the_Limit.pdf` and `temporal_patterns_near_linear 2 (1).pdf` in `/Users/rick/Downloads`.
        """
    ),
    md("## Input provenance and immutable protocols"),
    code(
        """
        chi_manifest = pd.read_csv('/Users/rick/Downloads/physres1_pilot/data/chi_iso_subset_manifest.csv')
        bench_manifest = json.loads((PROJECT / 'data/prnu_bench/manifest.json').read_text())
        bench_provenance = json.loads((BENCH / 'provenance.json').read_text())
        video_provenance = json.loads((VIDEO / 'provenance.json').read_text())

        protocol = pd.DataFrame([
            {
                'arm': 'CHI ISO physical cameras', 'sensors/sources': chi_manifest.device.nunique(),
                'enrollment': '20 private images/sensor', 'calibration': '6 queries/sensor',
                'sealed evaluation': '8 queries/sensor; 2 sensor-held-out folds',
                'unit': 'physical image / sensor'
            },
            {
                'arm': 'PRNU-Bench same-model pilot', 'sensors/sources': 2,
                'enrollment': '5 camera_19 view-1 images', 'calibration': '5 positive + 5 negative view-2',
                'sealed evaluation': '5 positive + 5 same-model negative view-2',
                'unit': 'physical image / paired query index'
            },
            {
                'arm': 'UniqueData device continuity', 'sensors/sources': video_provenance['n_eligible_sources'],
                'enrollment': '12 frames, first 30% of live', 'calibration': 'recorder-component-disjoint outer train/dev',
                'sealed evaluation': '12 late-live + 12 late-replay frames/source',
                'unit': 'source-linked video pair'
            },
        ])
        display(protocol)
        print('CHI manifest SHA-256:', sha256_file('/Users/rick/Downloads/physres1_pilot/data/chi_iso_subset_manifest.csv'))
        print('PRNU-Bench pinned revision:', bench_manifest['dataset_revision'])
        print('PRNU-Bench license:', bench_manifest['license'])
        print('PRNU-Bench payload verification:', bench_provenance['input_verification'])
        print('Video duration fallbacks:', video_provenance.get('duration_fallback_count', 0))
        """
    ),
    md(
        """
        ### Reproduction commands

        The notebook reads immutable CSV/JSON outputs so rerunning it does not accidentally retune models. To rebuild the heavy residuals and metrics from raw local inputs, run these commands in order, then re-execute the notebook:
        """
    ),
    code(
        """
        reproduction_commands = [
            "PYTHONPATH='/Users/rick/Downloads/physres1_pilot/vendor/prnu-python:/Users/rick/Downloads/physres1_pilot/vendor/python' python3 /Users/rick/Downloads/physres3_prnu_heat_transfer/prnu_heat_experiment.py",
            "PYTHONPATH='/Users/rick/Downloads/physres1_pilot/vendor/prnu-python:/Users/rick/Downloads/physres1_pilot/vendor/python' python3 /Users/rick/Downloads/physres3_prnu_heat_transfer/prnu_bench_validation.py --bootstrap 5000",
            "PYTHONPATH='/Users/rick/Downloads/physres1_pilot/vendor/prnu-python:/Users/rick/Downloads/physres1_pilot/vendor/python:/Users/rick/Downloads/physres2_real_pad/vendor:/Users/rick/Downloads/physres3_prnu_heat_transfer' python3 /Users/rick/Downloads/physres3_prnu_heat_transfer/video_continuity.py --bootstrap 2000",
        ]
        print('\\n'.join(reproduction_commands))
        """
    ),
    md("## Test 1 — strict sensor-held-out CHI attribution"),
    code(
        """
        chi_summary = json.loads((CHI / 'chi_summary.json').read_text())
        chi_methods = pd.read_csv(CHI / 'chi_method_summary.csv')
        chi_folds = pd.read_csv(CHI / 'chi_fold_results.csv')
        chi_shift = pd.read_csv(CHI / 'chi_shift_control.csv')

        focus = [
            'classic_ncc', 'empirical_condition_cutoff', 'gaussian',
            'g_core', 'g_b2', 'g_b2_b4', 'exact_pochhammer', 'unregularized_inverse'
        ]
        display(
            chi_methods[chi_methods.method.isin(focus)]
            .pivot(index='method', columns='condition', values='rank1')
            .reindex(focus)
            .style.format('{:.3f}')
        )
        display(pd.DataFrame([chi_summary['gates']]).T.rename(columns={0: 'pass'}))
        print('Decision:', chi_summary['decision'])
        print('Protocol audit:', chi_summary.get('protocol_audit', {}))
        """
    ),
    code(
        """
        plot_methods = ['classic_ncc', 'empirical_condition_cutoff', 'gaussian', 'g_core', 'unregularized_inverse']
        plotted = chi_methods[chi_methods.method.isin(plot_methods)].pivot(
            index='condition', columns='method', values='rank1'
        ).reindex(['clean', 'jpeg70', 'jpeg30', 'resize0.6', 'severe'])
        ax = plotted.plot(marker='o', figsize=(10.5, 4.8), linewidth=2)
        ax.set_ylim(0.30, 1.02)
        ax.set_ylabel('10-camera rank-1 accuracy')
        ax.set_title('CHI: sensor-held-out spectral matching under deterministic degradation')
        ax.legend(ncol=2, loc='lower left')
        plt.tight_layout(); plt.show()
        """
    ),
    code(
        """
        severe = chi_methods[chi_methods.condition.eq('severe')].set_index('method')
        primary = severe.loc['empirical_condition_cutoff']
        gaussian = severe.loc['gaussian']
        exact = severe.loc['exact_pochhammer']
        inverse = severe.loc['unregularized_inverse']
        display(pd.DataFrame([
            {'comparison': 'Declared empirical cutoff vs NCC', 'rank1': primary.rank1,
             'delta': primary.rank1_delta, 'delta 95% low': primary.rank1_delta_lo95,
             'delta 95% high': primary.rank1_delta_hi95, 'status': chi_summary['decision']},
            {'comparison': 'Exploratory Gaussian prior', 'rank1': gaussian.rank1,
             'delta': gaussian.rank1_delta, 'delta 95% low': gaussian.rank1_delta_lo95,
             'delta 95% high': gaussian.rank1_delta_hi95, 'status': 'promising; not primary'},
            {'comparison': 'Exact Pochhammer candidate', 'rank1': exact.rank1,
             'delta': exact.rank1_delta, 'delta 95% low': exact.rank1_delta_lo95,
             'delta 95% high': exact.rank1_delta_hi95, 'status': 'reject direct transfer'},
            {'comparison': 'Unregularized inverse', 'rank1': inverse.rank1,
             'delta': inverse.rank1_delta, 'delta 95% low': inverse.rank1_delta_lo95,
             'delta 95% high': inverse.rank1_delta_hi95, 'status': 'unsafe'},
        ]).style.format({c: '{:.3f}' for c in ['rank1','delta','delta 95% low','delta 95% high']}))
        """
    ),
    md(
        """
        **Result.** Clean attribution is saturated at 100%, so improvement is possible only after degradation. Under the harsh blur/downsample/JPEG-10 condition, strict calibration-camera-only fitting leaves the declared empirical cutoff with only a small, uncertain gain. The exploratory Gaussian prior performs better, but selecting it from the sealed comparison would be post-hoc; it should be preregistered for the next independent dataset. The supplied (G)/Bernoulli/Pochhammer family does not model the severe transfer well, and the unbounded inverse demonstrates the paper's conditioning warning directly.

        Coordinate falsification remains strong: the aligned clean fingerprint is perfect, while a fixed 37×53 pixel roll falls near chance. This supports a coordinate-fixed sensor trace rather than only content similarity.
        """
    ),
    md("## Test 2 — independent PRNU-Bench same-model validation"),
    code(
        """
        bench_summary = json.loads((BENCH / 'summary.json').read_text())
        bench_metrics = pd.read_csv(BENCH / 'method_metrics.csv')
        bench_fits = pd.read_csv(BENCH / 'fitted_parameters.csv')
        bench_boot = pd.read_csv(BENCH / 'paired_query_bootstrap_summary.csv')
        bench_spatial = pd.read_csv(BENCH / 'spatial_falsification_summary.csv')

        sealed = bench_metrics[bench_metrics.split.eq('sealed_test')]
        display(
            sealed.pivot(index='method', columns='condition', values='auc')
            .reindex([m for m in [
                'classic_ncc','classic_pce','empirical_regularized_cutoff','gaussian_heat',
                'g_core','g_plus_b2','g_plus_b2_plus_b4','exact_pochhammer_candidate',
                'unregularized_inverse'
            ] if m in sealed.method.unique()])
            .style.format('{:.3f}')
        )
        display(pd.DataFrame(bench_summary['honest_calibration_selected_results']))
        print('Boundary:', bench_summary['claim_boundary'])
        print('Uncertainty:', bench_summary['uncertainty_warning'])
        """
    ),
    code(
        """
        selected_methods = ['classic_ncc','empirical_regularized_cutoff','gaussian_heat','g_core','unregularized_inverse']
        plot = sealed[sealed.method.isin(selected_methods)].pivot(index='condition', columns='method', values='auc')
        plot = plot.reindex(['clean','jpeg70','jpeg30','severe'])
        ax = plot.plot(marker='o', figsize=(10.5, 4.8), linewidth=2)
        ax.set_ylim(0.0, 1.03); ax.set_ylabel('AUC (5 positive + 5 hard-negative sealed queries)')
        ax.set_title('PRNU-Bench: disjoint-view Hama C-400 sensor verification')
        ax.legend(ncol=2, loc='lower left'); plt.tight_layout(); plt.show()
        """
    ),
    md(
        """
        This arm is deliberately small. Both sensors are Hama C-400 webcams listed in the official held-out partition; enrollment uses five camera_19 images from one office view, while all queries use the opposite view. The first five paired positive/negative indices calibrate filters and thresholds; the last five are sealed. Bootstrap intervals resample only five paired indices and are therefore discrete descriptive uncertainty, not a population guarantee. The honest row is the method selected using calibration only; a post-hoc sealed winner is retained separately and never promoted to validation evidence.
        """
    ),
    md("## Test 3 — native-resolution live/replay device continuity and temporal motifs"),
    code(
        """
        video_metrics = pd.read_csv(VIDEO / 'model_metrics.csv')
        video_null = pd.read_csv(VIDEO / 'spatial_shift_null.csv')
        video_order = json.loads((VIDEO / 'shuffled_order_summary.json').read_text())
        video_fold = pd.read_csv(VIDEO / 'fold_calibration.csv')
        video_numeric = video_metrics.select_dtypes(include='number').columns
        display(video_metrics.style.format({c: '{:.3f}' for c in video_numeric}))
        display(video_null)
        order_table = pd.DataFrame([video_order])
        order_numeric = order_table.select_dtypes(include='number').columns
        display(order_table.style.format({c: '{:.3f}' for c in order_numeric}))
        """
    ),
    code(
        """
        ax = video_metrics.plot(
            x='model', y='AUC_primary', kind='bar', yerr=np.vstack([
                video_metrics.AUC_primary - video_metrics.AUC_primary_ci_low,
                video_metrics.AUC_primary_ci_high - video_metrics.AUC_primary,
            ]), capsize=4, figsize=(9.5, 4.5), color=['#2E86AB','#F18F01','#8E6C8A']
        )
        ax.axhline(.5, color='black', linestyle='--', linewidth=1)
        ax.set_ylim(0, 1.02); ax.set_ylabel('Source-pair clustered AUC')
        ax.set_title('UniqueData: early-live camera continuity vs late-live/replay')
        plt.xticks(rotation=15, ha='right'); plt.tight_layout(); plt.show()
        """
    ),
    md(
        """
        **Interpretation.** This is a feasibility test, not independent device enrollment: each live probe comes from the same video/session as its enrollment segment, whereas the replay probe was recorded by a different device. Aggregate continuity can therefore separate some pairs, but it does not prove that PRNU will generalize across sessions. Capture-recorder connected components remain inside folds. The development set contains too few genuine clips to validate a 5% BPCER operating point, so AUC is primary and thresholded TPR/BPCER are explicitly exploratory.

        Temporal value must be judged by ordered evidence versus a 64-permutation within-clip null. If the ordered interval crosses zero or performance fails to improve, the near-linear motif layer is not supported here. This does not disprove the recurrence engine; it says the current 12-frame PRNU traces and small physical dataset do not justify adding that complexity.
        """
    ),
    md("## Relationship to the prior face/PAD/metadata experiment"),
    code(
        """
        pad_models = pd.read_csv(OLD_PAD / 'model_results.csv')
        pad_loao = pd.read_csv(OLD_PAD / 'leave_one_attack_out.csv')
        pad_gates = pd.read_csv(OLD_PAD / 'research_gates_selected_model.csv')
        signed = pd.read_csv(OLD_PAD / 'signed_manifest_results.csv')
        display(pad_models[['model','AUC','BPCER','print_TPR','replay_TPR','worst_fold_family_TPR']])
        display(pad_loao)
        print('Prior PAD gates passed:', int(pad_gates['pass'].sum()), '/', len(pad_gates))
        display(signed)
        """
    ),
    md(
        """
        The earlier PAD model detects the known replay family reasonably inside the pooled protocol but detects only 10% of screen replays when that family is entirely held out during fitting. PRNU should therefore be fused as a **separate provenance gate**, not relabeled as liveness:

        1. signed manifest + nonce verifies payload integrity/freshness;
        2. acquisition PRNU checks that the submitted bitstream came through the enrolled camera;
        3. face identity checks who is depicted;
        4. PAD/challenge/depth checks whether a live person is physically responding;
        5. inherited residual, moiré, codec, and coordinate-vs-flow coherence provide replay evidence.

        A replay filmed through the enrolled trusted camera can pass steps 1–3 and must be stopped by step 4 or 5. Raw PRNU fingerprints should not be stored in public metadata; bind only an identifier or protected template to signed capture metadata.
        """
    ),
    md("## Decision table"),
    code(
        """
        ordered_row = video_metrics[video_metrics.model.str.contains('ordered')].iloc[0]
        aggregate_row = video_metrics[video_metrics.model.eq('prnu_aggregate')].iloc[0]
        decisions = pd.DataFrame([
            {
                'candidate': 'Empirical condition-number cutoff',
                'evidence': f"CHI severe rank-1 {primary.rank1:.3f} vs NCC {severe.loc['classic_ncc','rank1']:.3f}; 95% delta [{primary.rank1_delta_lo95:.3f}, {primary.rank1_delta_hi95:.3f}]",
                'decision': 'NO-GO as proven improvement; keep for replication'
            },
            {
                'candidate': 'Gaussian heat prior',
                'evidence': f"Exploratory CHI severe rank-1 {gaussian.rank1:.3f}; post-primary comparison",
                'decision': 'PREREGISTER NEXT'
            },
            {
                'candidate': 'Exact G/Bernoulli/Pochhammer symbols',
                'evidence': f"CHI severe rank-1 {exact.rank1:.3f}",
                'decision': 'REJECT as direct codec/PRNU model'
            },
            {
                'candidate': 'Unregularized backward inverse',
                'evidence': f"CHI severe rank-1 {inverse.rank1:.3f}",
                'decision': 'DO NOT USE'
            },
            {
                'candidate': 'Near-linear temporal motifs',
                'evidence': f"Ordered AUC {ordered_row.AUC_primary:.3f}; aggregate AUC {aggregate_row.AUC_primary:.3f}; ordered-minus-null interval in table above",
                'decision': 'NO-GO on current video data'
            },
            {
                'candidate': 'Acquisition PRNU as provenance gate',
                'evidence': f"CHI clean aligned rank-1 {chi_summary['aligned_clean_rank1']:.3f} vs shifted {chi_summary['shifted_clean_rank1']:.3f}",
                'decision': 'GO for larger independent-session validation'
            },
        ])
        display(decisions)
        """
    ),
    md(
        """
        ## What to test next

        The next decisive experiment should be a purpose-built multi-session capture matrix—not more tuning on these test sets.

        1. **Preregister Gaussian vs empirical cutoff vs NCC.** Freeze the severe-condition Gaussian shape from calibration cameras, then test it on at least 20 entirely new physical devices. Primary success: at least +5 rank-1 points or 20% relative EER reduction under compression, clean loss no more than 1 point, device-cluster CI excluding zero.
        2. **Acquire real session separation.** At least two days, two lighting levels, and two scenes per acquisition camera; 20–50 enrollment images or 60+ flat/natural video frames; queries never share a clip/session with enrollment.
        3. **Cross capture/source/display factors.** Record the same source content through multiple capture cameras and multiple displays, plus different source cameras through the same capture camera. This is required to distinguish capture PRNU, inherited source residual, content, display moiré, and codec traces.
        4. **Test dual-coordinate locking.** Compare residual coherence in fixed sensor coordinates with coherence after face/display-plane optical-flow alignment. A genuine capture should emphasize fixed capture coordinates; a replay may show both capture-coordinate and content-aligned residual structure.
        5. **Fuse only after single-channel validation.** Nested, device/display/subject/operator-held-out evaluation of RGB PAD, face, PRNU provenance, dual-layer residuals, and signed nonce metadata. Report worst unseen replay/display/camera performance—not only pooled AUC.
        6. **Red-team counter-forensics.** PRNU transplant, triangle-test detection, stabilization, crop/scale, H.264/H.265 CRF sweeps, low light, motion blur, trusted-camera replay, compromised signer, and frame/order tampering.

        The fastest high-value next step is item 1 on the full held-out PRNU-Bench sensor set or a controlled VISION subset, followed by item 3 with a small physical capture rig.
        """
    ),
    md("## Artifact hashes"),
    code(
        """
        artifact_paths = [
            PROJECT / 'prnu_heat_experiment.py', PROJECT / 'prnu_bench_validation.py',
            PROJECT / 'video_continuity.py', PROJECT / 'temporal_transfer.py',
            CHI / 'chi_summary.json', BENCH / 'summary.json', VIDEO / 'provenance.json',
        ]
        hashes = pd.DataFrame([
            {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
            for path in artifact_paths
        ])
        display(hashes)
        """
    ),
    md(
        """
        ## Final conclusion

        These papers help most as **design constraints**. The backward-heat paper correctly predicts that inversion without an explicit noise/conditioning budget will amplify destroyed channels; that failure is observed directly. Its exact finite-sampling symbols do not transfer to real PRNU degradation. The temporal paper provides an efficient language for predeclared sequence relations, but the current order-aware motifs do not beat their permutation control.

        Keep PRNU in the combined system—but as a protected sensor-provenance factor. The improvement candidate worth a new preregistered experiment is Gaussian/empirical spectral weighting with a hard stability cutoff, followed by fixed-coordinate versus flow-aligned dual-layer evidence around challenge motion. Do not claim better liveness from PRNU alone.
        """
    ),
]

nbf.write(notebook, OUTPUT)
print(OUTPUT)
