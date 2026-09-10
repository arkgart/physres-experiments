from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat as nbf


ROOT = Path("/Users/rick/Downloads/physres2_real_pad")
OUT = Path("/Users/rick/Downloads/PHYSRES2_real_PAD_joint_capture_experiment.ipynb")


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14"},
}

nb["cells"] = [
    md(
        """
        # PHYSRES2 — Real RGB presentation-attack and provenance experiment

        **Executed experiment, not a proposal.** This notebook tests the next recommended stage on real data: genuine face captures versus physical print and screen-replay attacks, temporal/relationship evidence, image fingerprinting, face identity consistency, metadata confounds, benign recompression, and signed manifest/nonce behavior.

        The decisive result is a **partial success with important failures**. Multi-frame and ordered temporal features are tested against matched ablations, but the system is not deployment-ready. The executed tables below calculate every headline from the current code and data; no result is copied from a prior run. Cryptographic binding stops stale/tampered payloads, but—as expected—does not establish liveness under a compromised signer or an honestly signed physical replay.

        **Scope boundary:** this is the real-RGB-PAD phase of the proposed joint-capture experiment. It does **not** validate depth, IMU, synchronized audio, raw-sensor PRNU, hardware-backed keys, fresh-nonce relay resistance, or a single purpose-built capture rig. Those require new physical acquisition, consenting participants, and controlled hardware.
        """
    ),
    md(
        """
        ## Data, terms, and provenance

        Two independently collected real datasets are used:

        1. **UniqueData sample** — 30 prompted head-motion genuine videos and 30 one-to-one source-linked screen-replay recordings. The dataset cards state CC BY-NC-ND 4.0. The genuine and replay samples include capture/playback device metadata. The replay recorder's `worker_id` is not the displayed subject identity: `live_video_id` is the live/replay pairing key, and displayed `subject_id` is looked up from the paired genuine row's worker ID. These are not randomized or freshness-bound challenge sessions.
        2. **NUAA Photograph Imposter Database** — the downloaded official raw archive contains 5,105 genuine and 7,509 physical-print frames. The author-hosted terms restrict it to non-commercial research and prohibit redistribution. For a common-identity comparison this analysis retains 14 identities having both classes: 4,633 genuine plus 7,041 print frames, reconstructed into 24 genuine and 113 attack **condition-defined pseudo-sequences** by `ID_glasses_position_session`. That grouping follows the documented filename fields, but the official README does not certify each prefix as a distinct physical capture.

        Local raw files are deliberately **not embedded** in this notebook. The notebook records archive hashes and references the source cards. Do not redistribute the datasets.

        Sources: [UniqueData genuine sample](https://huggingface.co/datasets/UniqueData/anti-spoofing_Real), [UniqueData replay sample](https://huggingface.co/datasets/UniqueData/anti-spoofing_replay), [NUAA official database page](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/NUAAImposterDB_download.html), and the [Idiap Replay-Attack protocol description](https://www.idiap.ch/en/scientific-research/data/replayattack) used to motivate attack-family reporting.

        Archive SHA-256:

        - UniqueData genuine: `296513759cffa3747907610b3800bb1951c57f17975049b44ce1893cc1c8481b`
        - UniqueData replay: `a84ba26ca6363b193388e19f7ecb83790d901095c8dc5a13728d73050107953b`
        - NUAA raw archive: `08aa6089618fdd355b9e574a07d30de5aa9580d9317a2367fbd96096a5911c74`
        - VGGFace2 FaceNet checkpoint: `281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b`

        FaceNet weight source: [facenet-pytorch v2.2.9 release](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt).
        """
    ),
    code(
        """
        from pathlib import Path
        import json, sys, warnings
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display, Markdown

        ROOT = Path('/Users/rick/Downloads/physres2_real_pad')
        sys.path.insert(0, str(ROOT / 'src'))
        sys.path.insert(0, str(ROOT / 'vendor'))
        from pad_experiment import *

        pd.set_option('display.max_columns', 30)
        pd.set_option('display.precision', 4)
        plt.style.use('seaborn-v0_8-whitegrid')
        print('Seed:', SEED, '| frames per sequence:', N_FRAMES, '| working size:', FRAME_SIZE)
        """
    ),
    md(
        """
        ## Predeclared evaluation protocol

        - **Unit:** one video or NUAA condition-defined pseudo-sequence. Frames never become independent train/test rows.
        - **Lineage:** all presentations for a source identity remain in one of five outer folds. No source identity crosses train, development, and test.
        - **Sampling:** 16 ordered frames from the central 80% of each sequence; aspect ratio is preserved by letterboxing.
        - **Threshold:** the 95th percentile (`method='higher'`) of development bona-fide attack scores, targeting a 5% development BPCER. Higher score means “attack.”
        - **Fitting weights:** dataset×family cells receive equal total weight, and independent displayed-source groups receive equal weight within each cell, so identities with more NUAA pseudo-sequences do not dominate fitting.
        - **Model selection:** per outer fold, choose among single-still, multi-frame-static, temporal, and relationship models using development worst-family TPR, then development AUC. Test data never selects the model.
        - **Uncertainty:** 2,000 deterministic source-cluster bootstrap replicates, stratified by corpus. Every video/pseudo-sequence for a selected source is resampled together. These intervals condition on the fitted folds and locked thresholds; they do not rerun model selection or resample development sources, so they understate full protocol uncertainty.
        - **Strict generalization:** leave print out during fitting and test print; leave screen replay out during fitting and test screen replay.
        - **Controls:** metadata-only classifier, full-frame versus center crop, uniform JPEG Q70 recompression, face identity linkage, pHash source linkage, and cryptographic tamper scenarios.

        This is **exploratory**: 54 bona-fide decision units come from 44 independent source identities total (30 UniqueData and 14 NUAA), and there are only 30 screen replays. Confidence intervals are therefore wide; raw point estimates are not certification evidence. The analysis pools NUAA's official train/test file lists and applies a custom five-fold identity-clustered cross-validation—it is not an official NUAA benchmark result.
        """
    ),
    code(
        """
        manifest = build_manifest()
        summary = manifest.groupby(['dataset', 'attack_family']).agg(
            sequences=('clip_id', 'size'), sources=('source_id', 'nunique')
        )
        display(summary)
        fold_balance = manifest.groupby(['dataset', 'fold']).agg(
            sequences=('clip_id', 'size'), sources=('source_id', 'nunique')
        )
        display(fold_balance)

        # Hard leakage assertions.
        assert manifest.groupby('source_id')['fold'].nunique().max() == 1
        assert manifest.groupby('subject_id')['fold'].nunique().max() == 1
        assert manifest.groupby(['dataset', 'subject_id'])['source_id'].nunique().max() == 1
        assert not manifest['clip_id'].duplicated().any()
        assert manifest.groupby(['dataset', 'source_id'])['label'].nunique().min() == 2
        exact_hash_sources = {}
        for _, row in manifest.iterrows():
            paths = [Path(row.path)] if row.kind == 'video' else [Path(x) for x in json.loads(row.sequence_paths)]
            for path in paths:
                exact_hash_sources.setdefault(sha256_file(path), set()).add(row.source_id)
        cross_source_exact_duplicates = sum(len(sources) > 1 for sources in exact_hash_sources.values())
        assert cross_source_exact_duplicates == 0
        print(f"Manifest: {len(manifest)} decision units, {manifest.source_id.nunique()} displayed-source groups; displayed-source/lineage split assertions PASS.")
        print('Exact cross-source file/frame duplicate hashes:', cross_source_exact_duplicates, '(near-duplicate search not performed)')
        print('Not device-disjoint: NUAA uses one webcam and one replay recorder/device combination repeats across folds.')
        """
    ),
    md(
        """
        ## Feature families and hypotheses

        All visual classifiers use standardized L2 logistic regression (`C=0.1`) and identical outer folds.

        - **Still center/full:** one middle frame; color, HSV, gradients, blur/high-pass energy, local binary patterns, DCT radial energy, and channel correlation.
        - **Multi-static:** mean and standard deviation of the still features across 16 frames, ignoring order.
        - **Temporal:** multi-static plus adjacent-frame differences, temporal texture correlation, high-pass residual correlation, center/background motion ratio, temporal variance, RGB/chrominance traces, autocorrelation, and aliasing-periodicity proxies. These are not claimed to directly measure display refresh.
        - **Relationship:** explicit center/full differences, absolute differences, and products, testing whether evidence is localized to the face-like center or shared with a presentation surface.
        - **Metadata control:** duration, dimensions, frame rate, file size, aspect ratio, pixel count, and sequence length. It is intentionally excluded from the visual model. This control omits codec, extension, dataset/path, capture device, and playback device, so its AUC is a **lower bound** on metadata separability. Letterboxing also leaves aspect-ratio/content geometry visible to the visual models.

        A simple center crop is used rather than claiming a perfect facial crop. FaceNet uses MTCNN separately for the identity-only analysis and reports detection coverage.
        """
    ),
    code(
        """
        bundles, feature_names, phashes, decoded_meta = extract_features(manifest)
        add_metadata_features(manifest, bundles, feature_names, decoded_meta)
        print('Feature matrices:', {k: v.shape for k, v in bundles.items()})
        print('Decode coverage:', f"{decoded_meta.decode_ok.mean():.1%}")
        assert decoded_meta.decode_ok.all()
        assert all(np.isfinite(v).all() for k, v in bundles.items() if k != 'metadata')
        assert not np.isinf(bundles['metadata']).any()  # missing FPS is intentionally imputed within folds
        """
    ),
    md("## Real PAD results — fixed ablations and development-selected model"),
    code(
        """
        model_table, predictions, fitted_models = evaluate_all_models(manifest, bundles)
        selected_pred, selections = development_selected_visual_model(manifest, bundles)
        selected_summary = summarize_predictions(selected_pred)
        selected_macro = summarize_source_macro(selected_pred)
        display(model_table.style.format({c: '{:.3f}' for c in model_table.columns if c != 'model'}))
        display(selections)

        headline = pd.DataFrame([{
            'AUC': selected_summary['auc'],
            'pAUC@5%': selected_summary['pauc_5pct'],
            'BPCER': selected_summary['bpcer'],
            'attack_TPR': selected_summary['attack_tpr'],
            'print_TPR': selected_summary['family_tpr']['print'],
            'screen_replay_TPR': selected_summary['family_tpr']['screen_replay'],
            'worst_fold/family_TPR': selected_summary['worst_fold_family_tpr'],
        }], index=['development-selected visual model'])
        display(headline.style.format('{:.3f}'))
        macro_table = pd.DataFrame([{
            'BPCER source-macro': selected_macro['bpcer_source_macro'],
            'attack TPR source+family macro': selected_macro['attack_tpr_source_family_macro'],
            'print TPR source-macro': selected_macro['family_tpr_source_macro']['print'],
            'screen replay TPR source-macro': selected_macro['family_tpr_source_macro']['screen_replay'],
        }], index=['equal source/family weighting'])
        display(macro_table.style.format('{:.3f}'))
        """
    ),
    code(
        """
        plot = model_table.set_index('model')[['BPCER', 'print_TPR', 'replay_TPR']]
        ax = plot.plot(kind='bar', figsize=(11, 4.5), color=['#D1495B', '#2E86AB', '#F18F01'])
        ax.axhline(.05, color='#D1495B', linestyle='--', linewidth=1, label='5% BPCER target')
        ax.set_ylim(0, 1.05); ax.set_ylabel('Rate'); ax.set_title('Real PAD: false alarms and attack-family detection')
        ax.legend(ncol=4, loc='upper left'); plt.xticks(rotation=25, ha='right'); plt.tight_layout(); plt.show()
        """
    ),
    md(
        """
        **Interpretation.** Read the fixed-ablation table as association within these datasets, not causal proof of liveness. `temporal` versus `multi_static` holds the center crop and 16 sampled frames fixed while adding ordered temporal features; `multi_static` versus `still_center` separately measures the effect of aggregating multiple frames. The relationship bundle additionally changes the spatial evidence available. Sequence-micro and equal-source/family-macro results are both shown because NUAA contributes more print pseudo-sequences per identity; source/family-macro attack TPR is the primary weighting. The worst fold/family result is shown explicitly because an aggregate can hide unstable source-group generalization.
        """
    ),
    md("## Cluster-bootstrap uncertainty"),
    code(
        """
        selected_boot = cluster_bootstrap(selected_pred, n_boot=2000, seed=SEED + 1)
        ci_rows = []
        estimate_lookup = {
            'bpcer_source_macro': selected_macro['bpcer_source_macro'],
            'attack_tpr_source_family_macro': selected_macro['attack_tpr_source_family_macro'],
            'worst_family_tpr_source_macro': selected_macro['worst_family_tpr_source_macro'],
            'tpr_source_macro_print': selected_macro['family_tpr_source_macro']['print'],
            'tpr_source_macro_screen_replay': selected_macro['family_tpr_source_macro']['screen_replay'],
            'auc': selected_summary['auc'],
        }
        for metric, estimate in estimate_lookup.items():
            lo, hi = bootstrap_interval(selected_boot[metric])
            ci_rows.append({'metric': metric, 'estimate': estimate, '95% low': lo, '95% high': hi})
        ci_table = pd.DataFrame(ci_rows)
        display(ci_table.style.format({c: '{:.3f}' for c in ['estimate', '95% low', '95% high']}))

        paired_temporal_increment = paired_cluster_bootstrap_difference(
            predictions['temporal'], predictions['multi_static'], n_boot=5000, seed=SEED + 2
        )
        paired_multiframe_increment = paired_cluster_bootstrap_difference(
            predictions['multi_static'], predictions['still_center'], n_boot=5000, seed=SEED + 3
        )
        paired_rows = []
        for comparison, samples in [
            ('temporal minus multi_static (ordered-feature increment)', paired_temporal_increment),
            ('multi_static minus still_center (multi-frame increment)', paired_multiframe_increment),
        ]:
            for metric in samples.columns:
                lo, hi = bootstrap_interval(samples[metric])
                paired_rows.append({'comparison': comparison, 'metric': metric,
                                    'mean difference': samples[metric].mean(),
                                    '95% low': lo, '95% high': hi})
        display(pd.DataFrame(paired_rows).style.format({c:'{:.3f}' for c in ['mean difference','95% low','95% high']}))
        """
    ),
    md(
        """
        These are **conditional** source-cluster intervals: they preserve corpus strata but keep the fitted outer-fold models, development selections, and thresholds fixed. They do not quantify the full nested protocol uncertainty. The paired ablation differences use identical resampled sources and are likewise conditional. With just 30 independent replay sources and 44 total displayed-source groups, this is a feasibility result, not a production guarantee.
        """
    ),
    md("## Strict leave-one-attack-family-out test"),
    code(
        """
        loao, loao_predictions = evaluate_unseen_families(manifest, bundles['relationship'])
        display(loao.style.format({c: '{:.3f}' for c in ['AUC', 'BPCER', 'held_family_TPR', 'worst_fold_TPR']}))
        """
    ),
    md(
        """
        This is the strictest generalization check. If one held-out family is near chance or rarely detected, the model is learning attack-family-specific evidence; it is **not** a demonstrated general anomaly detector for arbitrary future attacks. The executed table above is authoritative.
        """
    ),
    md("## Metadata and benign recompression controls"),
    code(
        """
        jpeg_table, jpeg_pred = evaluate_selected_jpeg_sensitivity(manifest, bundles, selections)
        display(jpeg_table.style.format({c: '{:.3f}' for c in jpeg_table.columns if c != 'condition'}))
        metadata_summary = summarize_predictions(predictions['metadata'])
        print('Metadata-only AUC:', f"{metadata_summary['auc']:.3f}")
        print('Metadata-only BPCER / attack TPR:', f"{metadata_summary['bpcer']:.3f}", '/', f"{metadata_summary['attack_tpr']:.3f}")
        """
    ),
    md(
        """
        The metadata-only control exceeds the 0.65 confound flag. Because it omits several easy fields, the observed AUC is only a lower bound on corpus separability. Although metadata is excluded from visual fitting, the two corpora have different capture pipelines and content; a visual model can still exploit related codec/camera artifacts. The clean-versus-JPEG table applies the same development-selected fold model and threshold to uniformly recompressed Q70 frames. This is why cross-dataset success must not be described as causal liveness detection.
        """
    ),
    md("## Image fingerprinting: source linkage across replay"),
    code(
        """
        fp_pairs, fp_retrieval, fp_summary = fingerprint_linkage(manifest, phashes)
        display(pd.DataFrame([fp_summary]).T.rename(columns={0: 'value'}).style.format('{:.3f}'))
        """
    ),
    md(
        """
        The 63-bit DCT perceptual fingerprint table reports both thresholded six-source outer-fold evaluation and operational rank-1 retrieval against the full 30-source gallery. This is useful for **known-content replay detection** or forensic tracing, not stand-alone liveness: novel replays without an enrolled source fingerprint remain unlinked. Similar fingerprints can also reflect shared backgrounds/capture conditions rather than identity.
        """
    ),
    md("## Face identity: useful for authentication, insufficient for liveness"),
    code(
        """
        embedding_meta, face_embeddings = extract_face_embeddings(manifest)
        face_pairs, face_retrieval, face_summary = face_identity_linkage(
            manifest, embedding_meta, face_embeddings
        )
        display(pd.DataFrame([face_summary]).T.rename(columns={0: 'value'}).style.format('{:.3f}'))
        """
    ),
    md(
        """
        Frozen VGGFace2 FaceNet results report both six-person outer-fold retrieval and full 30-person gallery retrieval. This is exactly the security distinction: **identity evidence survives the attack**. Face matching can confirm whose face is shown, but cannot determine that the person is physically present. MTCNN detection coverage and fallback use are reported above.
        """
    ),
    md("## Signed hash/metadata/nonce entanglement on real files"),
    code(
        """
        crypto_summary, crypto_meta = signed_manifest_protocol_test(manifest, selected_pred)
        display(crypto_summary.style.format({c: '{:.3f}' for c in ['crypto_detected', 'pad_detected', 'combined_detected']}))
        print(crypto_meta)
        """
    ),
    md(
        """
        Ed25519 signatures bind a current nonce, the real clip's SHA-256, a source ID, and ordered SHA-256 hashes recomputed from the 16 decoded frame arrays. Verification checks the signature, nonce, whole-file hash, and ordered frame hashes. The protocol tests detect stale signed bitstreams, metadata transplant, frame-order tampering, and edits after signing. (The whole-file hash alone also changes under any bitstream edit.) They do **not** solve two distinct threats:

        - A **trusted camera honestly records a screen replay**: provenance is valid, liveness is false, so PAD remains the deciding layer.
        - A **compromised signer signs fresh replay content**: all cryptographic checks pass; PAD again supplies only its empirically measured replay detection rate.

        This uses a software-held key for testability, not a hardware secure element and not C2PA conformance. The cryptographic scenarios are protocol mutation tests over real file/frame hashes, not newly recorded nonce-response sessions. The verifier does not enforce an external expected source or clip identity beyond signed-field integrity; a production verifier must bind those claims to policy/enrollment state.
        """
    ),
    md("## Predeclared research gates"),
    code(
        """
        # Gates apply to the development-selected visual system. Rebuild the
        # table here because the reusable helper evaluates the fixed relationship model.
        live = selected_pred[selected_pred.label == 0]
        sequence_bpcer_cp = clopper_pearson(int(live.pred_attack.sum()), len(live))
        bpcer_macro_lo, bpcer_macro_hi = bootstrap_interval(selected_boot['bpcer_source_macro'])
        wf_lo, wf_hi = bootstrap_interval(selected_boot['worst_family_tpr_source_macro'])
        replay = selected_pred[selected_pred.attack_family == 'screen_replay']
        replay_cp = clopper_pearson(int(replay.pred_attack.sum()), len(replay))
        conservative_worst_lower = min(wf_lo, replay_cp[0])
        clean_tpr = float(jpeg_table.loc[jpeg_table.condition == 'clean', 'attack_TPR'].iloc[0])
        jpeg_tpr = float(jpeg_table.loc[jpeg_table.condition == 'uniform_JPEG_Q70', 'attack_TPR'].iloc[0])
        gates = pd.DataFrame([
            ('Source-macro BPCER <= 5%', selected_macro['bpcer_source_macro'] <= .05, selected_macro['bpcer_source_macro'], '<= 0.05'),
            ('Conditional source-macro BPCER 95% upper <= 10%', bpcer_macro_hi <= .10, bpcer_macro_hi, '<= 0.10'),
            ('Worst-family source-macro TPR >= 80%', selected_macro['worst_family_tpr_source_macro'] >= .80, selected_macro['worst_family_tpr_source_macro'], '>= 0.80'),
            ('Conservative worst-family 95% lower >= 60%', conservative_worst_lower >= .60, conservative_worst_lower, '>= 0.60'),
            ('Worst fold/family TPR >= 60%', selected_summary['worst_fold_family_tpr'] >= .60, selected_summary['worst_fold_family_tpr'], '>= 0.60'),
            ('LOAO worst-family TPR >= 50%', loao.held_family_TPR.min() >= .50, loao.held_family_TPR.min(), '>= 0.50'),
            ('Decode coverage >= 95%', decoded_meta.decode_ok.mean() >= .95, decoded_meta.decode_ok.mean(), '>= 0.95'),
            ('Metadata-only AUC <= 0.65', metadata_summary['auc'] <= .65, metadata_summary['auc'], '<= 0.65'),
            ('Uniform JPEG TPR loss <= 15 points', clean_tpr - jpeg_tpr <= .15, clean_tpr - jpeg_tpr, '<= 0.15'),
        ], columns=['gate', 'pass', 'observed', 'criterion'])
        display(gates.style.map(lambda x: 'background:#d8f3dc' if x is True else ('background:#ffd6d6' if x is False else ''), subset=['pass']).format({'observed':'{:.3f}'}))
        print(f"Passed {int(gates['pass'].sum())} of {len(gates)} gates.")
        print('Secondary sequence-level exact BPCER interval:', sequence_bpcer_cp)
        print(f"Secondary replay {int(replay.pred_attack.sum())}/{len(replay)} exact detection interval:", replay_cp)
        """
    ),
    md(
        """
        ## Verdict and best result

        **Best defensible result:** the matched paired tables isolate (a) adding ordered temporal features to a 16-frame center-view aggregate and (b) adding multi-frame aggregation to a single center still. Their conditional source-bootstrap intervals quantify within-benchmark associations, not the uncertainty of the full nested selection procedure. The source/family-macro table is the primary performance summary and the sequence-micro table is secondary. pHash and face embeddings add distinct information: pHash can trace known replay content, while face matching confirms identity but cannot confer liveness. Signed content/metadata/nonce entanglement reliably catches tampering and staleness when the signing key is trusted.

        **Decision:** determine the research-gate outcome from the executed table above; unless every deployment-critical gate passes, this remains **NO-GO for deployment**. Only two attack families were tested, corpus metadata is separable, and there is no enrolled-device or open-set-camera result, device/operator-disjoint split, additive-versus-relationship score-fusion test, calibration analysis, attack-instrument holdout, or broad benign-transform suite. A high pooled AUC cannot override those scope failures.

        ### What to collect next to complete the original joint-capture test

        Use one purpose-built, consented corpus so every modality describes the same event:

        - 8–10 capture devices, at least 20 participants, 2–3 sessions, 5 clips/person/session;
        - randomized spoken phrase plus prompted head motion; record RGB burst/video, synchronized audio, IMU, and depth where present;
        - hardware-backed signature over nonce, device key ID, timestamps, ordered raw/minimally processed frame hashes, and sensor streams;
        - genuine, print, phone/tablet/monitor replay, face swap, PRNU transplant, metadata/manifest transplant, stale replay, fresh-nonce relay, compromised key, coordinated attacks, and benign edits;
        - predeclared subject-, session-, and device-disjoint folds plus leave-one-attack-family-out evaluation.

        That experiment can directly test sensor synchrony, raw fingerprinting, secure freshness, and compromised-key recovery. Public RGB PAD samples cannot.
        """
    ),
    md("## Reproducibility artifacts"),
    code(
        """
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(ARTIFACTS / 'manifest.csv', index=False)
        model_table.to_csv(ARTIFACTS / 'model_results.csv', index=False)
        pd.concat(predictions.values(), ignore_index=True).to_csv(
            ARTIFACTS / 'fixed_ablation_oof_predictions.csv', index=False
        )
        selected_pred.to_csv(ARTIFACTS / 'dev_selected_predictions.csv', index=False)
        selections.to_csv(ARTIFACTS / 'dev_model_selections.csv', index=False)
        selected_boot.to_csv(ARTIFACTS / 'dev_selected_bootstrap.csv', index=False)
        paired_temporal_increment.to_csv(ARTIFACTS / 'paired_temporal_increment_bootstrap.csv', index=False)
        paired_multiframe_increment.to_csv(ARTIFACTS / 'paired_multiframe_increment_bootstrap.csv', index=False)
        loao.to_csv(ARTIFACTS / 'leave_one_attack_out.csv', index=False)
        pd.concat(loao_predictions.values(), ignore_index=True).to_csv(
            ARTIFACTS / 'loao_oof_predictions.csv', index=False
        )
        jpeg_table.to_csv(ARTIFACTS / 'jpeg_sensitivity.csv', index=False)
        jpeg_pred.to_csv(ARTIFACTS / 'jpeg_oof_predictions.csv', index=False)
        fp_pairs.to_csv(ARTIFACTS / 'fingerprint_pairs.csv', index=False)
        fp_retrieval.to_csv(ARTIFACTS / 'fingerprint_retrieval.csv', index=False)
        (ARTIFACTS / 'fingerprint_summary.json').write_text(json.dumps(fp_summary, indent=2))
        face_pairs.to_csv(ARTIFACTS / 'face_identity_pairs.csv', index=False)
        face_retrieval.to_csv(ARTIFACTS / 'face_identity_retrieval.csv', index=False)
        (ARTIFACTS / 'face_identity_summary.json').write_text(json.dumps(face_summary, indent=2))
        crypto_summary.to_csv(ARTIFACTS / 'signed_manifest_results.csv', index=False)
        gates.to_csv(ARTIFACTS / 'research_gates_selected_model.csv', index=False)

        authoritative_artifacts = [
            '20180402-114759-vggface2.pt',
            'decoded_metadata_v3.csv',
            'dev_model_selections.csv',
            'dev_selected_bootstrap.csv',
            'dev_selected_predictions.csv',
            'face_identity_pairs.csv',
            'face_identity_retrieval.csv',
            'face_identity_summary.json',
            'facenet_cache_meta.json',
            'facenet_embedding_manifest.csv',
            'facenet_embeddings.npy',
            'feature_cache_meta_v3.json',
            'feature_names_v3.json',
            'features_v3.npz',
            'fixed_ablation_oof_predictions.csv',
            'fingerprint_pairs.csv',
            'fingerprint_retrieval.csv',
            'fingerprint_summary.json',
            'jpeg70_features_v3.npz',
            'jpeg_oof_predictions.csv',
            'jpeg_sensitivity.csv',
            'leave_one_attack_out.csv',
            'loao_oof_predictions.csv',
            'manifest.csv',
            'model_results.csv',
            'paired_multiframe_increment_bootstrap.csv',
            'paired_temporal_increment_bootstrap.csv',
            'phashes_v3.npy',
            'research_gates_selected_model.csv',
            'signed_manifest_results.csv',
        ]
        artifact_sha256 = {
            name: sha256_file(ARTIFACTS / name)
            for name in authoritative_artifacts
        }

        provenance = {
            'seed': SEED,
            'frames_per_sequence': N_FRAMES,
            'frame_size': FRAME_SIZE,
            'archives': {
                'unique_live': sha256_file(DATA / 'live_videos.tar.gz'),
                'unique_replay': sha256_file(DATA / 'replay_videos.tar.gz'),
                'nuaa_raw': sha256_file(DATA / 'NUAAImposterDB_raw.zip'),
                'facenet_vggface2': sha256_file(ARTIFACTS / '20180402-114759-vggface2.pt'),
            },
            'n_decision_units': len(manifest),
            'n_source_groups': int(manifest.source_id.nunique()),
            'scope': 'real RGB PAD plus software cryptographic protocol tests; not hardware joint capture',
            'analysis_code_sha256': sha256_file(ROOT / 'src' / 'pad_experiment.py'),
            'notebook_builder_sha256': sha256_file(ROOT / 'src' / 'build_notebook.py'),
            'cache_note': 'Feature and FaceNet caches validate analysis-code, archive/checkpoint, parameters, and clip-order hashes before reuse.',
            'authoritative_artifacts': authoritative_artifacts + ['provenance.json'],
            # provenance.json cannot recursively hash itself; all other
            # authoritative outputs have full, machine-readable digests here.
            'artifact_sha256': artifact_sha256,
        }
        (ARTIFACTS / 'provenance.json').write_text(json.dumps(provenance, indent=2))
        inventory = []
        for name in authoritative_artifacts + ['provenance.json']:
            path = ARTIFACTS / name
            assert path.is_file(), f'Missing authoritative artifact: {name}'
            inventory.append({'artifact': name, 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
        display(pd.DataFrame(inventory))
        legacy_dir = ARTIFACTS / 'legacy_pre_audit_20260812'
        if legacy_dir.exists():
            print('Superseded files are isolated in legacy_pre_audit_20260812 and excluded from this authoritative inventory.')
        print('Privacy: FaceNet embeddings are biometric templates; pHashes, feature arrays, and subject/operator IDs may also be linkable. Do not redistribute derived artifacts without confirming source terms, consent, privacy basis, and applicable law.')
        print('All notebook assertions and exports completed.')
        """
    ),
]

nbf.write(nb, OUT)
print(OUT)
