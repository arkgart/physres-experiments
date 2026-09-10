#!/usr/bin/env python3
"""Build the executable PHYSRES8 readiness/report notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "PHYSRES8_prospective_registered_zero_lag_readiness.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    markdown(
        r"""
# PHYSRES8 prospective registered zero-lag PRNU

## Executed software-readiness report and frozen physical-test plan

**Current scientific status: `SOFTWARE_READY_AWAITING_PHYSICAL_CAPTURE`.**

This notebook does **not** report a new-camera result. It executes the registration, manifest, leakage, and pair-level inference code on synthetic/control inputs, then states exactly what physical data remain required. Synthetic values below validate code behavior only and must not be cited as empirical PRNU performance.

The experiment tests one Session-A still fingerprint against Session-B native video on new physical devices with visible-target still/video registration, direct zero-lag NCC, a nonwrapping spatial-shift control, pair-exclusive physical displays, and sealed pair-level inference.
"""
    ),
    code(
        r"""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from IPython.display import display, Markdown

ROOT = Path('/Users/rick/Downloads/physres8_prospective_zero_lag')
ARTIFACTS = ROOT / 'artifacts'
assert ROOT.is_dir()

commands = [
    [sys.executable, str(ROOT / 'generate_package.py')],
    [sys.executable, str(ROOT / 'registration.py'), '--self-test', '--output-json', str(ARTIFACTS / 'registration_self_test.json')],
    [sys.executable, str(ROOT / 'prnu_extractor.py'), '--self-test', '--output-json', str(ARTIFACTS / 'extractor_self_test.json')],
    [sys.executable, str(ROOT / 'physical_scorer.py'), '--self-test', '--output-json', str(ARTIFACTS / 'physical_scorer_self_test.json')],
    [sys.executable, str(ROOT / 'validate_package.py'), '--output-json', str(ARTIFACTS / 'readiness_report.json')],
    [sys.executable, str(ROOT / 'analyze_results.py'), '--self-test', '--output-json', str(ARTIFACTS / 'analysis_self_test.json')],
    [sys.executable, str(ROOT / 'software_snapshot.py')],
]

run_log = []
for command in commands:
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
    run_log.append({'program': Path(command[1]).name, 'return_code': completed.returncode})

pd.DataFrame(run_log)
"""
    ),
    code(
        r"""
registration = json.loads((ARTIFACTS / 'registration_self_test.json').read_text())
readiness = json.loads((ARTIFACTS / 'readiness_report.json').read_text())
analysis_test = json.loads((ARTIFACTS / 'analysis_self_test.json').read_text())
extractor_test = json.loads((ARTIFACTS / 'extractor_self_test.json').read_text())
physical_scorer_test = json.loads((ARTIFACTS / 'physical_scorer_self_test.json').read_text())
template_summary = json.loads((ROOT / 'templates' / 'template_summary.json').read_text())
snapshot = json.loads((ARTIFACTS / 'software_snapshot.json').read_text())

assert registration['status'] == 'PASS'
assert analysis_test['status'] == 'PASS_SYNTHETIC_ANALYSIS_SELF_TEST'
assert extractor_test['status'] == 'PASS'
assert physical_scorer_test['status'] == 'PASS'
assert readiness['status'] == 'SOFTWARE_READY_AWAITING_PHYSICAL_CAPTURE'
assert readiness['schema_valid'] is True
assert readiness['physical_ready'] is False

display(Markdown(
    f"### Outcome\n\n"
    f"- Registration/control software: **{registration['status']}**\n"
    f"- PRNU extractor and manifest-driven scorer: **{extractor_test['status']} / {physical_scorer_test['status']}**\n"
    f"- Manifest/leakage audit: **{readiness['counts']['checks_passed']} passed, "
    f"{readiness['counts']['checks_failed']} failed, {readiness['counts']['checks_pending']} pending**\n"
    f"- Pair-level analysis self-test: **{analysis_test['status']}**\n"
    f"- Physical experiment: **{readiness['status']}**"
))
"""
    ),
    markdown(
        r"""
## Design frozen in the package

The development cohort has five same-model pairs (10 cameras). After development-only tuning and a signed freeze, the sealed cohort has ten same-model pairs (20 entirely new camera units). Five sealed pairs use model families represented in development and five use unseen model families.

Each pair has its own three subjects, two operators, LCD, OLED, locations, content, and raw storage. The inferential unit is the **physical same-model pair**, not a frame, clip, face, or display repetition.
"""
    ),
    code(
        r"""
design = pd.DataFrame([
    {'cohort': 'Development', 'physical cameras': 10, 'same-model pairs': 5,
     'planned files': template_summary['planned_physical_files']['dev'],
     'native probe clips': template_summary['planned_probe_clips']['dev'],
     'primary trials': template_summary['planned_primary_trials']['dev']},
    {'cohort': 'Sealed test', 'physical cameras': 20, 'same-model pairs': 10,
     'planned files': template_summary['planned_physical_files']['sealed_test'],
     'native probe clips': template_summary['planned_probe_clips']['sealed_test'],
     'primary trials': template_summary['planned_primary_trials']['sealed_test']},
])
display(design.style.hide(axis='index'))
"""
    ),
    markdown(
        r"""
## Frozen RGB-only registration and controls

Registration detects four visible colored fiducials in three Session-A still/video calibration replicates and estimates one orientation-preserving similarity map per device and stabilization mode. The map is estimated without PRNU, faces, labels, or probes. The gallery fingerprint is warped once, hashed, and reused unchanged for every Session-B comparison.

Sixteen fixed video times (`2.0, 2.5, …, 9.5 s`) are scored at exactly offset `(0,0)`. NCCs are Fisher-averaged. No shift/scale/rotation search, PCE peak, optical flow, best frame, or Session-B refit is permitted. The primary spatial null is a fixed nonwrapping `(y=73, x=101)` shift on identical support.
"""
    ),
    code(
        r"""
registration_metrics = pd.DataFrame([
    {'software test metric': 'Registered aggregate zero-lag NCC', 'value': registration['registered_zero_lag_ncc']},
    {'software test metric': 'Unregistered center-crop NCC', 'value': registration['unregistered_center_crop_ncc']},
    {'software test metric': 'Fixed nonwrapping shift NCC', 'value': registration['fixed_nonwrapping_shift_ncc']},
    {'software test metric': 'Registered 16-frame Fisher-mean NCC', 'value': registration['registered_16_frame_fisher_mean_ncc']},
    {'software test metric': 'Unregistered 16-frame Fisher-mean NCC', 'value': registration['unregistered_16_frame_fisher_mean_ncc']},
    {'software test metric': 'Shift 16-frame Fisher-mean NCC', 'value': registration['shift_16_frame_fisher_mean_ncc']},
    {'software test metric': 'Max transform-matrix absolute error', 'value': registration['max_abs_matrix_error']},
])
display(Markdown('**Synthetic geometry/control input only — not a camera dataset.**'))
display(registration_metrics.style.hide(axis='index').format({'value': '{:.6f}'}))

assert registration['missing_marker_rejected'] is True
assert registration['diagnostics']['passed_geometry_gate'] is True
assert registration['diagnostics']['passed_overlap_gate'] is True
assert registration['registered_16_frame_fisher_mean_ncc'] > 0.50
assert abs(registration['shift_16_frame_fisher_mean_ncc']) < 0.10
"""
    ),
    markdown(
        r"""
## Manifest and independence audit

The validator distinguishes the claimed/source camera from the device that physically recorded a file, follows every live→display→mate-recorder replay lineage, and checks that pair assets do not connect otherwise independent units. Original native files, derived artifacts, registration attempts, and result scores use separate manifests.
"""
    ),
    code(
        r"""
check_frame = pd.DataFrame(readiness['checks'])
display(check_frame.groupby('status', as_index=False).size().style.hide(axis='index'))
display(check_frame.loc[check_frame['status'] == 'PENDING', ['name', 'details']].style.hide(axis='index'))

assert not (check_frame['status'] == 'FAIL').any()
"""
    ),
    code(
        r"""
plan = pd.read_csv(ROOT / 'templates' / 'capture_plan.csv')
matrix = (
    plan.groupby(['split', 'media_role']).size().rename('files')
    .reset_index().pivot(index='media_role', columns='split', values='files').fillna(0).astype(int)
)
matrix['total'] = matrix.sum(axis=1)
display(matrix)
"""
    ),
    markdown(
        r"""
## Confirmatory result definition

The primary condition is native, normal-light (`500±50 lux`), EIS-off video. For target device `d` and subject `s`:

`margin(d,s) = registered NCC(live d,s) − mean[NCC(LCD replay), NCC(OLED replay)]`

Subjects are averaged within camera, cameras within same-model pair, then the ten sealed pairs. Inference uses exactly 20,000 deterministic pair-bootstrap draws and all `2^10 = 1,024` exact pair-level sign assignments.

Promotion requires registered AUC ≥ 0.80; its 95% lower bound > 0.50; the pair-margin lower bound > 0; and registered-minus-shift AUC and margin lower bounds > 0. A registration-improvement claim additionally requires registered-minus-unregistered ΔAUC ≥ 0.03 with lower bound > 0.
"""
    ),
    code(
        r"""
synthetic_inference = pd.DataFrame([
    {'analysis-code self-test': 'Registered AUC', 'value': analysis_test['estimates']['auc_registered']},
    {'analysis-code self-test': 'Unregistered AUC', 'value': analysis_test['estimates']['auc_unregistered']},
    {'analysis-code self-test': 'Registered − unregistered ΔAUC', 'value': analysis_test['estimates']['delta_auc_registered_unregistered']},
    {'analysis-code self-test': 'Registered pair margin', 'value': analysis_test['estimates']['margin_registered']},
])
display(Markdown(
    '**Synthetic-label analysis harness only.** These intentionally separable scores verify joins, '
    'pair aggregation, 20,000 bootstraps, promotion logic, and 1,024 sign flips; they are not results.'
))
display(synthetic_inference.style.hide(axis='index').format({'value': '{:.6f}'}))
"""
    ),
    markdown(
        r"""
## What must happen next

1. Fill the five development-pair inventory rows with real manufacturer/model/module data and HMAC-SHA256 serial identifiers; keep raw serials and the secret key elsewhere.
2. Complete adult subject/operator consent and print the supplied matte registration target at 100%.
3. Capture Session A on the 10 development cameras: 50 flat-field stills, 20 natural stills, and three still/video target replicates for each EIS mode.
4. Seven to fourteen days later, power-cycle/remount and capture development Session B: drift target, 12 live clips per camera, and 24 mate-recorded physical replays per claimed camera across the pair-exclusive LCD/OLED.
5. Run development scoring, freeze QC constants, registration gates, failure floor, PAD calibration, and fusion coefficients; sign `freeze_record.json`.
6. Only then capture and open the 20-device sealed cohort. Hash the sealed raw archive and score file before joining the private key.

No amount of additional cache analysis can substitute for these new physical units and independent sessions; that is the uncertainty the experiment is now designed to resolve.
"""
    ),
    markdown(
        r"""
## Package links

- [Capture protocol](/Users/rick/Downloads/physres8_prospective_zero_lag/capture_protocol.md)
- [Study configuration](/Users/rick/Downloads/physres8_prospective_zero_lag/study_config.yaml)
- [Printable four-color target](/Users/rick/Downloads/physres8_prospective_zero_lag/assets/PHYSRES8_four_color_registration_target.svg)
- [Capture plan](/Users/rick/Downloads/physres8_prospective_zero_lag/templates/capture_plan.csv)
- [Readiness audit JSON](/Users/rick/Downloads/physres8_prospective_zero_lag/artifacts/readiness_report.json)
- [Registration self-test JSON](/Users/rick/Downloads/physres8_prospective_zero_lag/artifacts/registration_self_test.json)
- [Extractor self-test JSON](/Users/rick/Downloads/physres8_prospective_zero_lag/artifacts/extractor_self_test.json)
- [Physical scorer self-test JSON](/Users/rick/Downloads/physres8_prospective_zero_lag/artifacts/physical_scorer_self_test.json)
- [Software snapshot](/Users/rick/Downloads/physres8_prospective_zero_lag/artifacts/software_snapshot.json)

Background: [VISION native/platform dataset paper](https://link.springer.com/article/10.1186/s13635-017-0067-2); [multi-format still/video crop-registration study](https://www.sciencedirect.com/science/article/abs/pii/S0167865520303998); [stabilized-video block PRNU study](https://www.sciencedirect.com/science/article/pii/S2666281725000125).
"""
    ),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
        "physres": {
            "protocol_version": "PHYSRES8-PROSPECTIVE-R1",
            "status": "SOFTWARE_READY_AWAITING_PHYSICAL_CAPTURE",
            "synthetic_results_are_not_evidence": True,
        },
    },
)
OUTPUT.write_text(nbf.writes(notebook))
print(OUTPUT)
