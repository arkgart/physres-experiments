# PHYSRES8 prospective PRNU package

This directory turns the PHYSRES7 zero-lag observation into a prospective, pair-island experiment. It contains no new physical result yet.

Core files:

- `capture_protocol.md`: complete acquisition, freeze, scoring, and inference protocol.
- `study_config.yaml`: machine-readable frozen constants and promotion gates.
- `assets/PHYSRES8_four_color_registration_target.svg`: printable RGB-only still/video target.
- `registration.py`: visible-target similarity registration, registered/unregistered 16-frame zero-lag scorers, fixed nonwrapping shift control, and synthetic tests.
- `prnu_extractor.py`: frozen db4/Wiener still enrollment and 16 fixed-time native-video residual extraction.
- `physical_scorer.py`: manifest-driven gallery preparation, cached probe extraction, and real score-file production once captures exist.
- `generate_package.py`: deterministic inventory, 3,900-file capture plan, and 1,080-trial generator.
- `validate_package.py`: schema, lineage, pair-independence, physical-media, and freeze validator.
- `analyze_results.py`: 20,000 pair-bootstrap and exact sign-flip confirmatory analysis.
- `templates/`: inventory, session, capture, registration, trial, private key, and score templates.
- `artifacts/`: software self-tests and readiness report.

Reproduce current software validation:

```bash
python3 generate_package.py
python3 registration.py --self-test --output-json artifacts/registration_self_test.json
python3 prnu_extractor.py --self-test --output-json artifacts/extractor_self_test.json
python3 physical_scorer.py --self-test --output-json artifacts/physical_scorer_self_test.json
python3 validate_package.py --output-json artifacts/readiness_report.json
python3 analyze_results.py --self-test --output-json artifacts/analysis_self_test.json
```

Expected current status: `SOFTWARE_READY_AWAITING_PHYSICAL_CAPTURE`. Synthetic self-test scores are deliberately obvious and test code paths only; they are not camera evidence and must never be quoted as empirical performance.

The immediate physical step is to replace placeholder inventory fields for the five development pairs, collect consent, and capture Session A on those 10 cameras. Do not acquire sealed-test probes before the development freeze is signed.
