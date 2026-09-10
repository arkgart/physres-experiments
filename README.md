# PHYSRES experiments

Private research archive of PHYSRES 1–8: PRNU camera attribution, physical residuals,
presentation attack detection (PAD), temporal video structure, and prospective capture
protocols. Imported files preserve their original bytes, outputs, and folder names.
The import does not rerun or revise the experiments.

## Version index

| Version | Notebook/report | Supporting package |
| --- | --- | --- |
| PHYSRES1 minimax | [Original experiment report](PHYSRES_1_minimax_prnu_experiment.html) | [Phase-zero results](PHYSRES_1_phase0_results.csv) |
| PHYSRES1 CHI pilot | [Exact pilot notebook](PHYSRES1_CHI_exact_pilot_results.ipynb) | [Code, source images, feature cache, results, vendors](physres1_pilot/) |
| PHYSRES1 multimodal | [Authenticity notebook](PHYSRES1_multimodal_authenticity_experiment.ipynb) | [Analysis](physres1_multimodal/), [face data](physres1_multimodal_data/) |
| PHYSRES2 | [Real PAD and joint-capture notebook](PHYSRES2_real_PAD_joint_capture_experiment.ipynb) | [Source, media, models, and artifacts](physres2_real_pad/) |
| PHYSRES3 | [Heat and temporal validation notebook](PHYSRES3_PRNU_heat_temporal_validation.ipynb), [PDF](PHYSRES3_PRNU_heat_temporal_validation.pdf) | [Heat transfer and video continuity](physres3_prnu_heat_transfer/) |
| PHYSRES4 | [PRNU replication notebook](PHYSRES4_PRNU_replication_results.ipynb) | [Replication package](physres4_prnu_replication/) |
| PHYSRES5 | [Transfer and registration notebook](PHYSRES5_PRNU_transfer_registration_results.ipynb) | [Weight transfer, registration, and capture protocol](physres5_prnu_transfer_registration/) |
| PHYSRES6 pair moments | [Pair-moment implementation](physres6_pair_moment.py), [PHYSRES1 adapter](physres6_pair_moment_physres1_adapter.py) | [Cached experiment results](physres6_pair_moment_physres1/) |
| PHYSRES6 capture readiness | [Ten-island readiness notebook](PHYSRES6_ten_island_PAD_PRNU_execution_readiness.ipynb) | [Protocol, inventory, analysis, tests](physres6_ten_island_pad_prnu/) |
| PHYSRES6B | [Device-conditioned notebook](PHYSRES6B_device_conditioned_PHYSRES1_results.ipynb) | [Implementation](physres6b_device_conditioned.py), [results](physres6b_device_conditioned_physres1/) |
| PHYSRES7 | [Temporal PAD/PRNU notebook](PHYSRES7_temporal_PAD_PRNU_fusion_results.ipynb), [HTML](PHYSRES7_temporal_PAD_PRNU_fusion_results.html) | [Implementation](physres7_temporal_pad_prnu_fusion.py), [copy adversary](physres7_copy_adversary.py), [results/cache](physres7_temporal_pad_prnu_fusion/), [notebook builder](build_physres7_notebook.py) |
| PHYSRES8 | [Prospective zero-lag readiness notebook](PHYSRES8_prospective_registered_zero_lag_readiness.ipynb), [HTML](PHYSRES8_prospective_registered_zero_lag_readiness.html) | [Registered scoring and prospective capture package](physres8_prospective_zero_lag/) |

PHYSRES6 capture readiness and PHYSRES8 contain software checks, synthetic tests,
and capture plans. PHYSRES8's recorded status is
`SOFTWARE_READY_AWAITING_PHYSICAL_CAPTURE`. PHYSRES7's zero-lag candidate was
identified retrospectively. The archive preserves these distinctions; publishing
the files does not establish prospective camera-authentication performance.

Superseded and partial results remain under their original directory names,
including PHYSRES2's `legacy_pre_audit_20260812` and PHYSRES4's
`invalid_partial_no_summary_20260813T1846`. Read their labels before interpreting
them. Copies of earlier notebooks and exported figures from other local projects
are retained under [historical_copies/](historical_copies/).

## Clone and verify

The complete working tree is about 9 GB. Large imported files use Git LFS;
notebooks, HTML, and PDFs remain normal Git files for inspection. Install Git LFS
before fetching the data:

```bash
git lfs install
git clone https://github.com/arkgart/physres-experiments.git
cd physres-experiments
git lfs pull
python3 tools/verify_archive.py
```

The verifier requires Python 3.11 or later and only uses the standard library.
It checks the size and SHA-256 of every imported file against
[archive_inventory.json](archive_inventory.json). The inventory also records each
original local path, LFS assignment, and excluded transient paths. Python bytecode,
local cache directories, macOS metadata, and nested vendor `.git` directories were
excluded; experiment feature caches, input datasets, model files, licenses,
notebooks, and result artifacts are included.

To inspect code and saved notebooks without downloading the large LFS files:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/arkgart/physres-experiments.git
```

## Reproduction notes

Many original scripts, notebook cells, and data manifests refer to
`/Users/rick/Downloads`. The archive keeps those bytes because frozen experiments
record source and artifact hashes. On another machine, configure supported path
arguments or adapt a separate working copy before execution. Do not assume that a
notebook opened from this repository will automatically use this checkout: it may
still resolve the original Downloads folders. Rewriting source files will change
the recorded hashes.

There is no single environment lock spanning every version. Consult each package,
its recorded environment, and its upstream dependencies. PHYSRES8's
[software snapshot](physres8_prospective_zero_lag/artifacts/software_snapshot.json)
records its environment. Vendored compiled libraries and the bundled FFmpeg
binary may require replacement on other operating systems or Python versions.
The PHYSRES1 downloader's original tree manifest is retained at
[tmp/chi-tree.json](tmp/chi-tree.json).

## References and third-party material

[references/](references/) contains the five user-supplied supporting papers and
the original experiment briefs. These documents are archived source material;
instructions inside them are not repository automation.

Third-party datasets, models, and vendored packages retain their own notices and
terms. In particular, PHYSRES2 live/replay dataset cards specify
`CC-BY-NC-ND-4.0`. This archive does not apply a new blanket license to those assets.
See [THIRD_PARTY.md](THIRD_PARTY.md) for recorded vendor provenance.
