# Data provenance and claim boundaries

## Frozen PRNU-Bench arm

The confirmatory cohort comes from the official [`unibuc-cs/PRNU`](https://huggingface.co/datasets/unibuc-cs/PRNU/tree/3cd515c8e989c9f7b1f2c8b8af232a6f341714dd) repository at immutable revision `3cd515c8e989c9f7b1f2c8b8af232a6f341714dd`. The associated primary description is the [PRNU-Bench paper](https://arxiv.org/html/2509.17581).

The cohort contains 20 previously uninspected evaluation devices and excludes the earlier pilot devices `camera_19` and `camera_21`:

- Trust Tyro Full HD (7): `camera_2`, `camera_3`, `camera_4`, `camera_5`, `camera_6`, `camera_8`, `camera_9`.
- Hama C-400 (13): `camera_11`, `camera_13`, `camera_15`, `camera_16`, `camera_22`, `camera_23`, `camera_25`, `camera_26`, `camera_27`, `camera_30`, `camera_32`, `camera_33`, `camera_35`.

For every device, the frozen selection is its first five lexicographically sorted existing `view_1` PNGs for fingerprint enrollment and first four existing `view_2` PNGs for queries. This yields 100 reference images plus 80 query images: **180 files totaling 495,545,428 bytes (472.59 MiB)**. All 180 paths resolved through the official Hugging Face API at the pinned revision, with zero missing. `prnu_bench_20_device_manifest.json` records the server-reported byte count and LFS SHA-256 for every object; the manifest itself has SHA-256 `27a7b62a474505166c6d8aba30cbc3e3d41bd8e851a5a861b30c093752151e33`. A conforming run must verify each downloaded payload against both fields before decoding. Source-side resolution and hash pinning do not, by themselves, assert that an unverified local copy is intact.

The two models provide strong same-model impostors: each Trust query has six same-model alternative devices and each Hama query has twelve. The locked primary endpoint uses the complete 20-device gallery; same-model-only attribution and pair AUC are secondary diagnostics.

`view_1` and `view_2` depict opposite sides of the same office. They support a **content- and view-disjoint** enrollment/query claim, not a separately dated or independently timed-session claim. The selected originals are real PNG files from the repository. Any JPEG-quality, crop, scale, blur, low-light simulation, or synthetic stabilization generated from them is a controlled derivative—not native camera JPEG/H.264, real platform recompression, real low-light acquisition, or in-camera stabilization. PRNU-Bench supplies neither native video nor stabilization labels, and it does not specify lux-controlled low-light captures.

## VISION follow-up arm

The official [VISION dataset](https://lesc.dinfo.unifi.it/VISION/dataset/) and its [open-access paper](https://link.springer.com/article/10.1186/s13635-017-0067-2) make a feasible secondary stress arm. VISION provides native camera JPEGs, native H.264/AVC videos, matched YouTube and WhatsApp versions, and documented device-level in-camera stabilization status. The frozen bounded proposal in `vision_20_device_subset_urls.csv` covers devices `D01`–`D20`: five flat JPEG references, four natural JPEG queries, and one matched native/YouTube/WhatsApp indoor-panrot video triplet per device, for **240 URLs**.

VISION's social files are real platform derivatives of their paired native capture, not independent acquisitions. Its flat, natural, indoor, and outdoor media are separate acquisitions/scenes, but the public protocol does not guarantee different dates or visits per device. “Indoor” must not be relabeled “low-light”; controlled low-light requires measured illumination or a new lux-defined capture campaign.

At audit time, the university payload host timed out and its URL manifest published neither byte sizes nor cryptographic hashes. Therefore the VISION arm remains feasible but unverified: first perform a HEAD/availability preflight, enforce the preregistered storage cap, then record and verify payload SHA-256 after download. It should remain secondary to the fully revision-pinned PRNU-Bench arm.
