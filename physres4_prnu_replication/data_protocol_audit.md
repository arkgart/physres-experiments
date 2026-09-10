# Data protocol audit: frozen PRNU replication

Audit date: 2026-08-13  
Primary recommendation: run the frozen PRNU-Bench image replication now; treat VISION as a separate transport/stabilization stress arm, not as proof of independent-session generalization.

## 1. Recommended sealed PRNU-Bench cohort

The exact cohort is 20 physical webcam devices from the official evaluation partition, all previously unused in the local `camera_19`/`camera_21` pilot. The cohort intentionally contains repeated models so every impostor can be same-model:

- Trust Tyro Full HD (7): `camera_2`, `camera_3`, `camera_4`, `camera_5`, `camera_6`, `camera_8`, `camera_9`.
- Hama C-400 (13): `camera_11`, `camera_13`, `camera_15`, `camera_16`, `camera_22`, `camera_23`, `camera_25`, `camera_26`, `camera_27`, `camera_30`, `camera_32`, `camera_33`, `camera_35`.

For each device, select the first five lexicographically sorted existing PNG paths under `view_1` for one frozen reference fingerprint and the first four under `view_2` as sealed queries. This is 20 references built from 100 images and 80 queries, hence **180 files** total. For 1:N identification, each query is scored against all 20 references. For binary verification, use its one genuine score and only the 6 or 12 same-model impostor scores, respectively; do not let the easier cross-model pairs dominate the primary metric.

The exact path inventory, server-reported byte size, and server-published LFS SHA-256 for every selected object are in `prnu_bench_20_device_manifest.json`. They were resolved by the official Hugging Face API at immutable revision `3cd515c8e989c9f7b1f2c8b8af232a6f341714dd`:

- 180 requested / 180 returned / zero missing.
- Total: **495,545,428 bytes (472.59 MiB)**.
- References: 272,521,413 bytes (259.90 MiB).
- Queries: 223,024,015 bytes (212.69 MiB).

Freeze classic NCC, Gaussian weighting, and empirical-cutoff formulas and all numerical parameters **before any of these 20 devices is read**. These devices are all test sensors according to the official `test_devices.npy`; do not use their scores for hyperparameter selection or choose a winner per condition. `camera_19` and `camera_21` are excluded because the prior experiment already inspected them. The official paper describes 126 unique sensors from 114 devices and reserves 76 sensors for evaluation; it uses `view_1` for registration and `view_2` for identification, with five reference images per sensor ([PRNU-Bench paper](https://arxiv.org/html/2509.17581)). The immutable payload source is the [official PRNU-Bench repository](https://huggingface.co/datasets/unibuc-cs/PRNU/tree/3cd515c8e989c9f7b1f2c8b8af232a6f341714dd).

### What this split does and does not establish

`view_1` and `view_2` show opposite sides of the same office. They are genuine, content-disjoint acquisitions and are preferable to random image splitting, but the release does not identify them as separately dated sessions. Therefore report **view-disjoint**, never **session-disjoint**. PRNU-Bench contains still PNG images. It does not provide native H.264, YouTube/WhatsApp transcodes, in-camera stabilization labels, or controlled low-light captures. Synthetic JPEG/crop/scale conditions can be applied to its frozen queries, but those are algorithmic stress tests, not real capture-pipeline validation.

## 2. VISION: useful secondary arm, with narrower claims

VISION is suitable for real JPEG, real H.264/AVC, platform recompression, scene changes, camera motion, and known stabilization status. Its official paper reports 35 devices, native JPEG images, native H.264/AVC video, and paired YouTube and WhatsApp versions. Videos span flat, indoor, and outdoor scenarios and still, move, and pan/rotation modes. It also warns that digital stabilization severely harms video source identification and documents stabilization by device ([VISION paper](https://link.springer.com/article/10.1186/s13635-017-0067-2)). The official [VISION dataset index](https://lesc.dinfo.unifi.it/VISION/dataset/) lists the 35 device roots.

Recommended bounded VISION subset:

- Devices: `D01` through `D20`, one physical device each.
- Image reference: first 5 `images/flat/*` JPEGs per device (100 files).
- Image query: first 4 `images/nat/*` native JPEGs per device (80 files).
- Video transport triplet per device: the one baseline `indoor` `panrot` native video plus its matched `indoorYT` and `indoorWA` derivatives (60 files).
- Total: **240 files**. Exact official URLs are in `vision_20_device_subset_urls.csv`.

The matched native/YT/WA triplet isolates transport degradation because all three represent the same underlying capture; the social versions are not independent query acquisitions and must be clustered with their native parent for uncertainty estimation. The first 20 devices also provide same-model hard-negative groups: D02/D10 (iPhone 4s), D05/D14/D18 (iPhone 5c), and D06/D15 (iPhone 6). D01 has another Galaxy S3 Mini instance at D26, outside this bounded cohort; either exclude that same-model claim for D01 or extend the cohort by D26.

This VISION arm still does **not** establish independently dated sessions. Flat, natural, indoor, and outdoor files are separate acquisitions/scenes, but the public protocol does not promise a time-separated enrollment visit. `indoor` is natural indoor content, not a controlled illumination or lux-defined low-light condition; do not label it low-light without verifying exposure/luminance from the downloaded media. The paper says the overall collection lasted more than a year, but that does not imply multiple dates per device.

The official baseline manifest publishes URLs but not file byte sizes or cryptographic hashes. During this audit the university host timed out before connection, so exact live download size could not be truthfully verified. The 240 URLs are feasible as a bounded list, but downloading must be gated by a HEAD/preflight pass that records `Content-Length`, rejects any total above the available storage allowance, and then records SHA-256 after download. With approximately 14 GiB free, reserve at least 3 GiB for extracted frames, residual caches, and results; impose an **8 GiB hard cap** on the VISION download and stop before payload transfer if the preflight sum is larger. The two known VISION errata (`D03_V_flat_still_0002` and `D19_V_flat_move_0002`, plus social counterparts) do not intersect the recommended indoor-panrot list.

## 3. Preregistered analysis boundary

The primary confirmatory analysis should be the PRNU-Bench 20-device arm because it is fully checksum-pinned, comfortably sized, content-disjoint, and composed entirely of unseen test devices. Report device-clustered uncertainty and two primary endpoints: same-model verification AUC and 20-way rank-1 accuracy. Predeclare condition-stratified deltas for Gaussian minus NCC and empirical cutoff minus NCC, with Holm correction across the two extensions within each primary condition. Count only device-level or device-clustered resamples as independent evidence; 80 queries are repeated measurements from 20 devices, not `n=80` independent sensors.

VISION should be a secondary external stress arm for native-vs-platform H.264 and stabilized-vs-non-stabilized behavior. It cannot repair the missing independent-session or controlled-low-light evidence. Those two claims require a new capture campaign: enroll and query on different days, record device/operator/date explicitly, and control/report scene illuminance in lux.
