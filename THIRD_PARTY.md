# Third-party provenance

These are archived copies of the dependencies and data used locally by the PHYSRES
experiments. Their existing license files, package metadata, dataset cards, and
source manifests are retained. Inclusion in this private archive does not change
their licensing terms.

| Local path | Upstream | Recorded revision / version |
| --- | --- | --- |
| `physres1_pilot/vendor/prnu-python` | https://github.com/polimi-ispl/prnu-python | `91e1585a39287e26f9e770b71cf9124c35d9248d` (MIT) |
| `physres1_pilot/vendor/prnu-copy-attack` | https://github.com/frassom/prnu-copy-attack | `234c9579e423bcd214c00281eb2dfdc4f3273438` (MIT) |
| `physres2_real_pad/vendor/facenet_pytorch` | https://github.com/timesler/facenet-pytorch | 2.6.0 (MIT) |
| `physres2_real_pad/vendor/imageio_ffmpeg` | https://github.com/imageio/imageio-ffmpeg | 0.6.0 (BSD-2-Clause wrapper; bundled FFmpeg has its own build/license terms) |

The two embedded Git repositories were copied as ordinary source directories;
their `.git` metadata was omitted. Revisions above identify their upstream checkout
HEADs; the archive inventory hashes the actual copied working files.

PHYSRES2's live/replay data cards specify `CC-BY-NC-ND-4.0`. Other datasets and
models should be used according to their retained source manifests and upstream
terms. No repository-wide license is asserted for the combined collection.
