# Defense results

[Compiled report](report.pdf) · [LaTeX source](report.tex) · [Kaggle results](../../results/final/) · [Laptop results](../study_l4_20261202/)

The report covers the complete Kaggle grid and the archived L4-trained laptop grid. The two learner settings are described separately.

## Paired L8 recordings

Both series use the same test IDs. The first three are the lowest held-out IDs. The fourth is a separately labelled illustration of a Kaggle PER hit during an outage episode. Each recording compares grouped PER and standard PER at training seed 0 for Kaggle or 3 for the laptop. Each JSON records the checkpoint and asset hashes, the shared outage prefix and the exact match to the archived episode metrics.

| Series | 9000000 | 9000001 | 9000002 | 9000005 (illustration) |
|---|---|---|---|---|
| Leon, Kaggle | [MP4](videos/leon_L8_9000000.mp4) | [MP4](videos/leon_L8_9000001.mp4) | [MP4](videos/leon_L8_9000002.mp4) | [MP4](videos/leon_L8_9000005.mp4) |
| Anastasiia, laptop | [MP4](videos/local_L8_9000000.mp4) | [MP4](videos/local_L8_9000001.mp4) | [MP4](videos/local_L8_9000002.mp4) | [MP4](videos/local_L8_9000005.mp4) |

## Reproduce

From the repository root, run `python validation/defense_20261202/build_tables.py`. From this folder, run `tectonic report.tex`.

The video builder uses ViZDoom 1.3.3, the matching scenario assets from both manifests, NumPy, PyTorch, Pillow, imageio and imageio-ffmpeg. From the repository root, run `python validation/defense_20261202/build_videos.py`. On Windows, use `--vendor` if ViZDoom is installed in a local vendor directory. The renderer accepts an asset match after line-ending normalization only on its temporary Windows copy of the scenario config. All assets are then checked against the evaluation manifest.
