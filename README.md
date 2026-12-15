# Sightline

**Where do people cross a busy street when traffic is still moving?** Sightline follows pedestrian and vehicle paths in recorded footage, groups repeated observations and highlights a stretch of road for an on-site check.

| [Bengaluru field study](videos/Bengaluru.mp4) | [Tracking comparison](videos/Tracker-comparison.mp4) |
|:---:|:---:|
| [![Bengaluru crossing traces](videos/Bengaluru.jpg)](videos/Bengaluru.mp4) | [![Same pedestrian under two trackers](videos/Tracker-comparison.jpg)](videos/Tracker-comparison.mp4) |
| 26.3 s · 1080 × 1350 · 30 fps | 22.3 s · 1080 × 1350 · 20 fps |

Click either image. If GitHub shows a file page, use **Download raw file** to play the original MP4. Each video has an accompanying [Bengaluru manifest](videos/Bengaluru.json) or [comparison manifest](videos/Tracker-comparison.json) with source information.

## What the footage supports

Two recordings cover 119.53 seconds on Subedar Chatram Road, Bengaluru. The main run found 37 traces crossing the modelled road centre. Fifteen fell in one strip opposite a side street. Six of those traces also triggered a moving-vehicle review cue. This was the strip with repeated evidence across recordings and configurations. Its boundaries shift with the scan settings.

The field question is whether waiting vehicles screen walking routes from turning traffic. The videos cannot establish driver visibility, confirm a near miss or demonstrate a prevented crash. Track breaks can split one person into several traces. See the [inspection decision](runs/field/iteration-02/inspection/decision.json) and [passage table](runs/field/iteration-02/inspection/passages.csv).

## Why the tracker stayed

Across 446 VisDrone frames, the current tracker made 256 and 183 ID changes on the two recordings. OC-SORT with a maximum age of nine made 332 and 543. Changes include returns after gaps, and totals include both person categories. The video highlights two examples chosen after scoring. Grey boxes indicate the dataset reference when there is no matched estimate.

The original count lines contained zero labelled pedestrian passages, leaving recall undefined. Wider exploratory sampling introduced correlated observations. A rider filter reduced extra counts but missed additional walkers. Check the [tracker comparison](runs/field/iteration-04/association/report.json) and [passage audit](runs/field/iteration-04/passages/audit.json) before interpreting the examples.

## Replay the Bengaluru experiment

Use Python 3.12 on macOS or Linux with uv and curl. The package keeps its original `aether` namespace. It runs independently of the AETHER repository. The recorded detection bundles are included. The first inspector launch downloads and verifies the two source videos from Wikimedia Commons, about 304 MB in total. Playback uses local files.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
shasum -a 256 -c videos/SHA256SUMS
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python -m aether.field_inspect --open
.venv/bin/python -m aether.field --key blr15 --out runs/field/replay
```

For a new GPU measurement, authenticate the Colab CLI locally and use `python -m aether.field_run blr15 --full-comparison --out runs/field/new-measurement` in the virtual environment. That step uses Colab resources. Optional research experiments may require other model packages, datasets and weights.

The [Waterloo experiment](runs/field/iteration-03/waterloo/evaluation.json) starts from supplied trajectories. It evaluates the path analysis separately from vision. Earlier multi-camera experiments are under [research](research/sightline.html). The archive contains selected checkpoints, not every exploratory run.

## Media credits

Gpkp recorded [Bengaluru 01](https://commons.wikimedia.org/wiki/File:Subedar_Chatram_Road,_Gandhi_Nagar,_Bangalore_%282024%29_01.webm) and [Bengaluru 02](https://commons.wikimedia.org/wiki/File:Subedar_Chatram_Road,_Gandhi_Nagar,_Bangalore_%282024%29_02.webm). The muted, cropped, retimed and annotated Bengaluru edit uses the same [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) licence. The comparison uses [VisDrone 2019 MOT](https://github.com/VisDrone/VisDrone-Dataset) and the [OC-SORT implementation](https://github.com/noahcao/OC_SORT/tree/8462e7e729a93ccd3bd995c0a79a890336cb3a0b/trackers/ocsort_tracker). The earlier camera study uses the [Murcia](https://zenodo.org/records/18375218) and [Chennai](https://zenodo.org/records/21545806) datasets. Both studies credit the original authors in [the study](research/sightline.html). Selected frames were resized and annotated, and the Murcia clips were trimmed and synchronized under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The VisDrone footage is credited to the AISKYEYE team, Lab of Machine Learning and Data Mining, Tianjin University, China. The [team's published terms](https://aiskyeye.com/data-protection/) describe academic use and name the 2021 dataset. This experiment uses 2019 MOT. We share our annotated VisDrone demo and still for noncommercial research under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Source rights remain with their owners. Contact the dataset team before further reuse.
