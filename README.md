# Vehicle Detection & Classification

Vehicle detection, classification, tracking and counting from traffic camera video.
Course project for **Deep Learning in Medical Image and Video Analysis**.

**YOLOv8m** (detection) → **ByteTrack** (tracking) → **ConvNeXt-Nano** (5-class classification) → **Polygon zone counting**

<p align="center">
  <img src="assets/demo_counting_frame.jpg" width="720" alt="Counting output on cam_7">
</p>

---

## Contents

1. [Overview](#overview)
2. [Pipeline](#pipeline)
3. [Dataset](#dataset)
4. [Models](#models)
5. [Results](#results)
6. [Repository Structure](#repository-structure)
7. [Installation & Usage](#installation--usage)
8. [Configuration](#configuration)
9. [Limitations](#limitations)
10. [References](#references)

---

## Overview

The system takes traffic camera video, detects every vehicle in each frame, assigns a persistent track ID
to each vehicle across frames, classifies its type with a custom-trained classifier, and counts vehicles
that enter a user-defined polygon zone. It outputs an annotated video (boxes, class, ID, running counts)
and a JSON file with per-class counts.

Supported classes: `bicycle`, `car`, `motorcycle`, `bus`, `truck`

## Pipeline

```
Video ─► YOLOv8m ─► ByteTrack ─► Crop each vehicle ─► ConvNeXt-Nano (224×224)
            │           │                                    │
     detect vehicles  track ID              majority vote over the first 5 frames of each ID
                                                             │
                         Polygon zone + counting rules ◄─────┘
                                    │
                     annotated video + counts.json
```

Counting rules

- The **bottom-center** point of the bounding box is used to test whether a vehicle is inside the polygon.
- A vehicle is counted when that point is inside the polygon, its track ID has been observed for at least **8 frames**, and the ID has not been counted before.
- The vehicle type is decided by **majority vote** over the first 5 observations of the ID.

| Polygon zone (cam_7) | Double count when an ID switches |
|:---:|:---:|
| <img src="assets/counting_zone_cam7.png" width="380"> | <img src="assets/duplicate_counting.png" width="380"> |

## Dataset

| Source | Usage | Link |
|---|---|---|
| AI City Challenge 2021 – Track 1 (AIC21) | vehicle crops from 31 clips / 20 cameras (17,918 frames sampled at 1 FPS) | [aicitychallenge.org](https://www.aicitychallenge.org/2021-data-and-evaluation/) |
| COCO 2017 | crops from annotations of bicycle, car, motorcycle, bus, truck | [cocodataset.org](https://cocodataset.org/#download) |

Classification dataset (**220,708 images** in total)

| Source | train | valid | test | Total |
|---|---:|---:|---:|---:|
| AIC21 | 99,242 | 21,970 | 23,686 | 144,898 |
| COCO | 60,651 | 7,582 | 7,577 | 75,810 |
| **Total** | **159,893** | **29,552** | **31,263** | **220,708** |

Leakage-safe splitting

- **AIC21 is split by camera.** The same camera, or cameras showing a similar road/viewpoint, stay in the same split across all weather conditions.
  - train: cam_4/5/6/7 · valid: cam_1/2/3/10/11/12/13 · test: cam_8/9/14–20
- **COCO is split by original image ID.** All crops from one source image stay in the same split (seed 20261017).
- Team taxonomy: pickup → `truck`, minivan → `car`

> The AIC21 videos and the full set of crops are not included because of their size and the data license terms.
> Download them from the links above. See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for details.

## Models

| Stage | Model | File | Notes |
|---|---|---|---|
| Detection | YOLOv8m (COCO pretrained) | `models/yolov8m.pt` | detector used in the main pipeline |
| Tracking | ByteTrack | `configs/bytetrack_custom.yaml` | algorithm, no training |
| Classification | ConvNeXt-Nano @224 | `models/convnext_nano_best.pt` | trained by the team: 15 epochs, focal loss, AdamW (lr 3e-4, wd 0.05) |
| Detection (experiment) | YOLOv8s fine-tuned | `models/experimental/yolov8s_finetuned_best.pt` | fine-tuned on a 5,000-image COCO vehicle subset; not used in the main pipeline |

## Results

### Classifier: ConvNeXt-Nano (test split, 31,263 images)

| Metric | Value |
|---|---:|
| Accuracy | **0.875** |
| Balanced accuracy | 0.869 |
| Macro-F1 | 0.820 |
| Weighted-F1 | 0.894 |
| Parameters | 14.96 M |
| Latency (Tesla T4, batch 1) | ~8 ms / image |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| bicycle | 0.880 | 0.893 | 0.887 | 805 |
| car | 0.981 | 0.879 | 0.927 | 26,431 |
| motorcycle | 0.885 | 0.885 | 0.885 | 968 |
| bus | 0.913 | 0.862 | 0.887 | 790 |
| truck | 0.371 | 0.826 | 0.512 | 2,269 |

<p align="center"><img src="assets/confusion_matrix.png" width="460" alt="Confusion matrix"></p>

`truck` has high recall but low precision because many cars are predicted as trucks.
The data is imbalanced (about 8× more cars than trucks), and labelling pickups as trucks makes the two classes close.
By source: AIC21 accuracy 0.879, COCO accuracy 0.863.

### Detector comparison (CPU, imgsz 960, 36 frames from 12 camera/weather clips)

| Model | Detection boxes | Mean ms / frame |
|---|---:|---:|
| YOLOv8n pretrained | 533 | 148.5 |
| YOLOv8s pretrained | 692 | 344.2 |
| YOLOv8s fine-tuned | 655 | 332.5 |
| **YOLOv8m pretrained** (used) | 674 | 632.8 |

<p align="center"><img src="assets/detector_comparison_cam7.jpg" width="640" alt="Detector comparison on cam_7"></p>

Box counts are not an accuracy metric. There is no ground-truth bounding box set yet to compute mAP.
See [results/detector_comparison/REPORT.md](results/detector_comparison/REPORT.md).

## Repository Structure

```
.
├── run_counting.py              # CLI to run the pipeline locally
├── src/vehicle_pipeline.py      # detection + tracking + classification + counting
├── configs/
│   ├── runtime.json             # model paths, conf, imgsz, polygons, counting rules
│   └── bytetrack_custom.yaml    # ByteTrack parameters
├── models/                      # checkpoints (Git LFS)
├── notebooks/
│   ├── 01_counting_colab.ipynb                 # run on Google Colab
│   ├── Vehicle_Detection_YOLOv8_Training.ipynb # YOLOv8s fine-tuning experiment
│   └── original/                               # original final notebook
├── data/cam_7_sample_10s.mp4    # 10-second sample clip
├── examples/                    # full output video (cam_7, 120 s)
├── results/
│   ├── classifier/              # config, training history, test metrics, confusion matrix
│   └── detector_comparison/     # detector comparison report + images
├── tools/
│   ├── data_preparation/        # dataset building / review / splitting scripts
│   └── play_detect_video.py     # real-time detection player
├── docs/                        # report, slides, data sources, configuration, limitations
└── assets/                      # README images
```

## Installation & Usage

> Model checkpoints (`.pt`) and videos (`.mp4`) are stored with [Git LFS](https://git-lfs.com/). Install Git LFS before cloning.

```bash
git lfs install
git clone https://github.com/pngkcwtk/vehicle-detection-classification.git
cd vehicle-detection-classification
```

### Run locally (Python 3.10 / 3.11)

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run on the sample clip and save a polygon preview at second 1
python run_counting.py --preview-sec 1

# Run on a full AIC21 video
python run_counting.py --video "path/to/cam_7.mp4" --start 0 --end 120 --output outputs/cam7_120s.mp4
```

Outputs are written to `outputs/`:

- `counting_demo.mp4`: annotated video with boxes, class, ID and counts
- `counting_demo.counts.json`: per-class vehicle counts
- `counting_demo.zone.png`: polygon zone preview (with `--preview-sec`)

### Run on Google Colab

1. Upload the repository folder (or a ZIP of it) to Google Drive.
2. Open `notebooks/01_counting_colab.ipynb` in [Google Colab](https://colab.research.google.com/).
3. Select Runtime → Change runtime type → GPU.
4. Set `ZIP_PATH` / `VIDEO` to your file locations and run the cells in order.

## Configuration

Edit `configs/runtime.json` (details in [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).

| Key | Default | Meaning |
|---|---|---|
| `detector` | `models/yolov8m.pt` | detector checkpoint |
| `classifier` | `models/convnext_nano_best.pt` | classifier checkpoint |
| `conf` | 0.25 | detection confidence threshold before tracking |
| `imgsz` | 960 | YOLO inference size |
| `classifier_size` | 224 | crop size fed to ConvNeXt |
| `vote_frames` | 5 | number of first observations used for the class vote per ID |
| `min_age` | 8 | minimum observations before an ID can be counted |
| `zones_per_video` | cam_7 | polygons in normalized 0–1 coordinates, keyed by video file name |

For other cameras, add a polygon for the video file name under `zones_per_video`.

## Limitations

- Double counting is prevented per track ID only. If a vehicle's ID switches, it is counted again.
- The first 5 frames of a vehicle may be small or occluded, which can lead to a wrong class vote.
- The system counts presence in a zone; it does not distinguish movement direction (not AIC21 movement counting).
- Counts are system output and have not been evaluated against full-clip ground truth.
- cam_7 is in the classifier's training split, so the sample clip is a demo, not a generalization test.

More detail: [docs/MODELS_AND_LIMITATIONS.md](docs/MODELS_AND_LIMITATIONS.md)

## References

- Project report: [docs/Vehicle_Detection_and_Classification_Report.pdf](docs/Vehicle_Detection_and_Classification_Report.pdf)
- Presentation slides: [docs/Vehicle_Detection_and_Classification_Slides.pptx](docs/Vehicle_Detection_and_Classification_Slides.pptx)
- Ultralytics YOLOv8: https://docs.ultralytics.com/models/yolov8/
- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022
- Liu et al., *A ConvNet for the 2020s*, CVPR 2022
- AI City Challenge 2021: https://www.aicitychallenge.org/
- Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014

## Authors

Course: Deep Learning in Medical Image and Video Analysis

| Student ID | Name |
|---|---|
| 66070203 | สิดาพร จิตระวีรรณ |
| 67070112 | พัชณกัญญ์ คชาวุธากร |
| 67070147 | ยานวี ดูเบย์ |
| 67070158 | วราภรณ์ สร้างคำ |
| 67070201 | กตวรรณ จิตราวรญากุล |
| 67070291 | อนัญญา กาศโอสถ |

## License

The source code is released under the [MIT License](LICENSE).
The AIC21 and COCO datasets are subject to their owners' terms (see [docs/licenses/](docs/licenses/)),
and YOLOv8 / Ultralytics is licensed under AGPL-3.0.
