# Detector comparison - 2026-11-12

## Method
36 frames: 12 camera/weather clips x timestamps 15, 30, 60 seconds.
Same source frames, CPU with 4 PyTorch threads, imgsz=960, conf=0.25, NMS IoU=0.7, max_det=300.
Only bicycle/car/motorcycle/bus/truck; class IDs selected by model class names.
Two warmup predictions per model. Wall time includes preprocessing, inference and postprocessing; excludes video decoding and drawing. Models run sequentially once; small timing differences are not conclusive.

| Model | Detection boxes across 36 frames | Mean ms/frame |
|---|---:|---:|
| finetuned_s | 655 | 332.5 |
| pretrained_s | 692 | 344.2 |
| pretrained_m | 674 | 632.8 |
| pretrained_n | 533 | 148.5 |

## Interpretation
The fine-tuned checkpoint is YOLOv8s trained on 5,000 COCO train images, not an AIC21-specific detector, according to its training notebook. Its original validation used 870 COCO validation images and selected best checkpoint by validation performance.
No complete detection ground-truth labels were found locally. Box totals are NOT unique vehicles or an accuracy metric. No precision, recall, mAP, tracking or counting quality conclusion is established.
Qualitative inspection covered cam_7, cam_7_rain, cam_14 and cam_1_rain at 30 seconds. Results are mixed: fine-tuned model avoids some background boxes seen in pretrained models in cam_7, but also produces a background car box in the lower-right vegetation in cam_14. Cam_1_rain has five detections for fine-tuned/s/m, while n misses the distant truck. These are visual observations, not a fully annotated benchmark.
Fine-tuning has not been demonstrated superior to pretrained_s or pretrained_m. It is worth evaluating as a faster alternative to pretrained_m, with a labelled held-out AIC21 benchmark.
Recommended next benchmark: independently label boxes/classes on held-out camera frames, annotate small/occluded vehicles consistently, then compute per-class AP and class-agnostic localization metrics. Keep validation tuning separate from test.

## Files
frame_results.csv: 144 model-frame records.
predictions.json: all boxes, confidence scores and source frame indices.
*_comparison.jpg: fine-tuned top-left, pretrained_s top-right, pretrained_m bottom-left, pretrained_n bottom-right.
Reproduce: python tools/benchmark_vehicle_detectors.py