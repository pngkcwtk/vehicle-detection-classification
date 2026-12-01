# Tools

## play_detect_video.py

Real-time detection player (SPACE pause/resume, R toggle ROI, +/- adjust confidence, Q quit).

```bash
python tools/play_detect_video.py --video data/cam_7_sample_10s.mp4
```

## data_preparation/

Scripts used to build the classification dataset from AIC21 and COCO, grouped by stage.

| Stage | Scripts |
|---|---|
| Extract AIC21 frames and run initial detection | `prepare_aic21_dataset.py`, `yolo_detect_aic21_frames.py`, `package_aic21_cvat_yolo.py` |
| Crop vehicles from COCO 2017 | `create_coco_vehicle_crops.py` |
| Assemble the classification dataset | `build_classification_dataset.py` |
| Label review and audit (CLIP-assisted) | `review_*.py`, `audit_*.py`, `record_*.py`, `finalize_*.py` |
| Duplicate-scene and cross-split leakage checks | `find_copy_scene_candidates.py`, `recheck_copy_leakage.py`, `rebuild_leakage_safe_dataset.py` |
| Split by camera / location | `resplit_ready_by_location.py`, `group_ready_by_camera.py`, `rebalance_test_split.py` |
| Detector comparison | `benchmark_vehicle_detectors.py`, `compare_detection_models.py` |

Paths are resolved from the current working directory, so run the scripts from the folder that holds the data.
They are kept as a record of the workflow; some need data files that are not included in this repository.
