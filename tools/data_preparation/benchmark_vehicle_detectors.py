"""Reproducible, unlabelled video-frame comparison; counts are not accuracy."""
from pathlib import Path
import csv
import json
import time
from collections import Counter
import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'detector_comparison'
CAMERAS = ['cam_1', 'cam_1_dawn', 'cam_1_rain', 'cam_4', 'cam_7',
           'cam_7_rain', 'cam_8', 'cam_9', 'cam_14', 'cam_17', 'cam_19', 'cam_20']
MODELS = {'finetuned_s': 'model_detect/best.pt', 'pretrained_s': 'yolov8s.pt',
          'pretrained_m': 'yolov8m.pt', 'pretrained_n': 'yolov8n.pt'}
NAMES = ['bicycle', 'car', 'motorcycle', 'bus', 'truck']

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    samples = []
    for camera in CAMERAS:
        cap = cv2.VideoCapture(str(ROOT / 'AIC21_Track1_Vehicle_Counting' / 'Dataset_A' / f'{camera}.mp4'))
        fps = cap.get(cv2.CAP_PROP_FPS)
        for sec in [15, 30, 60]:
            idx = round(sec * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Cannot read {camera} {sec}s')
            samples.append((camera, sec, idx, frame))
        cap.release()
    records, predictions, panels, summary = [], [], {}, {}
    for label, weight in MODELS.items():
        model = YOLO(str(ROOT / weight))
        classes = [i for i, name in model.names.items() if name in NAMES]
        kwargs = dict(imgsz=960, conf=0.25, iou=0.7, max_det=300,
                      classes=classes, device='cpu', verbose=False)
        for _ in range(2):
            model.predict(samples[0][3], **kwargs)
        times = []
        for camera, sec, idx, frame in samples:
            start = time.perf_counter()
            r = model.predict(frame, **kwargs)[0]
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
            counts = Counter()
            for box in r.boxes:
                name = model.names[int(box.cls.item())]
                counts[name] += 1
                predictions.append(dict(model=label, camera=camera, sec=sec, frame_index=idx,
                                        class_name=name, confidence=float(box.conf.item()),
                                        xyxy=box.xyxy[0].tolist()))
            records.append(dict(model=label, camera=camera, sec=sec, frame_index=idx,
                                detections=len(r.boxes), wall_ms=elapsed,
                                **{n: counts[n] for n in NAMES}))
            if sec == 30:
                image = r.plot(font_size=12, line_width=2)
                image = cv2.resize(image, (960, 540))
                cv2.rectangle(image, (0, 0), (960, 38), (20, 20, 20), -1)
                cv2.putText(image, f'{camera} @ {sec}s | {label} | boxes={len(r.boxes)}',
                            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
                panels.setdefault(camera, []).append(image)
        summary[label] = dict(weight=weight, classes=model.names, frames=len(times),
                              total_detections=sum(r['detections'] for r in records if r['model']==label),
                              mean_wall_ms=float(np.mean(times)), median_wall_ms=float(np.median(times)))
        print(label, json.dumps(summary[label]), flush=True)
    for camera, images in panels.items():
        cv2.imwrite(str(OUT / f'{camera}_comparison.jpg'),
                    np.vstack([np.hstack(images[:2]), np.hstack(images[2:])]))
    with (OUT / 'frame_results.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    (OUT / 'predictions.json').write_text(json.dumps(predictions, indent=2), encoding='utf-8')
    (OUT / 'summary.json').write_text(json.dumps(dict(
        settings=dict(imgsz=960, conf=.25, iou=.7, device='cpu', threads=4,
                      torch=torch.__version__, ultralytics=ultralytics.__version__),
        limitation='Unlabelled frames: detection totals do not measure precision, recall, mAP or counting accuracy.',
        models=summary), indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
