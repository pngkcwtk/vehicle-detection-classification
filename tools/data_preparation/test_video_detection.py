"""
Video Inference Test with Fine-tuned best.pt
============================================
Runs detection on a sample segment of an AIC21 video,
renders an annotated video with bounding boxes & class labels,
and exports a detection CSV for Team Count.
"""

from pathlib import Path
from ultralytics import YOLO
import cv2
import pandas as pd
import time

PROJECT_ROOT = Path.cwd()  # run from the project root
MODEL_PATH = PROJECT_ROOT / "model_detect" / "best.pt"
VIDEO_PATH = PROJECT_ROOT / "AIC21_Track1_Vehicle_Counting" / "Dataset_A" / "cam_1.mp4"
OUTPUT_DIR = PROJECT_ROOT / "test_detection_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "detected_cam_1_sample.mp4"
OUTPUT_CSV = OUTPUT_DIR / "detections_cam_1_sample.csv"

# Test on first 10 seconds (cam_1 is 10 fps -> 100 frames)
MAX_FRAMES = 100

def main():
    print("=" * 60)
    print("Testing Video Detection on AIC21 Video")
    print(f"Video: {VIDEO_PATH}")
    print(f"Model: {MODEL_PATH}")
    print(f"Max frames to process: {MAX_FRAMES}")
    print("=" * 60)

    model = YOLO(str(MODEL_PATH))
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print(f"ERROR: Cannot open video {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video resolution: {width}x{height}, FPS: {fps}, Total frames: {total_vid_frames}")

    # Video Writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (width, height))

    records = []
    frame_idx = 0
    t_start = time.time()

    while cap.isOpened() and frame_idx < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break

        # Predict
        results = model.predict(frame, conf=0.25, imgsz=640, verbose=False)[0]

        # Annotate
        annotated = results.plot()
        out.write(annotated)

        # Collect detections for Team Count
        for box in results.boxes:
            cls_id = int(box.cls[0])
            cname = model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            records.append({
                "frame_id": frame_idx,
                "timestamp_sec": round(frame_idx / fps, 2),
                "class_id": cls_id,
                "class_name": cname,
                "confidence": round(conf, 4),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            })

        frame_idx += 1
        if frame_idx % 20 == 0:
            print(f"  Processed {frame_idx}/{MAX_FRAMES} frames...")

    cap.release()
    out.release()
    t_total = time.time() - t_start
    proc_fps = frame_idx / t_total if t_total > 0 else 0

    # Save CSV
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 60)
    print("VIDEO DETECTION TEST COMPLETED!")
    print(f"  Frames processed: {frame_idx} in {t_total:.2f}s ({proc_fps:.1f} FPS)")
    print(f"  Total vehicle detections: {len(df):,d}")
    print(f"  Class breakdown:")
    for c, cnt in df["class_name"].value_counts().items():
        print(f"    - {c}: {cnt:,d} detections")
    print(f"  Annotated Video saved to: {OUTPUT_VIDEO}")
    print(f"  Detections CSV saved to : {OUTPUT_CSV}")
    print("=" * 60)

if __name__ == "__main__":
    main()
