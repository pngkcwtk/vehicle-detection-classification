"""
Test and Evaluate Fine-tuned YOLOv8 Model (best.pt)
===================================================
Runs inference on sample AIC21 frames, draws bounding boxes,
and compares with original yolov8n.pt.
Outputs annotated images to test_detection_results/
"""

from pathlib import Path
from ultralytics import YOLO
import cv2

PROJECT_ROOT = Path.cwd()  # run from the project root
MODEL_PATH = PROJECT_ROOT / "model_detect" / "best.pt"
OLD_MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"
OUTPUT_DIR = PROJECT_ROOT / "test_detection_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Select diverse test frames across different cameras and conditions
SAMPLE_FRAMES = [
    PROJECT_ROOT / "aic21_prepared" / "frames_1fps" / "cam_1" / "cam_1_frame_000000_t00000.00.jpg",
    PROJECT_ROOT / "aic21_prepared" / "frames_1fps" / "cam_1" / "cam_1_frame_000300_t00300.00.jpg",
    PROJECT_ROOT / "aic21_prepared" / "frames_1fps" / "cam_5" / "cam_5_frame_000050_t00050.00.jpg",
    PROJECT_ROOT / "aic21_prepared" / "frames_1fps" / "cam_7_rain" / "cam_7_rain_frame_000100_t00100.00.jpg",
]

def main():
    print("=" * 60)
    print("Testing Fine-tuned YOLOv8 Model (best.pt)")
    print(f"Model path: {MODEL_PATH}")
    print("=" * 60)

    if not MODEL_PATH.exists():
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        return

    model = YOLO(str(MODEL_PATH))
    print(f"Model classes: {model.names}\n")

    for img_path in SAMPLE_FRAMES:
        if not img_path.exists():
            print(f"Warning: {img_path.name} not found, skipping.")
            continue

        print(f"\nProcessing: {img_path.name}")
        # Run prediction with conf=0.25, imgsz=640
        results = model.predict(source=str(img_path), conf=0.25, imgsz=640, verbose=False)[0]

        # Count detections by class
        counts = {}
        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            counts[cls_name] = counts.get(cls_name, 0) + 1

        print(f"  Total vehicles detected: {len(results.boxes)}")
        for c, n in sorted(counts.items()):
            print(f"    - {c}: {n}")

        # Save annotated image
        annotated_img = results.plot()
        out_name = f"pred_best_{img_path.stem}.jpg"
        out_path = OUTPUT_DIR / out_name
        cv2.imwrite(str(out_path), annotated_img)
        print(f"  Saved annotated preview: {out_path.name}")

    print("\n" + "=" * 60)
    print(f"All test previews saved to: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
