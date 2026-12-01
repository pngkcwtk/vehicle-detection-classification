"""
Side-by-side comparison: Old yolov8n.pt vs New fine-tuned best.pt
"""
from pathlib import Path
from ultralytics import YOLO
import cv2

PROJECT_ROOT = Path.cwd()  # run from the project root
NEW_MODEL = YOLO(str(PROJECT_ROOT / "model_detect" / "best.pt"))
OLD_MODEL = YOLO(str(PROJECT_ROOT / "yolov8n.pt"))
OUTPUT_DIR = PROJECT_ROOT / "test_detection_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_CAMERAS = ["cam_1", "cam_2", "cam_4", "cam_5", "cam_7_rain"]

def main():
    print("=" * 65)
    print("DETECTION MODEL COMPARISON: Old Pretrained vs New Fine-tuned")
    print("=" * 65)

    comparison_records = []

    for cam in TEST_CAMERAS:
        cam_dir = PROJECT_ROOT / "aic21_prepared" / "frames_1fps" / cam
        if not cam_dir.exists():
            continue
        frames = sorted(list(cam_dir.glob("*.jpg")))
        if not frames:
            continue

        # Pick a frame around 10-30 seconds into the video
        idx = min(15, len(frames) - 1)
        test_frame = frames[idx]

        # Old model predict (COCO classes 1,2,3,5,7: bicycle, car, motorcycle, bus, truck)
        res_old = OLD_MODEL.predict(str(test_frame), conf=0.25, imgsz=640, classes=[1, 2, 3, 5, 7], verbose=False)[0]
        n_old = len(res_old.boxes)

        # New fine-tuned model predict
        res_new = NEW_MODEL.predict(str(test_frame), conf=0.25, imgsz=640, verbose=False)[0]
        n_new = len(res_new.boxes)

        # Class breakdown for new model
        class_summary = {}
        for b in res_new.boxes:
            cname = NEW_MODEL.names[int(b.cls[0])]
            class_summary[cname] = class_summary.get(cname, 0) + 1
        summary_str = ", ".join([f"{k}: {v}" for k, v in sorted(class_summary.items())])

        print(f"\n[{cam}] Frame: {test_frame.name}")
        print(f"  Old yolov8n.pt : {n_old:2d} vehicles detected")
        print(f"  New best.pt    : {n_new:2d} vehicles detected ({summary_str})")

        # Save annotated image for new model
        out_img = res_new.plot()
        out_path = OUTPUT_DIR / f"annotated_new_{cam}.jpg"
        cv2.imwrite(str(out_path), out_img)

        # Save annotated image for old model
        out_img_old = res_old.plot()
        out_path_old = OUTPUT_DIR / f"annotated_old_{cam}.jpg"
        cv2.imwrite(str(out_path_old), out_img_old)

    print("\n" + "=" * 65)
    print(f"Annotated test comparison images saved to: {OUTPUT_DIR}")
    print("=" * 65)

if __name__ == "__main__":
    main()
