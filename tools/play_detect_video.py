"""
Interactive Real-Time Vehicle Detection Player (YOLOv8)
======================================================
Runs live video inference with best.pt and displays detection in a window.

Controls:
  [SPACE] : Pause / Resume
  [R]     : Toggle ROI polygon on/off
  [+]     : Increase confidence threshold (+0.05)
  [-]     : Decrease confidence threshold (-0.05)
  [Q/ESC] : Quit

Usage:
  python play_detect_video.py
  python play_detect_video.py --video cam_5.mp4
  python play_detect_video.py --video cam_7_rain.mp4 --conf 0.3
"""

import argparse
import sys
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
    from ultralytics import YOLO
except ImportError as e:
    print(f"Missing package: {e}")
    print("Please run: pip install ultralytics opencv-python")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "model_detect" / "best.pt"
DATASET_A_DIR = PROJECT_ROOT / "AIC21_Track1_Vehicle_Counting" / "Dataset_A"
ROIS_DIR = PROJECT_ROOT / "AIC21_Track1_Vehicle_Counting" / "ROIs"

# Distinct vibrant colors for the 5 classes (BGR format)
CLASS_COLORS = {
    0: (255, 128, 0),    # bicycle: light blue
    1: (0, 255, 128),    # car: bright spring green
    2: (0, 165, 255),    # motorcycle: orange
    3: (255, 0, 255),    # bus: magenta
    4: (0, 255, 255)     # truck: yellow
}

def load_roi(video_name):
    """Attempt to load ROI polygon vertices for the camera."""
    # video_name like 'cam_1.mp4' -> 'cam_1'
    base = Path(video_name).stem.split("_")[0] + "_" + Path(video_name).stem.split("_")[1] if "_" in Path(video_name).stem else Path(video_name).stem
    # e.g. cam_1_rain -> cam_1
    cam_id = base.split("_")[0] + "_" + base.split("_")[1] if len(base.split("_")) >= 2 else base

    roi_file = ROIS_DIR / f"{cam_id}.txt"
    if not roi_file.exists():
        return None

    points = []
    with open(roi_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and "," in line:
                try:
                    x, y = map(int, line.split(","))
                    points.append([x, y])
                except ValueError:
                    continue
    if len(points) >= 3:
        return np.array(points, dtype=np.int32)
    return None

def main():
    parser = argparse.ArgumentParser(description="Live Vehicle Detection Player")
    parser.add_argument("--video", type=str, default="cam_1.mp4",
                        help="Video filename (in Dataset_A) or full path to any mp4 file")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL),
                        help="Path to YOLO weights (.pt)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Initial confidence threshold (default: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (default: 640)")
    args = parser.parse_args()

    # Resolve video path
    video_path = Path(args.video)
    if not video_path.exists():
        # Check in Dataset_A
        candidate = DATASET_A_DIR / args.video
        if candidate.exists():
            video_path = candidate
        else:
            print(f"[ERROR] Video not found: {args.video}")
            print(f"Available in Dataset_A: cam_1.mp4, cam_2.mp4, cam_4.mp4, cam_5.mp4, cam_7_rain.mp4 ...")
            return

    # Check model
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERROR] Model weights not found at: {model_path}")
        return

    print("=" * 65)
    print("LIVE VEHICLE DETECTION PLAYER")
    print("=" * 65)
    print(f"Video  : {video_path.name}")
    print(f"Model  : {model_path.name}")
    print(f"Initial Conf: {args.conf:.2f}")
    print("\nControls:")
    print("  [SPACE] : Pause / Resume")
    print("  [R]     : Toggle ROI polygon")
    print("  [+]     : Increase confidence threshold (+0.05)")
    print("  [-]     : Decrease confidence threshold (-0.05)")
    print("  [Q/ESC] : Exit")
    print("=" * 65)

    print("\nLoading YOLO model...")
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Load ROI polygon
    roi_poly = load_roi(video_path.name)
    show_roi = True

    # Setup display window
    window_name = f"Vehicle Detection - {video_path.name} (Press Q to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    conf_thresh = args.conf
    paused = False
    prev_time = time.time()
    fps_display = 0.0

    frame_idx = 0

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("\n[Video ended] Looping back to beginning...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_idx = 0
                continue

            frame_idx += 1
            t_start = time.time()

            # Run inference
            results = model.predict(frame, conf=conf_thresh, imgsz=args.imgsz, verbose=False)[0]

            # Calculate FPS
            infer_time = time.time() - t_start
            fps_display = 1.0 / infer_time if infer_time > 0 else 0.0

            # Draw detections
            class_counts = {}
            for box in results.boxes:
                cls_id = int(box.cls[0])
                cname = model.names.get(cls_id, str(cls_id))
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                class_counts[cname] = class_counts.get(cname, 0) + 1
                color = CLASS_COLORS.get(cls_id, (0, 255, 0))

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Draw label badge
                label = f"{cname} {conf:.2f}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + lw, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            # Draw ROI if enabled
            if show_roi and roi_poly is not None:
                # Semi-transparent overlay
                overlay = frame.copy()
                cv2.polylines(frame, [roi_poly], isClosed=True, color=(0, 255, 0), thickness=2)
                cv2.fillPoly(overlay, [roi_poly], color=(0, 255, 0))
                cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)
                # Label ROI
                rx, ry = roi_poly[0]
                cv2.putText(frame, "ROI Area", (rx + 5, ry + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Draw Heads-up Display (HUD) banner at top
            hud_bg = frame.copy()
            cv2.rectangle(hud_bg, (0, 0), (width, 50), (20, 20, 20), -1)
            cv2.addWeighted(hud_bg, 0.65, frame, 0.35, 0, frame)

            # Info text
            total_det = len(results.boxes)
            counts_str = " | ".join([f"{k}: {v}" for k, v in class_counts.items()]) if class_counts else "None"
            hud_text1 = f"Frame: {frame_idx}/{total_frames} | Conf: {conf_thresh:.2f} | Speed: {fps_display:.1f} FPS"
            hud_text2 = f"Detected ({total_det}): {counts_str}"

            cv2.putText(frame, hud_text1, (15, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, hud_text2, (15, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

            # Controls hint in bottom-left
            hint = "[Space] Pause | [R] ROI | [+/-] Conf | [Q] Quit"
            cv2.putText(frame, hint, (15, height - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

            display_frame = frame

        # Show frame
        cv2.imshow(window_name, display_frame)

        # Handle keypress
        key = cv2.waitKey(1 if not paused else 30) & 0xFF

        if key in (ord('q'), ord('Q'), 27):  # Q or ESC
            print("\nExiting player...")
            break
        elif key == ord(' '):  # SPACE
            paused = not paused
            status = "PAUSED" if paused else "RESUMED"
            print(f"[{status}]")
        elif key in (ord('r'), ord('R')):
            show_roi = not show_roi
            print(f"[ROI {'ON' if show_roi else 'OFF'}]")
        elif key in (ord('+'), ord('=')):
            conf_thresh = min(0.95, conf_thresh + 0.05)
            print(f"[Conf: {conf_thresh:.2f}]")
        elif key in (ord('-'), ord('_')):
            conf_thresh = max(0.05, conf_thresh - 0.05)
            print(f"[Conf: {conf_thresh:.2f}]")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
