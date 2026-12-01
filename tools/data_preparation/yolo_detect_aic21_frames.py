import argparse
import csv
import shutil
from pathlib import Path

from PIL import Image
from ultralytics import YOLO


ROOT = Path.cwd()  # run from the project root
FRAMES_ROOT = ROOT / "aic21_prepared" / "frames_1fps"
OUT_ROOT = ROOT / "aic21_yolo_vehicle_detections"

TARGET_NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--preview-limit", type=int, default=100)
    return parser.parse_args()


def iter_frames(limit: int | None) -> list[Path]:
    frames = sorted(FRAMES_ROOT.glob("*/*.jpg"))
    if limit and limit > 0:
        return frames[:limit]
    return frames


def main() -> None:
    args = parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels_root = OUT_ROOT / "labels_yolo"
    previews_root = OUT_ROOT / "annotated_previews"
    labels_root.mkdir(parents=True, exist_ok=True)
    previews_root.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    target_ids = [class_id for class_id, name in model.names.items() if name in TARGET_NAMES]
    target_id_to_name = {class_id: model.names[class_id] for class_id in target_ids}

    frames = iter_frames(args.limit)
    manifest_path = OUT_ROOT / "detections_manifest.csv"
    summary_path = OUT_ROOT / "summary.txt"
    counts = {name: 0 for name in TARGET_NAMES}
    images_with_detection = 0

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_path",
                "label_path",
                "class_name",
                "class_id_coco",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "x_center_norm",
                "y_center_norm",
                "width_norm",
                "height_norm",
                "image_width",
                "image_height",
            ],
        )
        writer.writeheader()

        for index, frame_path in enumerate(frames, start=1):
            rel_frame = frame_path.relative_to(FRAMES_ROOT)
            label_dir = labels_root / rel_frame.parent
            label_dir.mkdir(parents=True, exist_ok=True)
            label_path = label_dir / f"{frame_path.stem}.txt"

            with Image.open(frame_path) as img:
                image_width, image_height = img.size

            results = model.predict(
                source=str(frame_path),
                conf=args.conf,
                imgsz=args.imgsz,
                classes=target_ids,
                verbose=False,
                save=False,
            )

            lines = []
            result = results[0]
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                images_with_detection += 1
                for box in boxes:
                    class_id = int(box.cls.item())
                    class_name = target_id_to_name[class_id]
                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    x_center = ((x1 + x2) / 2.0) / image_width
                    y_center = ((y1 + y2) / 2.0) / image_height
                    width = (x2 - x1) / image_width
                    height = (y2 - y1) / image_height
                    lines.append(
                        f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f} {conf:.6f}"
                    )
                    counts[class_name] += 1
                    writer.writerow(
                        {
                            "frame_path": str(frame_path.relative_to(ROOT)).replace("\\", "/"),
                            "label_path": str(label_path.relative_to(ROOT)).replace("\\", "/"),
                            "class_name": class_name,
                            "class_id_coco": class_id,
                            "confidence": f"{conf:.6f}",
                            "x1": f"{x1:.2f}",
                            "y1": f"{y1:.2f}",
                            "x2": f"{x2:.2f}",
                            "y2": f"{y2:.2f}",
                            "x_center_norm": f"{x_center:.6f}",
                            "y_center_norm": f"{y_center:.6f}",
                            "width_norm": f"{width:.6f}",
                            "height_norm": f"{height:.6f}",
                            "image_width": image_width,
                            "image_height": image_height,
                        }
                    )

            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            if index <= args.preview_limit and boxes is not None and len(boxes) > 0:
                preview = result.plot()
                preview_path = previews_root / rel_frame.parent / frame_path.name
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(preview[..., ::-1]).save(preview_path, "JPEG", quality=92)

            if index % 50 == 0:
                print(f"processed {index}/{len(frames)}")

    shutil.copy2(FRAMES_ROOT.parent / "manifests" / "frames_1fps_manifest.csv", OUT_ROOT / "source_frames_manifest.csv")
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("AIC21 YOLO provisional vehicle detections\n")
        f.write(f"model={args.model}\n")
        f.write(f"frames_root={FRAMES_ROOT}\n")
        f.write(f"frames_processed={len(frames)}\n")
        f.write(f"images_with_detection={images_with_detection}\n")
        f.write(f"confidence_threshold={args.conf}\n")
        f.write(f"imgsz={args.imgsz}\n")
        f.write("classes=bicycle,car,motorcycle,bus,truck\n")
        for name in TARGET_NAMES:
            f.write(f"{name}={counts[name]}\n")
        f.write(f"total_boxes={sum(counts.values())}\n")
        f.write("note=These are provisional YOLO predictions, not verified ground truth.\n")

    print(f"processed_frames={len(frames)}")
    print(f"images_with_detection={images_with_detection}")
    print(f"counts={counts}")


if __name__ == "__main__":
    main()
