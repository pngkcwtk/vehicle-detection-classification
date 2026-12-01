import csv
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT = Path.cwd()  # run from the project root
FRAMES_ROOT = ROOT / "aic21_prepared" / "frames_1fps"
DETECTIONS = ROOT / "aic21_yolo_vehicle_detections" / "detections_manifest.csv"
OUT_ROOT = ROOT / "aic21_cvat_yolo_tasks"

CLASS_NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def load_detections() -> dict[str, list[str]]:
    by_frame: dict[str, list[str]] = defaultdict(list)
    with DETECTIONS.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            frame_path = Path(row["frame_path"])
            rel_frame = frame_path.relative_to("aic21_prepared/frames_1fps")
            class_id = CLASS_TO_ID[row["class_name"]]
            line = " ".join(
                [
                    str(class_id),
                    row["x_center_norm"],
                    row["y_center_norm"],
                    row["width_norm"],
                    row["height_norm"],
                ]
            )
            by_frame[str(rel_frame).replace("\\", "/")].append(line)
    return by_frame


def write_zip_for_folder(folder: Path, detections: dict[str, list[str]]) -> dict[str, int]:
    task_name = folder.name
    zip_path = OUT_ROOT / f"{task_name}_cvat_yolo11.zip"
    frames = sorted(folder.glob("*.jpg"))
    total_boxes = 0
    frames_with_boxes = 0

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("obj.names", "\n".join(CLASS_NAMES) + "\n")
        zf.writestr(
            "obj.data",
            "classes = 5\nnames = obj.names\ntrain = train.txt\nbackup = backup/\n",
        )

        train_lines = []
        for frame in frames:
            arc_image = f"obj_train_data/{frame.name}"
            arc_label = f"obj_train_data/{frame.stem}.txt"
            rel_frame = str(frame.relative_to(FRAMES_ROOT)).replace("\\", "/")
            lines = detections.get(rel_frame, [])
            if lines:
                frames_with_boxes += 1
                total_boxes += len(lines)

            zf.write(frame, arc_image)
            zf.writestr(arc_label, "\n".join(lines) + ("\n" if lines else ""))
            train_lines.append(arc_image)

        zf.writestr("train.txt", "\n".join(train_lines) + "\n")

    return {
        "task": task_name,
        "zip_path": str(zip_path.relative_to(ROOT)).replace("\\", "/"),
        "frames": len(frames),
        "frames_with_boxes": frames_with_boxes,
        "boxes": total_boxes,
        "zip_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    detections = load_detections()
    rows = []
    for folder in sorted(path for path in FRAMES_ROOT.iterdir() if path.is_dir()):
        row = write_zip_for_folder(folder, detections)
        rows.append(row)
        print(row)

    manifest_path = OUT_ROOT / "cvat_tasks_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task", "zip_path", "frames", "frames_with_boxes", "boxes", "zip_mb"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with (OUT_ROOT / "README_CVAT_IMPORT.txt").open("w", encoding="utf-8") as f:
        f.write("CVAT YOLO 1.1 task packages for AIC21 provisional detections\n\n")
        f.write("Labels/classes, in order:\n")
        for idx, name in enumerate(CLASS_NAMES):
            f.write(f"{idx}: {name}\n")
        f.write("\nSuggested CVAT workflow:\n")
        f.write("1. Create/import one CVAT task per zip file.\n")
        f.write("2. Use YOLO 1.1 format when importing the dataset/annotations.\n")
        f.write("3. Review boxes and labels manually; these are YOLO predictions, not ground truth.\n")
        f.write("4. Export reviewed annotations from CVAT before cropping final classification data.\n")

    total_frames = sum(row["frames"] for row in rows)
    total_boxes = sum(row["boxes"] for row in rows)
    total_mb = sum(row["zip_mb"] for row in rows)
    print(f"tasks={len(rows)} frames={total_frames} boxes={total_boxes} zip_mb={total_mb:.2f}")


if __name__ == "__main__":
    main()
