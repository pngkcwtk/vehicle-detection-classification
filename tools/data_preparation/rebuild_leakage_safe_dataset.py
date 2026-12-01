"""Build a new classification dataset with source-video-grouped AIC21 splits.

The original dataset mixed frames from each camera/video across splits. This
script assigns whole camera families to one split, keeps COCO's official
train/validation images in their original splits, and writes provenance fields
to the manifest. It writes to a separate output folder and never modifies the
existing dataset or its zip.
"""

import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vehicle_classification_dataset_grouped_v5"
MINIVAN_OVERRIDES = ROOT / "tools" / "minivan_label_overrides.csv"
DETECTIONS = ROOT / "aic21_yolo_vehicle_detections" / "detections_manifest.csv"
FRAMES = ROOT / "aic21_prepared" / "manifests" / "frames_1fps_manifest.csv"
VIDEOS = ROOT / "aic21_prepared" / "manifests" / "videos_manifest.csv"
COCO = ROOT / "coco_vehicle_crops"
CLASSES = ["bicycle", "car", "motorcycle", "bus", "truck"]
SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
MIN_CONF = 0.30
MIN_CROP_PX = 16


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def family_for(video_name):
    stem = Path(video_name).stem
    return stem.split("_")[0] + "_" + stem.split("_")[1] if "_" in stem else stem


def assign_groups(video_rows):
    # Keep day/dawn/rain/snow variants of the same camera together.
    groups = defaultdict(list)
    for row in video_rows:
        groups[family_for(row["video_name"])].append(row["video_name"])
    names = sorted(groups)
    random.Random(SEED).shuffle(names)
    assigned = {}
    targets = {s: len(names) * ratio for s, ratio in RATIOS.items()}
    counts = Counter()
    # Greedy load balance across whole camera families.
    for name in names:
        split = min(RATIOS, key=lambda s: (counts[s] - targets[s], counts[s]))
        assigned[name] = split
        counts[split] += 1
    return assigned, groups


def main():
    videos = read_csv(VIDEOS)
    frame_rows = read_csv(FRAMES)
    detections = read_csv(DETECTIONS)
    override_rows = read_csv(MINIVAN_OVERRIDES)
    override_ids = {int(r["legacy_crop_id"]): r["reason"] for r in override_rows}
    split_for_group, groups = assign_groups(videos)
    video_for_frame = {("aic21_prepared/" + r["frame_path"]): r["video_name"]
                       for r in frame_rows}
    group_for_video = {v: g for g, vs in groups.items() for v in vs}

    if DATA.exists() and any(DATA.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {DATA}")
    for split in RATIOS:
        for cls in CLASSES:
            (DATA / split / cls).mkdir(parents=True, exist_ok=True)

    rows = []
    stats = Counter()
    seen_content = {}

    # COCO official train and validation splits stay intact. There is no COCO test.
    for coco_src, target in (("train2017", "train"), ("val2017", "val")):
        for cls in CLASSES:
            src_dir = COCO / coco_src / cls
            if not src_dir.exists():
                continue
            for src in sorted(src_dir.glob("*.jpg")):
                dest = DATA / target / cls / src.name
                import shutil
                shutil.copy2(src, dest)
                rel = dest.relative_to(DATA).as_posix()
                rows.append({"path": rel, "split": target, "class_name": cls,
                             "source": "coco", "source_video": "",
                             "frame": "", "leakage_group": f"coco:{coco_src}",
                             "content_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                             "original_class": cls, "legacy_crop_id": "", "label_correction": ""})
                stats[(target, cls, "coco")] += 1

    # Crop AIC21 detections and inherit split from the source camera family.
    import cv2
    frame_dets = defaultdict(list)
    for det in detections:
        frame_dets[det["frame_path"]].append(det)
    crop_counts = Counter()
    legacy_crop_id = 0
    for frame_path, dets in frame_dets.items():
        video = video_for_frame.get(frame_path)
        if not video:
            continue
        group = group_for_video[video]
        split = split_for_group[group]
        img_path = ROOT / Path(frame_path)
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        for det in dets:
            cls = det["class_name"]
            if cls not in CLASSES or float(det["confidence"]) < MIN_CONF:
                continue
            x1, y1 = max(0, int(float(det["x1"]))), max(0, int(float(det["y1"])))
            x2, y2 = min(w, int(float(det["x2"]))), min(h, int(float(det["y2"])))
            if x2 - x1 < MIN_CROP_PX or y2 - y1 < MIN_CROP_PX:
                continue
            original_cls = cls
            correction = ""
            if legacy_crop_id in override_ids:
                if cls != "truck":
                    raise RuntimeError(f"Override {legacy_crop_id} expected truck, got {cls}")
                cls = "car"
                correction = "minivan: truck -> car; visually reviewed crop"
            current_legacy_id = legacy_crop_id
            legacy_crop_id += 1
            crop = image[y1:y2, x1:x2]
            crop_id = crop_counts[(split, cls)]
            crop_counts[(split, cls)] += 1
            filename = f"aic_{Path(video).stem}_{crop_id:07d}.jpg"
            dest = DATA / split / cls / filename
            cv2.imwrite(str(dest), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rel = dest.relative_to(DATA).as_posix()
            rows.append({"path": rel, "split": split, "class_name": cls,
                         "source": "aic21", "source_video": video,
                         "frame": frame_path, "leakage_group": f"aic21:{group}",
                         "content_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                         "original_class": original_cls, "legacy_crop_id": current_legacy_id,
                         "label_correction": correction})
            stats[(split, cls, "aic21")] += 1

    # Hard invariant: no AIC21 video family or exact image content spans splits.
    group_splits = defaultdict(set)
    hash_splits = defaultdict(set)
    for row in rows:
        group_splits[row["leakage_group"]].add(row["split"])
        hash_splits[row["content_sha256"]].add(row["split"])
    violations = {k: v for k, v in group_splits.items() if len(v) > 1}
    if violations:
        raise RuntimeError(f"Leakage groups span splits: {violations}")
    exact_duplicates = {k: v for k, v in hash_splits.items() if len(v) > 1}
    if exact_duplicates:
        raise RuntimeError(f"Exact image duplicates span splits: {len(exact_duplicates)}")

    with (DATA / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "split", "class_name", "source",
                                               "source_video", "frame", "leakage_group",
                                               "content_sha256", "original_class",
                                               "legacy_crop_id", "label_correction"])
        writer.writeheader()
        writer.writerows(rows)
    (DATA / "class_names.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    with (DATA / "video_split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["leakage_group", "source_video", "split"])
        writer.writeheader()
        for group in sorted(groups):
            for video in sorted(groups[group]):
                writer.writerow({"leakage_group": f"aic21:{group}", "source_video": video,
                                 "split": split_for_group[group]})

    summary = ["Vehicle Classification Dataset (grouped AIC21 split)",
               "AIC21 splits are grouped by camera family, including dawn/rain/snow variants.",
               "COCO train2017 and val2017 remain in their official train/val roles; COCO is not used for test.",
               "Vehicle identity across different camera videos is not available, so same physical vehicle across cameras cannot be ruled out.",
               "Output is separate from vehicle_classification_dataset and its zip.",
               f"Visually reviewed minivan overrides: {len(override_ids)} AIC21 crops; see manifest label_correction.",
               "Vehicle identity across different camera videos cannot be guaranteed without tracking IDs.",
               "", "Counts by split/class/source:"]
    for split in RATIOS:
        for cls in CLASSES:
            summary.append(f"{split:5s} {cls:12s} coco={stats[(split, cls, 'coco')]:7,d} aic21={stats[(split, cls, 'aic21')]:7,d}")
    summary += ["", f"AIC21 camera-family groups: {len(groups)}", "Assigned groups:"]
    for group in sorted(groups):
        summary.append(f"  {group}: {split_for_group[group]} ({', '.join(sorted(groups[group]))})")
    summary += ["", f"Exact content duplicates across splits: {len(exact_duplicates)}", f"Leakage group violations: {len(violations)}"]
    (DATA / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("Output:", DATA)
    print("Rows:", len(rows))
    print("Groups per split:", dict(Counter(split_for_group.values())))
    print("Exact content duplicates across splits:", len(exact_duplicates))
    print("Leakage group violations:", len(violations))
    print("Counts:")
    for key, n in sorted(stats.items()):
        print(key, n)


if __name__ == "__main__":
    main()
