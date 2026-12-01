"""
Build unified vehicle classification dataset
=============================================
1. Crop AIC21 YOLO detections from frames
2. Combine with existing COCO vehicle crops
3. Split into train / val / test
4. Generate manifest + summary

Output: vehicle_classification_dataset/
        ├── train/  (COCO train + 80% AIC21)
        │   ├── bicycle/
        │   ├── car/
        │   ├── motorcycle/
        │   ├── bus/
        │   └── truck/
        ├── val/    (COCO val + 10% AIC21)
        ├── test/   (10% AIC21)
        ├── manifest.csv
        └── summary.txt

Usage:
    python tools/build_classification_dataset.py
"""

import csv
import os
import random
import shutil
import sys
from pathlib import Path
from collections import defaultdict

# Try to import cv2 and PIL
try:
    import cv2
except ImportError:
    print("ERROR: opencv-python is required.  pip install opencv-python")
    sys.exit(1)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path.cwd()  # run from the project root

# Inputs
AIC_FRAMES_ROOT   = PROJECT_ROOT / "aic21_prepared" / "frames_1fps"
AIC_DETECTIONS_CSV = PROJECT_ROOT / "aic21_yolo_vehicle_detections" / "detections_manifest.csv"
COCO_CROPS_ROOT   = PROJECT_ROOT / "coco_vehicle_crops"

# Output
OUTPUT_ROOT = PROJECT_ROOT / "vehicle_classification_dataset"

# Crop filtering
MIN_CROP_PX   = 16    # skip crops smaller than 16px on either side
MIN_CONF      = 0.30  # skip low-confidence detections

# Split ratios for AIC21 crops (per camera to maintain diversity)
AIC_TRAIN_RATIO = 0.80
AIC_VAL_RATIO   = 0.10
AIC_TEST_RATIO  = 0.10

CLASSES = ["bicycle", "car", "motorcycle", "bus", "truck"]
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# STEP 1: Crop AIC21 detections
# ---------------------------------------------------------------------------
def crop_aic21_detections():
    """Read detection manifest, crop each bbox from the source frame."""
    print("=" * 60)
    print("STEP 1: Cropping AIC21 YOLO detections")
    print("=" * 60)

    aic_crops_dir = OUTPUT_ROOT / "_aic21_crops_tmp"
    aic_crops_dir.mkdir(parents=True, exist_ok=True)

    # Read manifest
    rows = []
    with open(AIC_DETECTIONS_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"  Total detections in manifest: {len(rows):,}")

    # Group by frame for efficient reading (read each image once)
    frame_groups = defaultdict(list)
    for row in rows:
        frame_groups[row["frame_path"]].append(row)

    print(f"  Unique frames: {len(frame_groups):,}")

    cropped = []
    skipped_small = 0
    skipped_conf  = 0
    skipped_read  = 0
    crop_id = 0

    for frame_idx, (frame_rel, dets) in enumerate(frame_groups.items()):
        if (frame_idx + 1) % 1000 == 0:
            print(f"    Processing frame {frame_idx+1}/{len(frame_groups)} "
                  f"({len(cropped):,} crops so far)")

        frame_path = PROJECT_ROOT / frame_rel
        if not frame_path.exists():
            skipped_read += len(dets)
            continue

        img = cv2.imread(str(frame_path))
        if img is None:
            skipped_read += len(dets)
            continue

        h_img, w_img = img.shape[:2]

        for det in dets:
            conf = float(det["confidence"])
            if conf < MIN_CONF:
                skipped_conf += 1
                continue

            x1 = max(0, int(float(det["x1"])))
            y1 = max(0, int(float(det["y1"])))
            x2 = min(w_img, int(float(det["x2"])))
            y2 = min(h_img, int(float(det["y2"])))

            crop_w = x2 - x1
            crop_h = y2 - y1

            if crop_w < MIN_CROP_PX or crop_h < MIN_CROP_PX:
                skipped_small += 1
                continue

            class_name = det["class_name"]
            if class_name not in CLASSES:
                continue

            crop_img = img[y1:y2, x1:x2]

            # Extract camera name from frame path
            parts = Path(frame_rel).parts
            cam_name = parts[-2] if len(parts) >= 2 else "unknown"

            crop_filename = f"aic_{cam_name}_{crop_id:07d}.jpg"
            class_dir = aic_crops_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            crop_path = class_dir / crop_filename
            cv2.imwrite(str(crop_path), crop_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

            cropped.append({
                "crop_path": str(crop_path),
                "class_name": class_name,
                "source": "aic21",
                "cam": cam_name,
                "confidence": conf,
                "crop_w": crop_w,
                "crop_h": crop_h,
                "frame": frame_rel,
            })
            crop_id += 1

    print(f"\n  AIC21 cropping done:")
    print(f"    Cropped:        {len(cropped):,}")
    print(f"    Skipped (small): {skipped_small:,}")
    print(f"    Skipped (conf):  {skipped_conf:,}")
    print(f"    Skipped (read):  {skipped_read:,}")

    # Per-class summary
    class_counts = defaultdict(int)
    for c in cropped:
        class_counts[c["class_name"]] += 1
    for cls in CLASSES:
        print(f"    {cls}: {class_counts[cls]:,}")

    return cropped


# ---------------------------------------------------------------------------
# STEP 2: Split AIC21 crops into train/val/test (stratified by camera)
# ---------------------------------------------------------------------------
def split_aic21_crops(cropped):
    """Split AIC21 crops per camera per class for diversity in all splits."""
    print("\n" + "=" * 60)
    print("STEP 2: Splitting AIC21 crops into train/val/test")
    print("=" * 60)

    random.seed(RANDOM_SEED)

    # Group by (camera, class)
    groups = defaultdict(list)
    for c in cropped:
        groups[(c["cam"], c["class_name"])].append(c)

    splits = {"train": [], "val": [], "test": []}

    for key, items in groups.items():
        random.shuffle(items)
        n = len(items)
        n_val  = max(1, int(n * AIC_VAL_RATIO))  if n > 2 else 0
        n_test = max(1, int(n * AIC_TEST_RATIO)) if n > 2 else 0
        n_train = n - n_val - n_test

        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train+n_val])
        splits["test"].extend(items[n_train+n_val:])

    for s, items in splits.items():
        print(f"  AIC21 {s}: {len(items):,}")

    return splits


# ---------------------------------------------------------------------------
# STEP 3: Assemble final dataset
# ---------------------------------------------------------------------------
def assemble_dataset(aic_splits):
    """Copy COCO crops + AIC21 crops into final train/val/test structure."""
    print("\n" + "=" * 60)
    print("STEP 3: Assembling final classification dataset")
    print("=" * 60)

    manifest_rows = []
    stats = defaultdict(lambda: defaultdict(int))  # stats[split][class] = count

    # --- 3a: Copy COCO crops ---
    coco_mapping = {
        "train2017": "train",
        "val2017":   "val",
    }
    for coco_split, target_split in coco_mapping.items():
        coco_split_dir = COCO_CROPS_ROOT / coco_split
        if not coco_split_dir.exists():
            print(f"  WARNING: {coco_split_dir} not found, skipping")
            continue

        for class_name in CLASSES:
            src_class_dir = coco_split_dir / class_name
            if not src_class_dir.exists():
                continue

            dst_class_dir = OUTPUT_ROOT / target_split / class_name
            dst_class_dir.mkdir(parents=True, exist_ok=True)

            files = list(src_class_dir.glob("*.jpg"))
            for f in files:
                dst_path = dst_class_dir / f.name
                if not dst_path.exists():
                    shutil.copy2(str(f), str(dst_path))

                rel_path = f"{target_split}/{class_name}/{f.name}"
                manifest_rows.append({
                    "path": rel_path,
                    "split": target_split,
                    "class_name": class_name,
                    "source": "coco",
                })
                stats[target_split][class_name] += 1

        print(f"  COCO {coco_split} -> {target_split}: "
              f"{sum(stats[target_split].values()):,} crops")

    # --- 3b: Copy AIC21 crops ---
    for split_name, items in aic_splits.items():
        for item in items:
            class_name = item["class_name"]
            src_path = Path(item["crop_path"])

            dst_class_dir = OUTPUT_ROOT / split_name / class_name
            dst_class_dir.mkdir(parents=True, exist_ok=True)

            dst_path = dst_class_dir / src_path.name
            if not dst_path.exists():
                shutil.copy2(str(src_path), str(dst_path))

            rel_path = f"{split_name}/{class_name}/{src_path.name}"
            manifest_rows.append({
                "path": rel_path,
                "split": split_name,
                "class_name": class_name,
                "source": "aic21",
            })
            stats[split_name][class_name] += 1

        print(f"  AIC21 -> {split_name}: {len(items):,} crops")

    return manifest_rows, stats


# ---------------------------------------------------------------------------
# STEP 4: Write manifest + summary
# ---------------------------------------------------------------------------
def write_outputs(manifest_rows, stats):
    """Write manifest.csv, summary.txt, class_names.txt."""
    print("\n" + "=" * 60)
    print("STEP 4: Writing manifest and summary")
    print("=" * 60)

    # manifest.csv
    manifest_path = OUTPUT_ROOT / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "split", "class_name", "source"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"  manifest.csv: {len(manifest_rows):,} rows")

    # class_names.txt
    cn_path = OUTPUT_ROOT / "class_names.txt"
    with open(cn_path, "w", encoding="utf-8") as f:
        f.write("\n".join(CLASSES) + "\n")

    # summary.txt
    summary_path = OUTPUT_ROOT / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Vehicle Classification Dataset\n")
        f.write("=" * 40 + "\n")
        f.write(f"Sources: COCO 2017 + AIC21 Track1 (YOLO provisional)\n")
        f.write(f"Classes: {', '.join(CLASSES)}\n")
        f.write(f"MIN_CROP_PX: {MIN_CROP_PX}\n")
        f.write(f"MIN_CONF: {MIN_CONF}\n\n")

        total_all = 0
        for split_name in ["train", "val", "test"]:
            split_total = sum(stats[split_name].values())
            total_all += split_total
            f.write(f"{split_name}:\n")
            for cls in CLASSES:
                cnt = stats[split_name].get(cls, 0)
                f.write(f"  {cls:15s} {cnt:>8,}\n")
            f.write(f"  {'TOTAL':15s} {split_total:>8,}\n\n")

        f.write(f"Grand total: {total_all:,}\n")

    # Print summary table
    print(f"\n  {'':15s} {'train':>10s} {'val':>10s} {'test':>10s} {'total':>10s}")
    print(f"  {'-'*55}")
    grand = 0
    for cls in CLASSES:
        tr = stats["train"].get(cls, 0)
        va = stats["val"].get(cls, 0)
        te = stats["test"].get(cls, 0)
        tot = tr + va + te
        grand += tot
        print(f"  {cls:15s} {tr:>10,} {va:>10,} {te:>10,} {tot:>10,}")
    print(f"  {'-'*55}")
    print(f"  {'TOTAL':15s} {sum(stats['train'].values()):>10,} "
          f"{sum(stats['val'].values()):>10,} "
          f"{sum(stats['test'].values()):>10,} "
          f"{grand:>10,}")

    print(f"\n  Output: {OUTPUT_ROOT}")


# ---------------------------------------------------------------------------
# STEP 5: Cleanup temp directory
# ---------------------------------------------------------------------------
def cleanup_temp():
    tmp_dir = OUTPUT_ROOT / "_aic21_crops_tmp"
    if tmp_dir.exists():
        print(f"\n  Cleaning up temp directory: {tmp_dir}")
        shutil.rmtree(tmp_dir)
        print("  Done.")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("Building Vehicle Classification Dataset")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output:       {OUTPUT_ROOT}\n")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Check if AIC21 crops already exist from a previous run
    aic_tmp = OUTPUT_ROOT / "_aic21_crops_tmp"
    if aic_tmp.exists() and any(aic_tmp.rglob("*.jpg")):
        print("Found existing AIC21 crops in tmp dir, skipping Step 1...")
        # Reconstruct crop list from existing files
        aic_crops = []
        for class_dir in aic_tmp.iterdir():
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            if class_name not in CLASSES:
                continue
            for f in class_dir.glob("*.jpg"):
                # Extract camera name from filename: aic_{cam_name}_{id}.jpg
                parts = f.stem.split("_")
                # cam name is between "aic" and the last numeric id
                cam_name = "_".join(parts[1:-1])
                aic_crops.append({
                    "crop_path": str(f),
                    "class_name": class_name,
                    "source": "aic21",
                    "cam": cam_name,
                    "confidence": 0.0,
                    "crop_w": 0,
                    "crop_h": 0,
                    "frame": "",
                })
        print(f"  Loaded {len(aic_crops):,} existing crops")
        class_counts = defaultdict(int)
        for c in aic_crops:
            class_counts[c["class_name"]] += 1
        for cls in CLASSES:
            print(f"    {cls}: {class_counts[cls]:,}")
    else:
        # Step 1: Crop AIC21
        aic_crops = crop_aic21_detections()

    # Step 2: Split AIC21
    aic_splits = split_aic21_crops(aic_crops)

    # Step 3: Assemble
    manifest_rows, stats = assemble_dataset(aic_splits)

    # Step 4: Write outputs
    write_outputs(manifest_rows, stats)

    # Step 5: Cleanup
    cleanup_temp()

    print("\n[DONE] Dataset ready for classification team!")


if __name__ == "__main__":
    main()
