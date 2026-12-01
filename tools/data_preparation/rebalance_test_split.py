"""
Rebalance Test Split for Vehicle Classification Dataset
=======================================================
Moves 10% of COCO crops from train to test for each class,
ensuring all 5 vehicle classes (especially bicycle and motorcycle)
are properly represented in the test set.

Then regenerates manifest.csv and summary.txt.
"""

import csv
import random
import shutil
from pathlib import Path
from collections import defaultdict

DATASET_ROOT = (Path.cwd() / r"vehicle_classification_dataset")
CLASSES = ["bicycle", "car", "motorcycle", "bus", "truck"]
COCO_TEST_RATIO = 0.10  # 10% of COCO train moved to test
RANDOM_SEED = 42

def main():
    print("=" * 60)
    print("Rebalancing Test Split with COCO Crops")
    print("=" * 60)

    random.seed(RANDOM_SEED)

    train_dir = DATASET_ROOT / "train"
    test_dir = DATASET_ROOT / "test"

    moved_counts = defaultdict(int)

    for cls in CLASSES:
        cls_train_dir = train_dir / cls
        cls_test_dir = test_dir / cls
        cls_test_dir.mkdir(parents=True, exist_ok=True)

        # Find all COCO files in train (starts with train2017_)
        coco_train_files = sorted(list(cls_train_dir.glob("train2017_*.jpg")))
        n_total = len(coco_train_files)
        n_move = int(n_total * COCO_TEST_RATIO)

        # Shuffle and select files to move
        random.shuffle(coco_train_files)
        files_to_move = coco_train_files[:n_move]

        for f in files_to_move:
            dst = cls_test_dir / f.name
            shutil.move(str(f), str(dst))
            moved_counts[cls] += 1

        print(f"  {cls:12s}: moved {len(files_to_move):,d} / {n_total:,d} COCO crops to test")

    print(f"\nTotal COCO crops moved to test: {sum(moved_counts.values()):,d}")

    # Regenerate manifest.csv
    print("\nRegenerating manifest.csv and summary.txt...")
    manifest_rows = []
    stats = defaultdict(lambda: defaultdict(int))

    for split in ["train", "val", "test"]:
        split_path = DATASET_ROOT / split
        for cls in CLASSES:
            cls_path = split_path / cls
            if not cls_path.exists():
                continue
            for img_file in cls_path.glob("*.jpg"):
                source = "coco" if (img_file.name.startswith("train2017_") or img_file.name.startswith("val2017_")) else "aic21"
                rel_path = f"{split}/{cls}/{img_file.name}"
                manifest_rows.append({
                    "path": rel_path,
                    "split": split,
                    "class_name": cls,
                    "source": source
                })
                stats[split][cls] += 1

    # Write manifest.csv
    manifest_path = DATASET_ROOT / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "split", "class_name", "source"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"  manifest.csv: {len(manifest_rows):,d} rows written.")

    # Write summary.txt
    summary_path = DATASET_ROOT / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Vehicle Classification Dataset (Rebalanced Test Split)\n")
        f.write("=" * 55 + "\n")
        f.write(f"Sources: COCO 2017 + AIC21 Track1\n")
        f.write(f"Classes: {', '.join(CLASSES)}\n\n")

        total_all = 0
        for s in ["train", "val", "test"]:
            s_tot = sum(stats[s].values())
            total_all += s_tot
            f.write(f"{s}:\n")
            for c in CLASSES:
                cnt = stats[s].get(c, 0)
                f.write(f"  {c:15s} {cnt:>8,d}\n")
            f.write(f"  {'TOTAL':15s} {s_tot:>8,d}\n\n")
        f.write(f"Grand total: {total_all:,d}\n")

    # Print table
    print("\n" + "=" * 60)
    print(f"{'Class':15s} {'train':>10s} {'val':>10s} {'test':>10s} {'total':>10s}")
    print("-" * 60)
    for c in CLASSES:
        tr = stats["train"].get(c, 0)
        va = stats["val"].get(c, 0)
        te = stats["test"].get(c, 0)
        tot = tr + va + te
        print(f"{c:15s} {tr:>10,d} {va:>10,d} {te:>10,d} {tot:>10,d}")
    print("-" * 60)
    print(f"{'TOTAL':15s} {sum(stats['train'].values()):>10,d} "
          f"{sum(stats['val'].values()):>10,d} "
          f"{sum(stats['test'].values()):>10,d} "
          f"{total_all:>10,d}")
    print("=" * 60)
    print("\n[DONE] Test split rebalanced successfully!")

if __name__ == "__main__":
    main()
