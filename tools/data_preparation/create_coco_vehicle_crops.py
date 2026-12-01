import csv
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path.cwd()  # run from the project root
COCO_ROOT = ROOT / "coco_dataset"
OUT_ROOT = ROOT / "coco_vehicle_crops"
ANN_ROOT = COCO_ROOT / "annotations_trainval2017" / "annotations"

TARGET_CLASSES = ["bicycle", "car", "motorcycle", "bus", "truck"]
MIN_SIDE_PX = 8


def image_dir_for(split: str) -> Path:
    if split == "train2017":
        return COCO_ROOT / "train2017"
    if split == "val2017":
        return COCO_ROOT / "val2017" / "val2017"
    raise ValueError(f"Unsupported split: {split}")


def crop_split(split: str) -> Counter:
    ann_path = ANN_ROOT / f"instances_{split}.json"
    img_dir = image_dir_for(split)
    out_split = OUT_ROOT / split
    manifest_path = OUT_ROOT / f"{split}_manifest.csv"

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
    target_ids = {
        category_id: name
        for category_id, name in categories.items()
        if name in TARGET_CLASSES
    }
    images = {img["id"]: img for img in coco["images"]}
    annotations_by_image = defaultdict(list)

    for ann in coco["annotations"]:
        class_name = target_ids.get(ann["category_id"])
        if class_name is None:
            continue
        annotations_by_image[ann["image_id"]].append((ann, class_name))

    for class_name in TARGET_CLASSES:
        (out_split / class_name).mkdir(parents=True, exist_ok=True)

    counts = Counter()
    skipped = Counter()

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "crop_path",
                "split",
                "class_name",
                "category_id",
                "image_id",
                "annotation_id",
                "source_image",
                "bbox_x",
                "bbox_y",
                "bbox_w",
                "bbox_h",
                "crop_w",
                "crop_h",
            ],
        )
        writer.writeheader()

        for idx, (image_id, anns) in enumerate(annotations_by_image.items(), start=1):
            img_info = images.get(image_id)
            if img_info is None:
                skipped["missing_image_metadata"] += len(anns)
                continue

            source_image = img_dir / img_info["file_name"]
            if not source_image.exists():
                skipped["missing_image_file"] += len(anns)
                continue

            try:
                with Image.open(source_image) as img:
                    rgb = img.convert("RGB")
                    for ann, class_name in anns:
                        if ann.get("iscrowd", 0):
                            skipped["iscrowd"] += 1
                            continue

                        x, y, w, h = ann["bbox"]
                        left = max(0, int(x))
                        top = max(0, int(y))
                        right = min(int(img_info["width"]), int(x + w + 0.9999))
                        bottom = min(int(img_info["height"]), int(y + h + 0.9999))
                        crop_w = right - left
                        crop_h = bottom - top

                        if crop_w < MIN_SIDE_PX or crop_h < MIN_SIDE_PX:
                            skipped["too_small"] += 1
                            continue

                        crop_name = f"{split}_{img_info['id']:012d}_{ann['id']:012d}.jpg"
                        rel_crop = Path(split) / class_name / crop_name
                        out_path = OUT_ROOT / rel_crop

                        if not out_path.exists():
                            rgb.crop((left, top, right, bottom)).save(
                                out_path, "JPEG", quality=95
                            )

                        counts[class_name] += 1
                        writer.writerow(
                            {
                                "crop_path": str(rel_crop).replace("\\", "/"),
                                "split": split,
                                "class_name": class_name,
                                "category_id": ann["category_id"],
                                "image_id": ann["image_id"],
                                "annotation_id": ann["id"],
                                "source_image": str(source_image.relative_to(ROOT)).replace("\\", "/"),
                                "bbox_x": x,
                                "bbox_y": y,
                                "bbox_w": w,
                                "bbox_h": h,
                                "crop_w": crop_w,
                                "crop_h": crop_h,
                            }
                        )
            except Exception:
                skipped["image_open_or_save_error"] += len(anns)
                continue

            if idx % 1000 == 0:
                print(f"{split}: processed {idx:,} images")

    summary_path = OUT_ROOT / f"{split}_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"split={split}\n")
        f.write(f"min_side_px={MIN_SIDE_PX}\n")
        for class_name in TARGET_CLASSES:
            f.write(f"{class_name}={counts[class_name]}\n")
        for reason, count in sorted(skipped.items()):
            f.write(f"skipped_{reason}={count}\n")

    return counts


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "class_names.txt").write_text(
        "\n".join(TARGET_CLASSES) + "\n", encoding="utf-8"
    )

    total = Counter()
    for split in ["train2017", "val2017"]:
        counts = crop_split(split)
        total.update(counts)
        print(split, dict(counts))

    with (OUT_ROOT / "summary.txt").open("w", encoding="utf-8") as f:
        f.write("COCO vehicle classification crops\n")
        f.write(f"source={COCO_ROOT}\n")
        f.write(f"classes={','.join(TARGET_CLASSES)}\n")
        f.write(f"min_side_px={MIN_SIDE_PX}\n")
        for class_name in TARGET_CLASSES:
            f.write(f"{class_name}={total[class_name]}\n")
        f.write(f"total={sum(total.values())}\n")

    print("total", dict(total), "all", sum(total.values()))


if __name__ == "__main__":
    main()
