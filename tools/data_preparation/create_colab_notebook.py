"""
Generator for Google Colab Notebook: Vehicle Detection YOLOv8 Training
Produces Vehicle_Detection_YOLOv8_Training.ipynb
"""

import json
from pathlib import Path

def make_cell(cell_type, source):
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")]
    }

def build_notebook():
    cells = []

    # Title
    cells.append(make_cell("markdown", """# 🚗 Vehicle Detection Model (YOLOv8) Training Pipeline
### Course Project: Vehicle Detection, Classification & Counting
**Team:** Data + Detection  
**Target Hardware:** Google Colab T4 GPU  
**Classes (5 classes):** `0: bicycle`, `1: car`, `2: motorcycle`, `3: bus`, `4: truck`

---
This notebook contains the complete pipeline for the Detection team:
1. **GPU & Environment Setup** (Verify NVIDIA T4 GPU)
2. **Dataset Preparation** (COCO Vehicle Detection Dataset + `data.yaml`)
3. **Model Training** (Transfer Learning / Fine-tuning YOLOv8 on T4 GPU)
4. **Model Evaluation** (mAP@0.5, mAP@0.5:0.95, Confusion Matrix, PR Curves)
5. **Video / Frame Inference** (Generate Bounding Boxes for Team Count)
6. **Export Deliverables** (`best.pt`, detection manifest, weights)"""))

    # Section 1
    cells.append(make_cell("markdown", "## 1. ⚙️ Hardware Check & Environment Setup\nVerify that Google Colab is running with a GPU (e.g. NVIDIA T4)."))
    cells.append(make_cell("code", """# Check GPU
!nvidia-smi

# Install Ultralytics (YOLOv8), OpenCV, PyYAML
!pip install -q ultralytics opencv-python pyyaml matplotlib"""))

    cells.append(make_cell("code", """import os
import torch
import yaml
from pathlib import Path

print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: GPU not detected. Please go to Runtime -> Change runtime type -> Select T4 GPU.")"""))

    # Section 2
    cells.append(make_cell("markdown", """## 2. 📦 Dataset Preparation
You have two easy options to get the vehicle detection dataset in Colab:
- **Option A (Recommended & Automated):** Download COCO vehicle dataset directly inside Colab (Fast, no upload needed!)
- **Option B:** Mount Google Drive if you uploaded a custom `dataset.zip`"""))

    cells.append(make_cell("code", """# ==========================================
# Option A: Automated Direct Download inside Colab
# Downloads COCO vehicle annotations & images directly
# ==========================================
import urllib.request
import zipfile
import json
from collections import defaultdict
from tqdm import tqdm

DATASET_DIR = Path("/content/vehicle_yolo_dataset")
(DATASET_DIR / "images" / "train").mkdir(parents=True, exist_ok=True)
(DATASET_DIR / "images" / "val").mkdir(parents=True, exist_ok=True)
(DATASET_DIR / "labels" / "train").mkdir(parents=True, exist_ok=True)
(DATASET_DIR / "labels" / "val").mkdir(parents=True, exist_ok=True)

print("Downloading annotations...")
ann_zip_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
urllib.request.urlretrieve(ann_zip_url, "/content/annotations.zip")

with zipfile.ZipFile("/content/annotations.zip", "r") as zip_ref:
    zip_ref.extractall("/content/")

print("Annotations extracted successfully!")"""))

    cells.append(make_cell("code", """# Filter Vehicle Classes and Convert to YOLO format
# Class mapping:
# COCO category IDs: 2 -> bicycle (0), 3 -> car (1), 4 -> motorcycle (2), 6 -> bus (3), 8 -> truck (4)

COCO_TO_YOLO = {
    2: 0,  # bicycle
    3: 1,  # car
    4: 2,  # motorcycle
    6: 3,  # bus
    8: 4   # truck
}

CLASS_NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]

def process_coco_split(split_name, max_images=None):
    ann_file = f"/content/annotations/instances_{split_name}2017.json"
    with open(ann_file, "r") as f:
        coco = json.load(f)

    # Map image_id to image info
    img_map = {img["id"]: img for img in coco["images"]}

    # Collect vehicle annotations per image
    img_annotations = defaultdict(list)
    for ann in coco["annotations"]:
        cat_id = ann.get("category_id")
        if cat_id in COCO_TO_YOLO and not ann.get("iscrowd", 0):
            img_annotations[ann["image_id"]].append(ann)

    print(f"Total images with vehicles in {split_name}: {len(img_annotations)}")
    
    # Target directory
    img_target = DATASET_DIR / "images" / ("train" if split_name == "train" else "val")
    lbl_target = DATASET_DIR / "labels" / ("train" if split_name == "train" else "val")

    # Select images to download
    selected_img_ids = list(img_annotations.keys())
    if max_images and len(selected_img_ids) > max_images:
        selected_img_ids = selected_img_ids[:max_images]

    print(f"Downloading and preparing {len(selected_img_ids)} images for {split_name}...")
    for img_id in tqdm(selected_img_ids):
        img_info = img_map[img_id]
        img_name = img_info["file_name"]
        w = img_info["width"]
        h = img_info["height"]

        # Download image
        img_url = f"http://images.cocodataset.org/{split_name}2017/{img_name}"
        dst_img_path = img_target / img_name
        if not dst_img_path.exists():
            try:
                urllib.request.urlretrieve(img_url, str(dst_img_path))
            except Exception as e:
                continue

        # Write YOLO label: <class_idx> <x_center> <y_center> <width> <height>
        txt_name = Path(img_name).stem + ".txt"
        dst_lbl_path = lbl_target / txt_name
        with open(dst_lbl_path, "w") as lf:
            for ann in img_annotations[img_id]:
                cls_idx = COCO_TO_YOLO[ann["category_id"]]
                bbox = ann["bbox"] # [x, y, width, height]
                xc = (bbox[0] + bbox[2] / 2.0) / w
                yc = (bbox[1] + bbox[3] / 2.0) / h
                bw = bbox[2] / w
                bh = bbox[3] / h
                lf.write(f"{cls_idx} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\\n")

# Process val split (all 870 vehicle images)
process_coco_split("val", max_images=870)

# Process train split (e.g. 5,000 images for fast high-quality fine-tuning on T4)
process_coco_split("train", max_images=5000)

print("Dataset conversion to YOLO format completed!")"""))

    # Section 3
    cells.append(make_cell("markdown", "## 3. 📄 Generate `data.yaml`\nConfigure the dataset metadata for Ultralytics YOLOv8."))
    cells.append(make_cell("code", """# Create data.yaml
data_yaml_content = {
    'path': str(DATASET_DIR.resolve()),
    'train': 'images/train',
    'val': 'images/val',
    'names': {i: name for i, name in enumerate(CLASS_NAMES)}
}

yaml_path = DATASET_DIR / "data.yaml"
with open(yaml_path, "w") as f:
    yaml.dump(data_yaml_content, f, sort_keys=False)

print(f"Saved data.yaml to {yaml_path}:")
!cat {yaml_path}"""))

    # Section 4
    cells.append(make_cell("markdown", """## 4. 🚀 Train / Fine-tune YOLOv8 on T4 GPU
We use pretrained weights (`yolov8s.pt` or `yolov8n.pt`) and fine-tune on the 5 vehicle classes.
- **Image Size:** 640x640
- **Batch Size:** 16
- **Epochs:** 30 (sufficient for transfer learning on T4)
- **Device:** 0 (NVIDIA T4)"""))

    cells.append(make_cell("code", """from ultralytics import YOLO

# Load pretrained YOLOv8 model (yolov8s for balance of speed and high accuracy, or yolov8n for ultra-lightweight)
model = YOLO("yolov8s.pt")

# Train the model
results = model.train(
    data=str(yaml_path),
    epochs=30,
    imgsz=640,
    batch=16,
    device=0,         # T4 GPU
    workers=4,
    name="yolov8_vehicle_detector",
    save=True,
    plots=True
)

print("Training finished successfully!")"""))

    # Section 5
    cells.append(make_cell("markdown", """## 5. 📊 Model Evaluation (For Team Eva)
Evaluate the trained detector:
- **mAP@0.5**
- **mAP@0.5:0.95**
- Per-class AP, Precision, Recall
- Confusion Matrix"""))

    cells.append(make_cell("code", """# Validate model on validation set
best_model_path = "/content/runs/detect/yolov8_vehicle_detector/weights/best.pt"
trained_model = YOLO(best_model_path)

val_results = trained_model.val(data=str(yaml_path), split="val")

print(f"mAP@0.5: {val_results.box.map50:.4f}")
print(f"mAP@0.5:0.95: {val_results.box.map:.4f}")"""))

    cells.append(make_cell("code", """# Display training plots (Confusion Matrix, PR Curve, Loss Curves)
from IPython.display import Image, display

plots = [
    "/content/runs/detect/yolov8_vehicle_detector/confusion_matrix.png",
    "/content/runs/detect/yolov8_vehicle_detector/results.png",
    "/content/runs/detect/yolov8_vehicle_detector/PR_curve.png"
]

for p in plots:
    if os.path.exists(p):
        print(f"Displaying: {p}")
        display(Image(filename=p))"""))

    # Section 6
    cells.append(make_cell("markdown", """## 6. 🎥 Video / Frame Inference (For Team Count)
Run the trained detector on a test video or CCTV frames, outputting bounding box coordinates in CSV format for the **Count team** (who will feed them to ByteTrack / DeepSORT)."""))

    cells.append(make_cell("code", """import cv2
import pandas as pd

def run_detection_pipeline(video_path, output_csv="detections_for_team_count.csv", conf_thresh=0.25):
    \"\"\"
    Detects vehicles in each frame of video and outputs structured CSV:
    [frame_id, class_name, confidence, x1, y1, x2, y2]
    \"\"\"
    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    records = []

    print(f"Running inference on {video_path}...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = trained_model.predict(frame, conf=conf_thresh, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = CLASS_NAMES[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()

            records.append({
                "frame_id": frame_id,
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "x1": round(xyxy[0], 2),
                "y1": round(xyxy[1], 2),
                "x2": round(xyxy[2], 2),
                "y2": round(xyxy[3], 2)
            })

        frame_id += 1
        if frame_id % 300 == 0:
            print(f"Processed {frame_id} frames...")

    cap.release()
    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"Done! Saved {len(df)} vehicle detections to {output_csv}")
    return df

# Example usage (upload a sample video like cam_5.mp4 to test):
# df_results = run_detection_pipeline("/content/cam_5_sample.mp4")"""))

    # Section 7
    cells.append(make_cell("markdown", """## 7. 💾 Download & Save Deliverables
Download the trained `best.pt` model weights and outputs to your local machine or Google Drive."""))

    cells.append(make_cell("code", """from google.colab import files

# Download the best trained weights
files.download(best_model_path)
print("Model download prompt initiated!")"""))

    notebook_content = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    output_path = (Path.cwd() / r"Vehicle_Detection_YOLOv8_Training.ipynb")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(notebook_content, f, indent=2, ensure_ascii=False)

    print(f"Generated Colab Notebook at: {output_path}")

if __name__ == "__main__":
    build_notebook()
