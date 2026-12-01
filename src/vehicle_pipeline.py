"""Runtime adapted from the supplied counting notebook. Core counting rules unchanged."""
import json
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("VEHICLE_CONFIG", ROOT / "configs/runtime.json"))
CFG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

import os, cv2, logging, math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict, Counter
from ultralytics import YOLO

logging.getLogger("ultralytics").setLevel(logging.ERROR)

# ================= ตั้งค่า =================
DETECTION_MODEL_PATH = str(ROOT / CFG["detector"])  # เปลี่ยนเป็น path ของ best.pt ของทีมได้ หากต้องการใช้ YOLO ที่ fine-tune แล้ว
CLASSIFIER_PATH = str(ROOT / CFG["classifier"])
CONF = CFG["conf"]
IMGSZ = CFG["imgsz"]

# COCO class IDs: bicycle=1, car=2, motorcycle=3, bus=5, truck=7
DETECT_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

MIN_AGE = CFG["min_age"]                 # ต้องติดตามอย่างน้อยกี่เฟรมจึงจะนับ
VOTE_FRAMES = CFG["vote_frames"]             # โหวตประเภทจากภาพรถ 5 เฟรมแรกของแต่ละ Track ID
SAVE_VIDEO = CFG["save_video"]
VIDEO_SCALE = CFG["video_scale"]
CLASSIFIER_SIZE = CFG["classifier_size"]

VEHICLE_TYPES = ["bicycle", "car", "motorcycle", "bus", "truck"]
VEHICLE_COLORS = {
    "bicycle": (255, 255, 0),
    "car": (255, 180, 0),
    "truck": (0, 140, 255),
    "bus": (200, 0, 200),
    "motorcycle": (0, 220, 255),
    "unknown": (220, 220, 220)
}

# กำหนดพื้นที่นับรถด้วย Polygon (พิกัดสัดส่วน 0-1)
DEFAULT_ZONE = [(0.05, 0.35), (0.95, 0.35), (0.95, 0.70), (0.05, 0.70)]
ZONES_PER_VIDEO = CFG["zones_per_video"]

# ================= ConvNeXt-Nano architecture =================
# สร้าง architecture ให้ตรงกับ key/shape ใน checkpoint ที่แนบมา
class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.weight.numel(),), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2).contiguous()

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-6)
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.mlp = nn.ModuleDict({
            "fc1": nn.Conv2d(dim, 4 * dim, kernel_size=1),
            "fc2": nn.Conv2d(4 * dim, dim, kernel_size=1)
        })
        self.act = nn.GELU()

    def forward(self, x):
        shortcut = x
        x = self.conv_dw(x)
        x = self.norm(x)
        x = self.mlp["fc1"](x)
        x = self.act(x)
        x = self.mlp["fc2"](x)
        x = x * self.gamma.view(1, -1, 1, 1)
        return shortcut + x

class ConvNeXtNano(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        dims = [80, 160, 320, 640]
        depths = [2, 2, 8, 2]
        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0])
        )
        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.ModuleDict()
            if i > 0:
                stage["downsample"] = nn.Sequential(
                    LayerNorm2d(dims[i-1]),
                    nn.Conv2d(dims[i-1], dims[i], kernel_size=2, stride=2)
                )
            stage["blocks"] = nn.Sequential(*[ConvNeXtBlock(dims[i]) for _ in range(depths[i])])
            self.stages.append(stage)
        self.head = nn.ModuleDict({
            "norm": nn.LayerNorm(dims[-1]),
            "fc": nn.Linear(dims[-1], num_classes)
        })

    def forward(self, x):
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            if i > 0:
                x = stage["downsample"](x)
            x = stage["blocks"](x)
        x = x.mean(dim=(-2, -1))
        x = self.head["norm"](x)
        return self.head["fc"](x)

# Load checkpoint และ class order จาก checkpoint โดยตรง
if not os.path.exists(CLASSIFIER_PATH):
    raise FileNotFoundError(
        f"ไม่พบ ConvNeXt checkpoint: {CLASSIFIER_PATH}\n"
        "ตรวจไฟล์ models/convnext_nano_best.pt ใน ZIP ที่แตกแล้ว"
    )

checkpoint = torch.load(CLASSIFIER_PATH, map_location="cpu", weights_only=True)
CLASS_NAMES = checkpoint.get("class_names", VEHICLE_TYPES)
classifier = ConvNeXtNano(num_classes=len(CLASS_NAMES))
classifier.load_state_dict(checkpoint["model"], strict=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classifier = classifier.to(DEVICE).eval()

# ImageNet normalization (RGB)
CLS_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
CLS_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

@torch.inference_mode()
def classify_vehicle_crop(frame, box):
    """Crop จาก YOLO bbox แล้วทำนายประเภทรถด้วย ConvNeXt-Nano"""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = frame.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return "unknown"

    crop = frame[y1:y2, x1:x2]
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (CLASSIFIER_SIZE, CLASSIFIER_SIZE), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(crop).to(DEVICE).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    tensor = (tensor - CLS_MEAN) / CLS_STD
    logits = classifier(tensor)
    pred_idx = int(logits.argmax(dim=1).item())
    return CLASS_NAMES[pred_idx]

# ByteTrack config is supplied in configs/.
detector = YOLO(DETECTION_MODEL_PATH)


def get_zone(video_path):
    name = os.path.basename(video_path)
    if name in ZONES_PER_VIDEO:
        return ZONES_PER_VIDEO[name]
    print(f"[เตือน] ยังไม่ได้ตั้งโซนให้ {name} ใช้โซนเริ่มต้น")
    return DEFAULT_ZONE


def draw_zone(img, poly):
    """แสดงขอบเขตพื้นที่นับรถเป็นเส้นเดียวสีเดียว"""
    pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], isClosed=True, color=(0, 220, 120), thickness=3, lineType=cv2.LINE_AA)
    cv2.putText(img, "COUNTING ZONE", (int(poly[0][0]), max(25, int(poly[0][1]) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 120), 2, cv2.LINE_AA)


def preview_zone(video_path, sec=5, grid=True):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("อ่านเฟรมไม่ได้")
    H, W = frame.shape[:2]
    poly = [(int(x * W), int(y * H)) for x, y in get_zone(video_path)]
    # แสดงโซนเฉพาะใน preview เพื่อช่วยปรับพื้นที่นับ
    draw_zone(frame, poly)
    plt.figure(figsize=(12, 7))
    plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), extent=[0, 1, 1, 0])
    if grid:
        plt.xticks([i / 10 for i in range(11)])
        plt.yticks([i / 10 for i in range(11)])
        plt.grid(True, color="yellow", alpha=0.5)
    plt.title(f"{os.path.basename(video_path)} | {W}x{H}")
    plt.show()


def count_vehicles(video_path, output_path="output.mp4", start_sec=0, end_sec=None, frame_skip=1):
    """YOLO Detection -> ByteTrack ID -> ConvNeXt Classification -> นับ ID ใน Counting Zone"""
    if frame_skip < 1:
        raise ValueError("frame_skip ต้องมีค่าอย่างน้อย 1")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"เปิดวิดีโอไม่ได้: {video_path}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, int(start_sec * FPS))
    end_frame = min(int(end_sec * FPS), total_frames) if end_sec is not None else total_frames
    if start_frame >= end_frame:
        cap.release()
        raise ValueError("ช่วงเวลาเริ่มต้น/สิ้นสุดไม่ถูกต้อง")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    poly = [(int(x * W), int(y * H)) for x, y in get_zone(video_path)]
    poly_cv = np.array(poly, np.float32).reshape(-1, 1, 2)

    writer = None
    if SAVE_VIDEO:
        ow, oh = max(1, int(W * VIDEO_SCALE)), max(1, int(H * VIDEO_SCALE))
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(1, FPS / frame_skip), (ow, oh))
        if not writer.isOpened():
            cap.release()
            raise ValueError(f"สร้างไฟล์วิดีโอผลลัพธ์ไม่ได้: {output_path}")

    age = defaultdict(int)
    votes = defaultdict(Counter)
    counted_ids = set()
    totals_by_type = Counter()
    detector.predictor = None
    frame_idx = start_frame

    try:
        while frame_idx < end_frame:
            ok, frame = cap.read()
            if not ok:
                break
            current_frame = frame_idx
            frame_idx += 1
            if (current_frame - start_frame) % frame_skip != 0:
                continue

            result = detector.track(frame, persist=True, tracker=str(ROOT / "configs/bytetrack_custom.yaml"),
                                    conf=CONF, classes=list(DETECT_CLASSES.keys()),
                                    imgsz=IMGSZ, verbose=False)[0]

            if result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()
                for box, tid in zip(boxes, ids):
                    x1, y1, x2, y2 = box
                    pt = (float((x1 + x2) / 2), float(y2))
                    age[tid] += 1

                    # จำแนกเฉพาะ VOTE_FRAMES แรกของแต่ละ ID เพื่อลดเวลา inference
                    if sum(votes[tid].values()) < VOTE_FRAMES:
                        pred_type = classify_vehicle_crop(frame, box)
                        votes[tid][pred_type] += 1

                    inside = cv2.pointPolygonTest(poly_cv, pt, False) >= 0
                    if inside and age[tid] >= MIN_AGE and tid not in counted_ids:
                        vehicle_type = votes[tid].most_common(1)[0][0] if votes[tid] else "unknown"
                        totals_by_type[vehicle_type] += 1
                        counted_ids.add(tid)

                    if SAVE_VIDEO:
                        vehicle_type = votes[tid].most_common(1)[0][0] if votes[tid] else "unknown"
                        box_color = VEHICLE_COLORS.get(vehicle_type, VEHICLE_COLORS["unknown"])
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2, cv2.LINE_AA)
                        label = f"{vehicle_type} | ID {tid}"
                        if tid in counted_ids:
                            label += " | COUNTED"
                        text_y = max(24, int(y1) - 7)
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                        tx = max(0, int(x1))
                        cv2.rectangle(frame, (tx, text_y - th - 6), (tx + tw + 6, text_y + 3), (20, 20, 20), -1)
                        cv2.putText(frame, label, (tx + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.55, box_color, 2, cv2.LINE_AA)

            if SAVE_VIDEO:
                # ไม่วาดเส้น Counting Zone ทับวิดีโอผลลัพธ์ แต่ยังใช้ Polygon ในเงื่อนไขนับ
                total_unique = sum(totals_by_type.values())
                overlay = frame.copy()
                panel_w = min(W - 20, 760)
                panel_h = 120
                cv2.rectangle(overlay, (10, 10), (10 + panel_w, panel_h), (18, 22, 28), -1)
                cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
                cv2.putText(frame, f"TOTAL VEHICLES: {total_unique}", (25, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
                type_text = (f"BICYCLE: {totals_by_type['bicycle']}  CAR: {totals_by_type['car']}  "
                             f"TRUCK: {totals_by_type['truck']}  BUS: {totals_by_type['bus']}  "
                             f"MOTO: {totals_by_type['motorcycle']}")
                cv2.putText(frame, type_text, (25, 82), cv2.FONT_HERSHEY_SIMPLEX,
                            0.48, (225, 235, 245), 1, cv2.LINE_AA)
                writer.write(cv2.resize(frame, (ow, oh)))

            if (frame_idx - start_frame) % 300 == 0:
                print(f"  {frame_idx - start_frame}/{end_frame - start_frame} frames")
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return dict(totals_by_type), output_path


def print_count_summary(counts):
    total = sum(counts.values())
    print("\\n========== VEHICLE COUNT SUMMARY ==========")
    for vehicle in VEHICLE_TYPES:
        print(f"{vehicle.upper():12s}: {counts.get(vehicle, 0)}")
    print("-------------------------------------------")
    print(f"TOTAL VEHICLES: {total}")
    print("===========================================")

print("Detection model:", DETECTION_MODEL_PATH)
print("Classification model:", CLASSIFIER_PATH)
print("Classifier classes:", CLASS_NAMES)
print("Device:", DEVICE)
