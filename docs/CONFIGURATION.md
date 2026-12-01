# การตั้งค่าระบบ

แก้ `configs/runtime.json` ก่อนรัน หรือลอง config ใหม่โดยส่ง `--config path/to/file.json`
ไม่ต้องแก้ notebook ต้นฉบับเพื่อปรับพาธ

## Model paths

- `detector`: `models/yolov8m.pt` คือ COCO pretrained detector ที่ใช้จริง
- `classifier`: `models/convnext_nano_best.pt` คือ ConvNeXt classifier ที่ฝึกแล้ว
- `classifier_size`: 224 ต้องสอดคล้องกับ preprocessing ของ checkpoint
- อ่าน class order จาก checkpoint ไม่สลับลำดับ label เอง
- Runtime สร้าง ConvNeXt-Nano ด้วย dims [80,160,320,640] และ depths [2,2,8,2]
- RGB, resize 224x224, หาร 255, ImageNet mean [0.485,0.456,0.406]
  และ std [0.229,0.224,0.225]

ไฟล์ `models/experimental/yolov8s_finetuned_best.pt` เป็น detector สำหรับการทดลอง
class IDs 0:bicycle,1:car,2:motorcycle,3:bus,4:truck
ส่วน YOLOv8m pretrained ใช้ 1:bicycle,2:car,3:motorcycle,5:bus,7:truck
Runtime ที่แนบตั้ง IDs สำหรับ pretrained เท่านั้น หากเปลี่ยน detector ต้องแก้ DETECT_CLASSES ให้ตรง

## Polygon ต่อกล้อง

แก้ `zones_per_video` โดย key เป็นชื่อไฟล์เท่านั้น เช่น `cam_7.mp4`
พิกัด x และ y อยู่ในช่วง 0–1 ของความกว้างและความสูงภาพ
เรียงจุดรอบพื้นที่ หลีกเลี่ยงเส้น Polygon ตัดกันเอง

```json
"zones_per_video": {
  "cam_7.mp4": [[0.02,0.29],[0.83,0.15],[0.91,0.79],[0.05,0.82]],
  "cam_7_sample_10s.mp4": [[0.02,0.29],[0.83,0.15],[0.91,0.79],[0.05,0.82]]
}
```

ถ้าไม่พบชื่อไฟล์ โปรแกรมจะแจ้งเตือนและใช้ default zone จากต้นฉบับ
[(0.05,0.35),(0.95,0.35),(0.95,0.70),(0.05,0.70)]
ควรกำหนดโซนของคลิปจริงและตรวจ `.zone.png` ก่อนอ่านยอดนับ

## Counting และ output

- `vote_frames=5`: ใช้ผล argmax 5 observation แรก แล้ว majority vote ต่อ Track ID
- `min_age=8`: ต้องพบ ID สะสมอย่างน้อย 8 observation ก่อนนับ
- เมื่อเข้าเงื่อนไขนับ เก็บ ID ใน set ตลอดการรันนั้น ไม่เพิ่มซ้ำสำหรับ ID เดิม
- แต่ละ invocation เริ่ม tracker และยอดนับใหม่ ไม่สะสมข้ามการเรียกฟังก์ชัน
- `conf=0.25`, `imgsz=960` คงตามต้นฉบับ
- `video_scale=0.5` ลดเฉพาะขนาดภาพ output ไม่ใช่ขนาด frame ก่อน detection
- `frame_skip=1` ประมวลผลทุกเฟรม หากเพิ่ม คำว่า 5/8 observation จะกินเวลาจริงมากขึ้น
- `--start`, `--end`: เวลาจากจุดเริ่มวิดีโอ หน่วยวินาที
- CLI ค่าเริ่มต้น end=10; notebook ต้นฉบับ end_sec=120
- `--preview-sec` บันทึกภาพโซนและรัน counting ต่อ ไม่ใช่โหมด preview อย่างเดียว

## ByteTrack

ไฟล์ `configs/bytetrack_custom.yaml`:

| ค่า | ตั้งไว้ |
|---|---:|
| track_high_thresh | 0.25 |
| track_low_thresh | 0.1 |
| new_track_thresh | 0.3 |
| track_buffer | 90 |
| match_thresh | 0.8 |
| fuse_score | true |

track_buffer เป็นค่าตามเฟรม/การอัปเดตที่ implementation ใช้ ไม่ใช่ 90 วินาที
ระยะเวลาจริงขึ้นกับ FPS และการข้ามเฟรม
detector conf=0.25 กรองกรอบต่ำกว่านั้นก่อนเข้า tracker ทำให้ช่วง 0.1–0.25 ไม่ได้ส่งเข้ามา
หากทดลองลด confidence ต้องวัดผลใหม่และระวังกรอบผิด ไม่ถือว่าเป็นการแก้สำเร็จล่วงหน้า

เอกสาร tracker: https://docs.ultralytics.com/modes/track/

## อุปกรณ์และ dependency

Runtime เลือก CUDA ให้ classifier ถ้ามี ไม่เช่นนั้นใช้ CPU
YOLO ใช้การเลือก device ของ Ultralytics และไม่ได้บังคับหมายเลข GPU
ควรตรวจ environment ที่ notebook พิมพ์ก่อนรัน
requirements ล็อก Ultralytics, NumPy และ OpenCV ส่วน torch/torchvision ให้ใช้คู่ที่เข้ากับเครื่อง
หากต้องการบันทึก environment จริงหลังติดตั้ง ใช้ `python -m pip freeze > environment_freeze.txt`
