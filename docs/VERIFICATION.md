# การตรวจสอบแพ็ก

ตรวจเมื่อ 2026-11-12 บน Windows, Python 3.10, CPU

- ตรวจ JSON structure ของ notebooks และ Python syntax ของ code cells ที่ไม่ใช่ Colab magic/shell
- ตรวจ Python syntax ของ CLI และ module
- โหลด YOLOv8m และ ConvNeXt checkpoint ได้ โดย classifier state dict ใช้ strict=True
- ตรวจ checksum ว่า notebook counting ต้นฉบับที่แนบตรงกับ conv ต้นฉบับ
- รัน CLI บนคลิป sample ช่วง 0–3 วินาที frame_skip=1 ครบ 24 เฟรมที่ 8 FPS
- ได้ MP4 ที่เปิดอ่านได้, JSON ยอดนับ และภาพ preview โซน
- JSON มี car=15, bus=1, truck=7, รวม=23 ในการรันทดสอบนี้
  เป็นผลโปรแกรมสำหรับ smoke test ไม่ใช่จำนวนจริงหรือผล counting evaluation
- คลิป sample มี 80 เฟรมที่ 8 FPS ความยาว 10 วินาที
- ByteTrack ใช้ lap 0.5.14 ที่ติดตั้งเฉพาะโฟลเดอร์ dependency สำหรับทดสอบใน workspace

## Environment ที่ทดสอบจริง

```json
{
  "torch": "2.0.1",
  "torchvision": "0.15.2",
  "ultralytics": "8.4.175",
  "numpy": "1.26.4",
  "opencv-python": "4.11.0.86",
  "pandas": "2.3.3",
  "matplotlib": "3.10.9",
  "scipy": "1.15.3",
  "PyYAML": "6.0.3",
  "lap": "0.5.14 (workspace-local dependency)"
}
```

requirements สำหรับ Colab ใช้ torch/torchvision ที่เข้ากับ GPU ของ Colab
จึงไม่รับรองว่าจะเหมือน environment เครื่องนี้ทุกเวอร์ชัน

## ขอบเขตการตรวจ

ไม่ได้รัน Google Colab ผ่านบัญชีผู้ใช้จริง ไม่ได้ฝึกโมเดลใหม่ ไม่ได้รันเต็ม 120 วินาที
ไม่ได้ประเมิน counting/tracking accuracy หรือแก้ ID switches
README แยกผล validation/test เดิมและการตรวจการรันแพ็กอย่างชัดเจน
