# สรุปชุดข้อมูลสำหรับส่งทีม Classification

## โฟลเดอร์ที่ต้อง ZIP

**ZIP เฉพาะ classification_ready/ โฟลเดอร์นี้** ไม่ ZIP vehicle_classification_dataset_grouped_v5 ทั้งหมด เพราะราก v5 ยังมี train/val/test ต้นฉบับ, manifest เดิม, review_records และ classification_copy_review ซึ่งเป็นข้อมูลประวัติ/ภาพที่แยกออก ไม่ใช่ล็อตส่ง การรวมทั้งหมดอาจทำให้ทีมโหลดภาพเดิมซ้ำหรือใช้ split ผิด

```
classification_ready/
├── aic21/
│   ├── train/  # กล้อง → คลาส → รูป
│   ├── valid/  # กล้อง → คลาส → รูป
│   ├── test/   # กล้อง → คลาส → รูป
│   └── manifest.csv
├── coco/
│   ├── train/  # คลาส → รูป
│   ├── valid/  # คลาส → รูป
│   ├── test/   # คลาส → รูป
│   └── manifest.csv
├── manifest.csv
├── visually_reviewed_subset.csv
├── camera_groups.csv
├── clip_groups.csv
├── location_groups.csv
├── README_TH.md
├── SPLIT_REPORT_TH.md
└── HANDOFF_SUMMARY_TH.md
```

## จำนวนล่าสุดก่อนส่ง

| Source | train | valid | test | รวม |
|---|---:|---:|---:|---:|
| AIC21 | 99,242 | 21,970 | 23,686 | 144,898 |
| COCO | 60,651 | 7,582 | 7,577 | 75,810 |
| รวม | 159,893 | 29,552 | 31,263 | 220,708 |

แยกภาพที่พบปัญหาในการเลือกตัวอย่างเพิ่ม 4 ภาพออกแล้ว รวมภาพที่เก็บนอกล็อต 619 ภาพ ไม่ลบหรือแก้ไบต์ของรูปภาพ

## คลาสและเกณฑ์

มี car, truck, bus, motorcycle, bicycle โดยกระบะทุกแบบรวมแบบครอบท้าย = truck; minivan = car ใช้กติกาเดียวกันทั้ง AIC21/COCO เป็น taxonomy ที่ปรับสำหรับงานนี้ ไม่ใช่ annotation COCO เดิมทั้งหมด

## วิธีโหลด

manifest.csv ที่รากใช้ path relative ต่อ classification_ready ส่วน manifest.csv ใน aic21/coco ใช้ path relative ต่อ source นั้น อ่าน label จาก class_name และ split จาก split

สำหรับ AIC21 อย่าใช้ ImageFolder ที่ train โดยตรง เพราะชั้นแรกเป็นกล้อง ให้อ่านตาม manifest หรืออ่านโฟลเดอร์ class ภายในกล้อง เก็บ source_video/source_frame ไว้ใน manifest แม้ยุบชั้นคลิปออกแล้ว

train ใช้ฝึก, valid ใช้เลือกโมเดลและปรับค่า, test ใช้ประเมินหลังพัฒนา ควรรายงานผลแยก source/class และไม่สุ่มแบ่งรูปทีละภาพใหม่

## การแยกข้อมูลและขอบเขตความมั่นใจ

AIC21 รวมกลุ่มสถานที่ที่พบฉากทับซ้อนและกลุ่มที่ยังสงสัยแบบเผื่อความเสี่ยง 3 กลุ่ม:

- train: cam_4/5/6/7
- valid: cam_1/2/3/10/11/12/13
- test: cam_8/9/14/15/16/17/18/19/20

กลุ่มนี้เป็นการรวมเชิงอนุรักษ์ ไม่ได้ยืนยันด้วย GPS ว่าทุกกล้องในกลุ่มเป็นแยกเดียวกัน COCO แบ่งใหม่ตาม original image ID ใกล้ 80/10/10 ด้วย seed 20261017 ไม่คง official train2017/val2017 เป็น split ประเมินเดิม

ตรวจไฟล์และ hash ครบทั้งล็อต ส่วน label ตรวจภาพจริงเฉพาะบางส่วน: visually_reviewed_subset.csv ปัจจุบันมี 2,648 ภาพที่ยังอยู่ในล็อต ไม่ใช่การรับรอง label ครบ 220,708 ภาพ ยังไม่ได้ทำ vehicle re-identification ข้ามทุกกลุ่มหรือ near-duplicate ทางภาพทั้งชุด จึงไม่รับรองว่าไม่มีรถคันเดียวกันข้ามกลุ่มที่ยังไม่รู้จัก

ผล audit ล่าสุดอยู่ ../classification_copy_review/LEAKAGE_RECHECK_TH.md; ภาพที่แยกออกอยู่ ../classification_copy_review/held_out; บันทึก 4 ภาพที่แยกเพิ่มอยู่ HANDOFF_ADDITIONAL_HELD_OUT.csv ภายใน classification_copy_review


## ผลตรวจสุดท้ายหลังแยก 4 ภาพ

ตรวจ SHA256 และ inventory ครบ 220,708 ภาพ: ผิดพลาด 0, ไฟล์หาย 0, ไฟล์นอก manifest 0; กลุ่มข้าม split ทุกการตรวจเป็น 0 (ภาพเหมือนกันทุกไบต์/คลิป/เฟรม/กล้อง/ภาพต้นฉบับ COCO/กลุ่มสถานที่ที่กำหนด) เก็บภาพนอกล็อตครบ 619 ภาพ รวมกับล็อตส่งเป็น 221,327 ภาพเท่าจำนวนก่อนตรวจ ไม่มีการลบภาพ
