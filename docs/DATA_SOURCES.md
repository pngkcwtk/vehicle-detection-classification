# แหล่งข้อมูลและการเตรียมข้อมูล

## AIC21 / AI City Challenge 2021 Track 1

หน้าแหล่งข้อมูล: https://www.aicitychallenge.org/2021-data-and-evaluation/
เลือก Track 1: Multi-Class Multi-Movement Vehicle Counting

โครงงานใช้ 31 คลิปจาก 20 กล้อง ดึงเฟรมที่ 1 FPS ได้ 17,918 เฟรม
ใช้ YOLOv8n หากรอบเบื้องต้น crop รถและทบทวน label
ได้ภาพ classification ที่จัดส่ง 144,898 ภาพ
ไฟล์ sample ในแพ็กมาจาก Dataset_A/cam_7.mp4 ช่วง 0–10 วินาที
ดู FPS จำนวนเฟรม และวิธี re-encode ใน `data/SAMPLE_PROVENANCE.json`

คำว่า 1 FPS เป็นการดึงเฟรมสำหรับเตรียมข้อมูล classifier
ส่วน inference/counting ใช้ทุกเฟรมของวิดีโอเมื่อ frame_skip=1
อย่านำ 1 FPS ไปเป็นความเร็วของ pipeline หรือ FPS ของ input โดยอัตโนมัติ

## COCO 2017

ดาวน์โหลด: https://cocodataset.org/#download
รายละเอียดการใช้ข้อมูล: https://cocodataset.org/#termsofuse
ใช้ภาพ train2017 / val2017 และ instances annotations ของปี 2017
เลือก bicycle, car, motorcycle, bus, truck แล้ว crop ตาม annotation
คัด crop ขนาดเล็ก/กรอบรวมหลายวัตถุและทบทวน label ตามกติกาโครงงาน
ได้ภาพ classification ที่จัดส่ง 75,810 ภาพ

COCO category IDs ใน annotation คือ 2,3,4,6,8 ตามลำดับคลาสข้างต้น
อย่าสับสนกับ class IDs แบบ zero-based ของ YOLO pretrained ซึ่งเป็น 1,2,3,5,7

## แยกชุดข้อมูล classification

| Source | train | valid | test | รวม |
|---|---:|---:|---:|---:|
| AIC21 | 99,242 | 21,970 | 23,686 | 144,898 |
| COCO | 60,651 | 7,582 | 7,577 | 75,810 |
| รวม | 159,893 | 29,552 | 31,263 | 220,708 |

Train 72.45%, valid 13.39%, test 14.16%

- AIC21 train: cam_4/5/6/7
- AIC21 valid: cam_1/2/3/10/11/12/13
- AIC21 test: cam_8/9/14/15/16/17/18/19/20
- ทุกสภาพอากาศของกล้องเดียวกันอยู่กลุ่มเดียวกัน
- รวมกล้องที่พบหรือสงสัยว่าฉากเกี่ยวข้องกันอย่างเผื่อความเสี่ยง
  ไม่ใช่การยืนยันตำแหน่งทุกกล้องด้วย GPS
- COCO แบ่งตาม original image ID ด้วย seed 20261017
  ทุก crop จากภาพต้นฉบับเดียวกันอยู่ split เดียวกัน
- COCO classification split นี้เป็น split ของโครงงาน ไม่ใช่ official train/val เดิม
- กระบะ = truck, minivan = car ตาม taxonomy ของทีม
- AIC21 path: aic21/{train,valid,test}/<camera>/<class>/<image>
- COCO path: coco/{train,valid,test}/<class>/<image>
- AIC21 ต้องโหลดตาม manifest หรือ class ภายในกล้อง ไม่ใช้ ImageFolder ที่ split ตรง ๆ

metadata ที่เกี่ยวข้องอยู่ `docs/dataset/` ภาพทั้งชุดและ manifest รายภาพฉบับเต็มไม่ได้รวมใน ZIP
ชุดข้อมูลที่เตรียมแล้วอยู่ใน workspace เดิมที่ `classification_ready/data_classi.zip`
หากต้องฝึกซ้ำบน split เดิม ให้ส่งไฟล์ dataset ของทีมแยก ไม่สุ่มแบ่งภาพใหม่

## แยกจากการฝึก detector

notebook ฝึก detector ใช้ COCO train 5,000 ภาพ และ COCO val ที่มี vehicle 870 ภาพ
ใช้ YOLOv8s, 30 epochs, imgsz=640 และ batch=16 ตาม notebook ต้นฉบับ
ชุดนี้ต่างจากภาพ crop 220,708 ภาพที่ใช้กับ classification
การเลือก best checkpoint ใช้ validation จึงไม่เรียกผล validation นั้นว่า held-out test

## เอกสารต้นทางและเงื่อนไขข้อมูล

แพ็กแนบ Data License Agreement ที่มีมากับ AIC21 ใน `docs/licenses/`
การดาวน์โหลดชุดเต็มและการนำภาพไปเผยแพร่ให้ปฏิบัติตามเงื่อนไขของเจ้าของข้อมูล
ระบบ Polygon counting ของโครงงานไม่ใช่การทำ official AICity movement evaluation ครบชุด
