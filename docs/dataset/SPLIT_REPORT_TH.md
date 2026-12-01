# ผลแบ่งข้อมูลใหม่ตามกลุ่มสถานที่

ใช้ชุดล่าสุดที่ classification_ready/ เท่านั้น แบ่งใหม่เรียบร้อยและตรวจ hash/inventory ครบ 220,708 ภาพแล้ว

| Split | ภาพ | สัดส่วน |
|---|---:|---:|
| train | 159,893 | 72.45% |
| valid | 29,552 | 13.39% |
| test | 31,263 | 14.16% |

AIC21 รวมสถานที่ที่ทับซ้อนและกลุ่มที่ยังสงสัยแบบเผื่อไว้:

- train: cam_4/5/6/7 — แก้ความเสี่ยงฉากเดียวกันของ cam_4/5 กับ cam_6 ข้าม train/test เดิม
- valid: cam_1/2/3/10/11/12/13 — รวมกลุ่มถนนใหญ่ไว้ด้วยกันแบบเผื่อความเสี่ยง
- test: cam_8/9/14/15/16/17/18/19/20 — รวมกลุ่มถนนเมืองไว้ด้วยกัน รวมคู่ที่ยังสงสัย cam_16/17

กลุ่มเหล่านี้เป็นการรวมเชิงอนุรักษ์เพื่อลดความเสี่ยง ไม่ใช่การยืนยันด้วย GPS ว่าสมาชิกทุกกล้องอยู่แยกเดียวกัน การแบ่งยังมีเพียง 3 กลุ่ม AIC21 ขนาดใหญ่ ผลประเมินสะท้อนความต่างระหว่างกลุ่มเหล่านี้ และจำนวนภาพไม่ได้เท่ากับจำนวนรถที่เป็นอิสระต่อกัน

COCO แบ่งใหม่ใกล้ 80/10/10 ด้วย seed 20261017 ตาม original image ID ไม่คง official train2017/val2017 เป็น train/valid เดิมแล้ว ชื่อภาพต้นทางยังอยู่ใน manifest

## ผลตรวจหลังย้าย

- ไฟล์/เนื้อหาภาพและ class ก่อน–หลังเป็นชุดเดียวกันครบ 220,708 ภาพ ไม่มีภาพหาย ไม่มี hash เปลี่ยน
- manifest ที่ราก ภายใน source และ audit ตรงกัน
- กลุ่มที่ข้าม split: exact hash 0, วิดีโอ 0, เฟรม 0, กล้อง 0, COCO original image ID 0, location_group ที่กำหนดไว้ 0
- ทุก split รวมสอง source มีครบ 5 คลาส; ควรรายงานผลแยก source/class ด้วย จำนวนคลาสและ source อยู่ LOCATION_RESPLIT_SUMMARY.json โดย AIC21 บางคลาสใน valid/test มีตัวอย่างน้อย
- ยังไม่ได้ทำ vehicle re-identification ข้ามทุกกลุ่มหรือยืนยันตำแหน่งด้วย GPS จึงไม่รับรองว่าไม่มีรถคันเดียวกันข้ามกลุ่มที่ยังไม่รู้จัก

โครงสร้างคง aic21/split/กล้อง/class/รูป และ coco/split/class/รูป อัปเดต manifest, camera_groups.csv, clip_groups.csv, location_groups.csv และภาพตัวอย่างพร้อม split ใหม่แล้ว เกณฑ์ minivan=car / กระบะ=truck คงเดิม

บันทึกการย้าย: LOCATION_RESPLIT_IMAGE_MOVES.csv และ LOCATION_RESPLIT_CAMERA_MOVES.csv; metadata ก่อนแบ่งใหม่: metadata_before_location_resplit/; ผล audit: LEAKAGE_RECHECK_TH.md


อัปเดตก่อนส่ง: แยกภาพที่พบปัญหาเพิ่ม 4 ภาพออกจากล็อต โดยยังเก็บต้นฉบับไว้ใน classification_copy_review/held_out/additional_label_review ดู HANDOFF_SUMMARY_TH.md สำหรับยอดส่งล่าสุด
