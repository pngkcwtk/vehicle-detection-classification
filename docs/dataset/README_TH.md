# Classification dataset — แบ่งใหม่ตามกลุ่มสถานที่

```
classification_ready/
  aic21/{train,valid,test}/<กล้อง>/<class>/<รูป>
  coco/{train,valid,test}/<class>/<รูป>
```

| Source | train | valid | test |
|---|---:|---:|---:|
| aic21 | 99,242 | 21,970 | 23,686 |
| coco | 60,651 | 7,582 | 7,577 |

รวม 220,708 ภาพ คงรูปและ class เดิมทั้งหมด กระบะ = truck, minivan = car

## กลุ่ม AIC21 ที่แบ่งใหม่

- train: cam_4/5/6/7 (รวมฉากทับซ้อน 4/5/6 และรวม 7 เผื่อเป็นแนวถนนที่เกี่ยวข้อง)
- valid: cam_1/2/3/10/11/12/13 (รวมกลุ่มถนนใหญ่แบบเผื่อความเสี่ยง ไม่ได้ยืนยันว่าเป็นแยกเดียวกันทั้งหมด)
- test: cam_8/9/14/15/16/17/18/19/20 (รวมกลุ่มถนนเมืองแบบเผื่อความเสี่ยง รวมคู่ 16/17)

location_groups.csv บันทึกกลุ่มและเหตุผล รายการกล้องอยู่ camera_groups.csv ทุกคลิปของกล้องเดียวกันรวม dawn/rain/snow อยู่กับกลุ่มสถานที่นั้น ห้ามสุ่มรูปจากกลุ่มเดียวกันข้ามชุด การรวม 3 กลุ่มใหญ่เป็นวิธีเผื่อความเสี่ยงเมื่อยังไม่มี GPS/แผนที่ยืนยัน ไม่ใช่หลักฐานว่าสมาชิกทุกกล้องอยู่แยกเดียวกัน

COCO แบ่งใหม่ใกล้ 80/10/10 ด้วย seed 20261017 โดยเก็บทุก crop จาก original image ID เดียวกันไว้ด้วยกัน ชุดนี้ไม่คง official train2017/val2017 เป็น split ประเมินอีกแล้ว เก็บชื่อภาพ/annotation ต้นทางไว้ใน manifest

รวมทั้งชุด train 159,893 (72.45%), valid 29,552 (13.39%), test 31,263 (14.16%) สัดส่วนไม่ตรง 80/10/10 เพราะไม่ตัดกลุ่มสถานที่ออกจากกัน

## โหลดข้อมูล

manifest.csv ที่รากใช้ path relative ต่อ classification_ready; manifest.csv ใน aic21/coco ใช้ path relative ต่อ source นั้น class_name เป็น label, camera_id/source_video/source_frame ระบุที่มา, location_group/split_group เป็นกลุ่มสำหรับการแบ่งชุด ข้อมูล split ก่อนแบ่งใหม่อยู่ previous_split_before_location_resplit

AIC21 โหลดด้วย manifest หรืออ่าน class ภายในแต่ละกล้อง; COCO ชั้นแรกภายใน split เป็น class visually_reviewed_subset.csv คือ subset ที่เปิดตรวจภาพแล้ว ไม่ใช่การรับรอง label ทั้งล็อต ใช้ test สำหรับประเมินหลังพัฒนาและดูผลแยก source/class

## ผลการป้องกัน leakage

คู่ฉากทับซ้อนที่พบและกลุ่มที่เผื่อไว้ย้ายอยู่ split เดียวกันแล้ว ต้องอ่านผล audit ล่าสุดใน ../classification_copy_review/LEAKAGE_RECHECK_TH.md ยังไม่ได้ทำ vehicle re-identification ข้ามทั้งชุดหรือยืนยันตำแหน่งกล้องด้วย GPS จึงไม่รับรองว่าไม่มีรถคันเดียวกันข้ามกลุ่มที่ยังไม่รู้จัก

ภาพกำกวม/ใช้ไม่ได้/ซ้ำที่เคยแยกออกอยู่ ../classification_copy_review/held_out ไม่อยู่ในล็อตนี้ บันทึกการย้ายและ metadata ก่อนแบ่งใหม่อยู่ classification_copy_review/LOCATION_RESPLIT_* และ metadata_before_location_resplit


อัปเดตก่อนส่ง: แยกภาพที่พบปัญหาเพิ่ม 4 ภาพออกจากล็อต โดยยังเก็บต้นฉบับไว้ใน classification_copy_review/held_out/additional_label_review ดู HANDOFF_SUMMARY_TH.md สำหรับยอดส่งล่าสุด
