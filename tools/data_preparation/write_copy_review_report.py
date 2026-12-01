import json,csv,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'vehicle_classification_dataset_grouped_v5';OUT=ROOT/'classification_copy_review'
s=json.loads((OUT/'COPY_FINAL_SUMMARY.json').read_text());a=json.loads((OUT/'AUDIT_SUMMARY.json').read_text())
with open(OUT/'COPY_APPLIED_MOVES.csv',encoding='utf-8-sig',newline='') as f:moves=list(csv.DictReader(f))
if (OUT/'COPY_FOLLOWUP_CORRECTIONS.csv').exists():
 with open(OUT/'COPY_FOLLOWUP_CORRECTIONS.csv',encoding='utf-8-sig',newline='') as f:followups=list(csv.DictReader(f))
 for fix in followups:
  for r in moves:
   if r['new_path']==fix['old_path']:r.update(new_path=fix['new_path'],new_class=fix['new_class'])
with open(OUT/'CLASSIFICATION_COPY_MANIFEST.csv',encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
policy=collections.Counter((r['old_class'],r['new_class']) for r in moves if r['action']=='class_correction')
table='\n'.join(f"| {k} | {v:,} |" for k,v in s['by_class'].items())
splits='\n'.join(f"| {k} | {v:,} |" for k,v in s['by_split'].items())
corrections='\n'.join(f"| {k[0]} → {k[1]} | {v:,} |" for k,v in sorted(policy.items()))
held='\n'.join(f"- `{k}`: {v:,} ภาพ" for k,v in s['held_out_by_reason'].items())
text=f'''# ผลตรวจล็อต classification: train / val / test - Copy

วันที่ 17 ตุลาคม 2026 — รายงานนี้ใช้กับโฟลเดอร์ `train - Copy`, `val - Copy`, `test - Copy` เท่านั้น

## ควรอิงคลาส COCO หรือไม่

ใช้ชื่อคลาส COCO เป็นฐาน และใช้กติกาเดียวกันทั้ง AIC21 และ COCO: **กระบะ = truck, minivan = car** ตามคำสั่งผู้ใช้ ชุดนี้จึงเป็น taxonomy ที่ปรับจาก COCO ไม่ใช่ label COCO ดั้งเดิม 100% หากเปรียบเทียบ benchmark COCO ต้องใช้ label ดั้งเดิมสำหรับการประเมินนั้น

| คลาส | เกณฑ์ใช้งานในล็อตนี้ |
|---|---|
| car | รถเก๋ง, SUV, minivan และรถตู้โดยสารขนาดเล็กที่เห็นลักษณะชัด |
| truck | กระบะ รวมกระบะมีหลังคาครอบ, รถบรรทุก, หัวลาก/พ่วง, รถตู้บรรทุกที่เห็นลักษณะชัด |
| bus | รถเมล์ รถบัส และรถโดยสารขนาดใหญ่/มินิบัสที่เห็นลักษณะชัด |
| motorcycle | รถจักรยานยนต์และสกู๊ตเตอร์ |
| bicycle | จักรยาน |

ภาพหน้ารถอย่างเดียวที่แยก SUV/กระบะไม่ได้, RV/motorhome และภาพที่ไม่แน่ใจ เก็บออกจากล็อตใน `held_out/uncertain` ไม่บังคับเดาคลาส

## ผลที่ทำจริง

- ก่อนแก้ {s['initial_images']:,} ภาพ; หลังแก้ในสามโฟลเดอร์ Copy เหลือ **{s['export_images']:,} ภาพ**
- แก้คลาส **{s['class_corrections']:,} ภาพ**: AIC21 {s['corrections_by_source'].get('aic21',0):,}, COCO {s['corrections_by_source'].get('coco',0):,}
- แยกเก็บนอกล็อต **{s['held_out_images']:,} ภาพ** โดยไม่ลบภาพ
- ไม่เปลี่ยน split หรือ source, ไม่แก้ไบต์ของภาพ, ไม่แก้ชุด v5 ต้นฉบับที่ไม่มีคำว่า Copy
- ตรวจ SHA256 หลังย้ายครบ {s['initial_images']:,} ภาพ: ผิดพลาด {len(s['hash_verification_errors'])} รายการ; inventory ตรงกับ manifest
- manifest ต้นฉบับ `manifest.csv` ไม่เปลี่ยนแปลง

### จำนวนภาพส่งออก

| คลาส | ภาพ |
|---|---:|
{table}

| Split | ภาพ |
|---|---:|
{splits}

### การเปลี่ยนคลาส

| การเปลี่ยน | ภาพ |
|---|---:|
{corrections}

### ภาพที่เก็บออกจากล็อต

{held}

`duplicate_copy` คือไฟล์ที่มีเนื้อหาเหมือนกันทุกไบต์ เก็บหนึ่งตัวแทนที่ตรวจแล้วในล็อต; ถ้าตัวแทนไม่ชัดเจน เก็บทั้งกลุ่มออกจากล็อต

## ขอบเขตการตรวจภาพ: ต้องอ่านก่อนส่งทีม

ตรวจเปิดไฟล์และ hash **ครบทุกภาพ** แต่ตรวจความหมายของภาพด้วยสายตา **{s['direct_visual_review_unique_images']:,} ภาพที่ไม่ซ้ำ path** เท่านั้น ไม่ใช่ตรวจ label ด้วยสายตาครบสองแสนกว่าภาพ

- ชุดหลัก 2,736 ภาพ: stratified random 513, ตัวอย่างเสี่ยงจาก detector 480, ภาพ crop เล็ก 96, และเพิ่ม AIC21 bus/motorcycle อีก 1,647 ภาพ
- ภาพใน AIC21 bus เดิมครบ 1,632 และ motorcycle เดิมครบ 171 ภาพ ได้รับการตรวจในชุดนี้
- ตรวจเพิ่มภาพใกล้เคียงในฉากเดียวกัน 427 ภาพ โดยเปิดดู contact sheet ทุกภาพ; การค้นหาด้วย RGB similarity เป็นเพียงตัวเลือกภาพ ไม่ใช่การตัดสิน label อัตโนมัติ
- ตรวจภาพตัวแทนไฟล์ซ้ำทุกกลุ่ม 58 กลุ่ม; ใช้ผลกับไฟล์ hash เดียวกัน
- ตัวอย่างเสี่ยงมีอัตราพบปัญหาสูงตามวิธีเลือก ห้ามนำอัตราผิดในตัวอย่างนี้ไปประมาณทั้ง dataset

**`VISUALLY_VERIFIED_FIRST_BATCH.csv` มี {s['visually_reviewed_export_images']:,} ภาพที่อยู่ในล็อตและผ่านการตรวจภาพจริงในรอบนี้** เหมาะใช้เป็นชุดเริ่มงานหากต้องการเฉพาะภาพที่ได้เปิดตรวจแล้ว ส่วนล็อตเต็มยังมี `not_individually_visually_reviewed` ระบุไว้ใน manifest จึงยังรับรอง label ทั้งล็อตไม่ได้

พบ false crop อาคาร CHEVROLET และป้ายร้านใน AIC21; ย้อนดูวิดีโอต้นทางยืนยันบริบท (`source_context_1532.jpg`) และยืนยัน Hummer SUV ว่าเป็น car (`source_context_374.jpg`) ภาพใกล้เคียงที่เปิดดูและยืนยันแล้วได้รับการแก้ไขด้วย การค้นหาครั้งนี้ไม่รับรองว่าพบ false crop ทั้งหมด

## COCO: provenance และกติกาที่ปรับเอง

เทียบ annotation ทางการ COCO 2017 ครบ 76,129 crop: annotation หาย 0, image ID ไม่ตรง 0, คลาสโฟลเดอร์ไม่ตรง annotation 0, crowd annotation 0

ดังนั้น SUV/minivan บางภาพที่อยู่ truck เป็น label ใน COCO ต้นทางจริง ไม่ใช่หลักฐานว่าโค้ดแยกโฟลเดอร์ผิด การแก้ {s['corrections_by_source'].get('coco',0):,} ภาพ COCO ในรอบนี้บันทึกเป็น `custom_policy_override` พร้อม `source_category` เดิม ไม่ควรเรียกทั้งหมดว่า annotation ผิด การตรวจ provenance นี้ไม่ได้เทียบพิกเซล crop กับ bounding box บนภาพ COCO ต้นฉบับ

อ้างอิง: [COCO Dataset](https://cocodataset.org/#explore), [COCO API ทางการ](https://github.com/cocodataset/cocoapi)

## Data leakage และคุณภาพ

- หลังแก้: exact duplicate คงเหลือในล็อต {s['export_exact_duplicate_groups']} กลุ่ม; exact duplicate ข้าม train/val/test {s['export_cross_split_exact_duplicate_groups']} กลุ่ม
- source group ข้าม split {s['export_cross_split_source_groups']} กลุ่ม: AIC21 ใช้ leakage_group ต้นทาง; COCO ใช้ original image ID ไม่ใช่ชื่อ annotation/crop
- การตรวจนี้ไม่ใช่ vehicle re-identification จึงยังไม่ยืนยันว่ารถคันเดียวกันไม่ปรากฏในคนละกล้อง/วิดีโอ/ภาพต้นทาง การรับรองเรื่อง identity ต้องมี track ID หรือการตรวจเชื่อมโยงข้ามแหล่งเพิ่ม
- ก่อนแก้มี crop ด้านสั้น <16px {a['short_side_under16']:,}, <24px {a['short_side_under24']:,}, <32px {a['short_side_under32']:,}; ไม่ได้ย้ายออกทั้งหมดตามขนาดอย่างเดียว ใช้ width/height ใน manifest เลือกนโยบายคุณภาพต่อได้
- car หลังแก้คิดเป็น {s['by_class']['car']/s['export_images']*100:.1f}% ของล็อต ต้องคำนึงถึง class imbalance เมื่อ train และรายงานผลแยกคลาส
- test ของล็อตนี้เป็น AIC21 ทั้งหมด ควรรายงานผลแยกตาม source/domain; การเปลี่ยน train/val/test เพื่อทดลองใหม่ควรทำเป็น dataset version แยก

## ไฟล์ที่ทีมควรใช้

1. `CLASSIFICATION_COPY_MANIFEST.csv` — รายการล็อตเต็มหลังแก้ พร้อม path ที่มีคำว่า Copy, current class, source category, SHA256, ขนาด, split และสถานะตรวจภาพ
2. `VISUALLY_VERIFIED_FIRST_BATCH.csv` — subset ที่ผ่านการตรวจภาพจริงและยังอยู่ในล็อต
3. `COPY_APPLIED_MOVES.csv` — บันทึกทุกการย้าย พร้อม path ก่อน/หลังและเหตุผล
   `COPY_FOLLOWUP_CORRECTIONS.csv` บันทึกการแก้ภายหลัง: sample 663 จาก bicycle เป็น truck หลังเปิด crop เดี่ยว เห็นเป็นรถบรรทุกตู้สีขาว ตารางและ manifest ในรายงานนี้รวมการแก้ดังกล่าวแล้ว จำนวนแก้คลาสนับภาพไม่ซ้ำ
4. `HELD_OUT_MANIFEST.csv` และ `held_out/` — ภาพที่แยกออกสำหรับตรวจเอง
5. `CLASS_EXAMPLES_OVERVIEW.jpg` และ `class_examples_*.jpg` — ตัวอย่างจริงจาก dataset; `CLASS_EXAMPLES_INDEX.csv` ชี้กลับไปยังไฟล์ต้นทาง

อย่าใช้ `manifest.csv` ที่ราก v5 สำหรับล็อต Copy เพราะไฟล์นั้นชี้ไปยังชุดเดิม และอย่าชี้ ImageFolder ที่ `train - Copy` โดยตรง เพราะชั้นแรกคือ source (`aic21/coco`) ไม่ใช่ class ให้ใช้ manifest หรือโหลดโฟลเดอร์ class ภายในแต่ละ source
'''
(OUT/'COPY_REVIEW_REPORT_TH.md').write_text(text,encoding='utf-8')
if (OUT/'COPY_CLIP_GROUP_SUMMARY.json').exists():
 text=text.replace('ให้ใช้ manifest หรือโหลดโฟลเดอร์ class ภายในแต่ละ source','ให้ใช้ manifest ล่าสุด; AIC21 อยู่ที่ `<split> - Copy/aic21/<ชื่อคลิป>/<class>/<รูป>` ส่วน COCO อยู่ที่ `<split> - Copy/coco/<class>/<รูป>` ดู CLIP_GROUP_LAYOUT_TH.md และ AIC21_CLIP_GROUPS.csv')
 text+='\n\n## อัปเดตโครงสร้างตามคลิป\n\nจัด AIC21 ในล็อต Copy รวมใต้โฟลเดอร์ชื่อคลิปแล้ว แต่ละคลิปและทุกสภาพแสง/อากาศของกล้องเดียวกันอยู่ split เดียวกัน ใช้ manifest ล่าสุดเพื่อโหลด class อย่าเดา class จากโฟลเดอร์ชั้นแรก รายการ path เก่าในบันทึกการตรวจเป็นประวัติก่อนย้าย; COPY_CLIP_GROUP_MOVES.csv เชื่อมไปยัง path ปัจจุบัน\n'
 (OUT/'COPY_REVIEW_REPORT_TH.md').write_text(text,encoding='utf-8')
print('Report written',OUT/'COPY_REVIEW_REPORT_TH.md')
