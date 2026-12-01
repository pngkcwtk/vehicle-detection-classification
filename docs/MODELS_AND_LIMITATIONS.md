# โมเดลและขอบเขตผลลัพธ์

## โมเดลที่ใช้จริง

1. YOLOv8m pretrained จาก Ultralytics: detection
2. ByteTrack: tracking-by-detection, กำหนด ID ไม่มี checkpoint ที่ฝึกด้วย COCO ในงานนี้
3. ConvNeXt-Nano 224: classifier ที่ทีมฝึก ใช้ 5 คลาส
4. Polygon / age / counted ID set: เงื่อนไขนับที่เขียนในโปรแกรม

Ultralytics: https://github.com/ultralytics/ultralytics
YOLOv8: https://docs.ultralytics.com/models/yolov8/
ByteTrack: https://github.com/FoundationVision/ByteTrack

## classifier checkpoint และผลเดิม

`models/convnext_nano_best.pt` มาจาก conv/best.pt
`results/classifier/config.json` และ `history.csv` เป็นไฟล์จากผลฝึกที่มีอยู่
architecture ใน runtime โหลด state dict ด้วย strict=True

ค่าจาก config: ConvNeXt-Nano, img_size=224, epochs=15, batch_size=128,
lr=0.0003, weight_decay=0.05, warmup_epochs=1, loss=focal,
label_smoothing=0.1, patience=5, workers=2, seed=42, epoch_fraction=0.3
epoch_fraction=0.3 เป็นค่าที่บันทึกจริง ต้องพิจารณาร่วมกับโค้ดฝึกต้นฉบับหากจะฝึกซ้ำ
แพ็กไม่เดาความหมายหรือการสุ่ม subset ใน implementation ที่ยังไม่ได้แนบ

ค่า validation ที่นำเสนอในสไลด์ประมาณ Macro-F1 0.863
ไฟล์ผล test เดิมที่มีอยู่บันทึก 31,263 ภาพ, accuracy 0.87544 และ macro_f1 0.81961
เป็นคนละ split จึงไม่สลับชื่อ validation/test หรือใช้คะแนนนี้แทน counting accuracy
ผลเดิมบันทึก Tesla T4 และ latency batch-size-1 ประมาณ 8 ms ต่อภาพ classifier
ไม่ใช่เวลาต่อเฟรมของระบบรวม และไม่ได้วัดค่าเหล่านี้ใหม่ในการแพ็ก ZIP

## detector fine-tuning experiment

`models/experimental/yolov8s_finetuned_best.pt` คือ model_detect/best.pt
เริ่มจาก YOLOv8s แล้ว fine-tune บน COCO vehicle subset
ไม่ได้ใช้เป็น detector เริ่มต้นใน final counting pipeline

ผลเปรียบเทียบเดิมใน results/detector_comparison:
36 เฟรม, 12 กล้อง/สภาพอากาศ, imgsz=960, conf=0.25, CPU
fine-tuned s เฉลี่ย 332.5 ms/เฟรม, pretrained m 632.8 ms/เฟรม
จำนวนกรอบมากกว่าไม่ได้แปลว่าแม่นกว่า และรุ่น s/m ต่างขนาดกัน
ยังไม่มี bbox ground truth สำหรับสรุป precision/recall/mAP ของการเปรียบเทียบนี้

## ข้อจำกัดของ final pipeline

- ID switch/fragmentation อาจทำให้นับรถเดิมซ้ำ
- 5 เฟรมแรกอาจเป็นภาพรถเล็กหรือถูกบัง ทำให้โหวตคลาสผิด
- classify_vehicle_crop ไม่มี confidence threshold สำหรับ unknown
  unknown ใช้กับ crop ที่ไม่ถูกต้อง ไม่ใช่การคัดภาพที่ classifier ไม่มั่นใจ
- เมื่อคะแนนโหวตเท่ากัน ใช้พฤติกรรม Counter.most_common ของ Python ตามลำดับพบ
- ระบบนับการปรากฏในพื้นที่ ไม่ใช่การผ่านเส้นตามทิศทาง
- รถที่เริ่มต้นอยู่ในโซนก็อาจถูกนับเมื่อสะสม observation ครบ
- เปลี่ยน clip/start/end/FPS/frame_skip/confidence อาจทำให้ ID และยอดนับเปลี่ยน
- ตัวเลข JSON/overlay เป็นผลของระบบ ไม่ใช่จำนวนรถจริงที่ยืนยันแล้ว

ไฟล์ original_counting_output.mp4 เป็นผลลัพธ์เดิม ไม่อ้างว่าตรงแบบ byte-for-byte
กับการรัน sample ที่ re-encode บน dependency/hardware อีกชุด
