from ultralytics import YOLO
import os

os.chdir(r"d:\数据24\第4次实验数据及提交格式 (1)")

model = YOLO("runs/detect/traffic_signs_detector-2/weights/best.pt")

results = model.train(
    data="data.yaml",
    epochs=30,
    batch=2,
    imgsz=512,
    device="cpu",
    name="traffic_signs_ultimate",
    patience=8,
    verbose=True,
    workers=0,
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=0.5,
    mixup=0.0,
    copy_paste=0.0,
    overlap_mask=True,
    mask_ratio=4,
    dropout=0.0,
    val=True
)

print("Training completed!")