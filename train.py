from ultralytics import YOLO
import os

os.chdir(r"d:\数据24\第4次实验数据及提交格式 (1)")

model = YOLO("yolov8n.pt")

results = model.train(
    data="data.yaml",
    epochs=100,
    batch=4,
    imgsz=640,
    device="cpu",
    name="traffic_signs_final",
    patience=10,
    verbose=True,
    workers=0,
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    overlap_mask=True,
    mask_ratio=4,
    dropout=0.0,
    val=True
)

print("Training completed!")