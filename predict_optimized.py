from ultralytics import YOLO
import csv
from pathlib import Path

model = YOLO("yolov8n.pt")

test_dir = Path("test/images")
output_path = Path("submission.csv")

image_paths = list(test_dir.iterdir())
image_paths = [p for p in image_paths if p.is_file() and p.suffix == ".jpg"]
image_paths = sorted(image_paths)

print(f"发现 {len(image_paths)} 张测试图片")

results = model.predict(
    source=[str(p) for p in image_paths],
    conf=0.15,
    iou=0.45,
    save=False,
    verbose=False,
    max_det=100,
    augment=True
)

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()
    
    for idx, result in enumerate(results):
        image_id = image_paths[idx].name
        if result.boxes is None:
            continue
        for box in result.boxes:
            x_center, y_center, width, height = box.xywhn[0].tolist()
            conf = float(box.conf[0].item())
            if conf < 0.15:
                continue
            writer.writerow({
                "image_id": image_id,
                "class_id": int(box.cls[0].item()),
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
                "confidence": conf,
            })

print("预测完成，结果已保存到 submission.csv")