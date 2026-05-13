from ultralytics import YOLO
import csv
from pathlib import Path

model = YOLO("runs/detect/traffic_signs_detector-2/weights/best.pt")

test_dir = Path("test/images")
output_path = Path("submission.csv")

image_paths = list(test_dir.iterdir())
image_paths = [p for p in image_paths if p.is_file() and p.suffix == ".jpg"]
image_paths = sorted(image_paths)

print(f"发现 {len(image_paths)} 张测试图片")
if len(image_paths) > 0:
    print(f"第一张图片: {image_paths[0].name}")

results = model.predict(source=[str(p) for p in image_paths], conf=0.25, save=False, verbose=False)

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()
    
    for idx, result in enumerate(results):
        image_id = image_paths[idx].name
        print(f"处理图片: {image_id}")
        if result.boxes is None:
            continue
        for box in result.boxes:
            x_center, y_center, width, height = box.xywhn[0].tolist()
            writer.writerow({
                "image_id": image_id,
                "class_id": int(box.cls[0].item()),
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
                "confidence": float(box.conf[0].item()),
            })

print("预测完成，结果已保存到 submission.csv")