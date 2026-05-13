from ultralytics import YOLO
import csv
from pathlib import Path

model = YOLO("runs/detect/traffic_signs_ultimate/weights/last.pt")

test_dir = Path("test/images")
output_path = Path("submission.csv")

image_paths = list(test_dir.iterdir())
image_paths = [p for p in image_paths if p.is_file() and p.suffix == ".jpg"]
image_paths = sorted(image_paths)

print(f"发现 {len(image_paths)} 张测试图片")

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()

    count = 0
    for img_path in image_paths:
        results = model.predict(
            source=str(img_path),
            conf=0.05,
            iou=0.4,
            save=False,
            verbose=False,
            max_det=150,
            augment=True
        )

        result = results[0]
        image_id = img_path.name

        if result.boxes is None:
            continue

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            if class_id >= 15:
                continue
            x_center, y_center, width, height = box.xywhn[0].tolist()
            conf = float(box.conf[0].item())
            writer.writerow({
                "image_id": image_id,
                "class_id": class_id,
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
                "confidence": conf,
            })
            count += 1

    print(f"完成 {count} 个检测")

print("预测完成")