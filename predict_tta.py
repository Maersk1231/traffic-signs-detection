from ultralytics import YOLO
import csv
from pathlib import Path
import numpy as np

model = YOLO("runs/detect/traffic_signs_ultimate/weights/best.pt")

test_dir = Path("test/images")
output_path = Path("submission.csv")

image_paths = list(test_dir.iterdir())
image_paths = [p for p in image_paths if p.is_file() and p.suffix == ".jpg"]
image_paths = sorted(image_paths)

print(f"发现 {len(image_paths)} 张测试图片")

all_detections = {}

for img_path in image_paths:
    image_id = img_path.name
    all_detections[image_id] = []
    
    results = model.predict(
        source=str(img_path),
        conf=0.05,
        iou=0.4,
        save=False,
        verbose=False,
        max_det=200,
        augment=True
    )
    
    result = results[0]
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            if class_id >= 15:
                continue
            x_center, y_center, width, height = box.xywhn[0].tolist()
            conf = float(box.conf[0].item())
            all_detections[image_id].append({
                'class_id': class_id,
                'x_center': x_center,
                'y_center': y_center,
                'width': width,
                'height': height,
                'confidence': conf,
            })
    
    results2 = model.predict(
        source=str(img_path),
        conf=0.05,
        iou=0.35,
        save=False,
        verbose=False,
        max_det=200,
        flipud=0.5,
        fliplr=0.5
    )
    
    result2 = results2[0]
    if result2.boxes is not None:
        for box in result2.boxes:
            class_id = int(box.cls[0].item())
            if class_id >= 15:
                continue
            x_center, y_center, width, height = box.xywhn[0].tolist()
            conf = float(box.conf[0].item()) * 0.9
            all_detections[image_id].append({
                'class_id': class_id,
                'x_center': x_center,
                'y_center': y_center,
                'width': width,
                'height': height,
                'confidence': conf,
            })

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()

    count = 0
    for image_id, detections in all_detections.items():
        if len(detections) == 0:
            continue
            
        detections.sort(key=lambda x: -x['confidence'])
        
        selected = []
        for det in detections[:200]:
            keep = True
            for sel in selected:
                if det['class_id'] == sel['class_id']:
                    dx = abs(det['x_center'] - sel['x_center'])
                    dy = abs(det['y_center'] - sel['y_center'])
                    if dx < 0.1 and dy < 0.1:
                        keep = False
                        break
            if keep and det['confidence'] >= 0.1:
                selected.append(det)
                
        for det in selected[:50]:
            writer.writerow({
                "image_id": image_id,
                "class_id": det['class_id'],
                "x_center": det['x_center'],
                "y_center": det['y_center'],
                "width": det['width'],
                "height": det['height'],
                "confidence": det['confidence'],
            })
            count += 1

    print(f"完成 {count} 个检测")

print("预测完成")