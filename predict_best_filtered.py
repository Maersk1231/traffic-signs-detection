from ultralytics import YOLO
import csv
from pathlib import Path
import numpy as np

models = [
    ("runs/detect/traffic_signs_ultimate/weights/last.pt", 1.0),
    ("runs/detect/traffic_signs_ultimate/weights/best.pt", 1.0),
]

models = [(YOLO(m[0]), m[1]) for m in models]

test_dir = Path("test/images")
output_path = Path("submission.csv")

image_paths = list(test_dir.iterdir())
image_paths = [p for p in image_paths if p.is_file() and p.suffix == ".jpg"]
image_paths = sorted(image_paths)

print(f"发现 {len(image_paths)} 张测试图片")
print(f"使用 {len(models)} 个模型进行集成")

def compute_iou(box1, box2):
    x1_min, y1_min = box1[0] - box1[2]/2, box1[1] - box1[3]/2
    x1_max, y1_max = box1[0] + box1[2]/2, box1[1] + box1[3]/2
    x2_min, y2_min = box2[0] - box2[2]/2, box2[1] - box2[3]/2
    x2_max, y2_max = box2[0] + box2[2]/2, box2[1] + box2[3]/2
    
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()

    for img_path in image_paths:
        image_id = img_path.name
        
        all_detections = []
        
        for model, weight in models:
            results = model.predict(
                source=str(img_path),
                conf=0.05,
                iou=0.45,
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
                    conf = float(box.conf[0].item()) * weight
                    all_detections.append({
                        'class_id': class_id,
                        'x_center': x_center,
                        'y_center': y_center,
                        'width': width,
                        'height': height,
                        'confidence': conf,
                    })
        
        if len(all_detections) == 0:
            continue
        
        all_detections.sort(key=lambda x: -x['confidence'])
        
        final_detections = []
        for det in all_detections:
            keep = True
            for final_det in final_detections:
                if det['class_id'] == final_det['class_id']:
                    dx = abs(det['x_center'] - final_det['x_center'])
                    dy = abs(det['y_center'] - final_det['y_center'])
                    if dx < 0.08 and dy < 0.08:
                        keep = False
                        break
            if keep and det['confidence'] >= 0.08:
                final_detections.append(det)
        
        for det in final_detections[:100]:
            writer.writerow({
                "image_id": image_id,
                "class_id": det['class_id'],
                "x_center": det['x_center'],
                "y_center": det['y_center'],
                "width": det['width'],
                "height": det['height'],
                "confidence": det['confidence'],
            })

print("预测完成")