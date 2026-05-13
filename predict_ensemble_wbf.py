from ultralytics import YOLO
import csv
from pathlib import Path
import numpy as np

models = [
    "runs/detect/traffic_signs_ultimate/weights/last.pt",
    "runs/detect/traffic_signs_ultimate/weights/best.pt",
    "runs/detect/traffic_signs_v3/weights/last.pt",
    "runs/detect/traffic_signs_v3/weights/best.pt",
    "runs/detect/traffic_signs_final/weights/last.pt",
    "runs/detect/traffic_signs_final/weights/best.pt",
    "runs/detect/traffic_signs_detector-2/weights/last.pt",
    "runs/detect/traffic_signs_detector-2/weights/best.pt",
]

models = [YOLO(m) for m in models]

test_dir = Path("test/images")
output_path = Path("submission.csv")

image_paths = list(test_dir.iterdir())
image_paths = [p for p in image_paths if p.is_file() and p.suffix == ".jpg"]
image_paths = sorted(image_paths)

print(f"发现 {len(image_paths)} 张测试图片")
print(f"使用 {len(models)} 个模型进行集成")

def weighted_box_fusion(boxes_list, scores_list, labels_list, iou_threshold=0.5):
    boxes = []
    scores = []
    labels = []
    
    for b, s, l in zip(boxes_list, scores_list, labels_list):
        boxes.extend(b)
        scores.extend(s)
        labels.extend(l)
    
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    labels = np.array(labels)
    
    order = scores.argsort()[::-1]
    boxes = boxes[order]
    scores = scores[order]
    labels = labels[order]
    
    keep = []
    while len(boxes) > 0:
        keep.append(0)
        iou_vals = []
        for i in range(1, len(boxes)):
            iou_val = compute_iou(boxes[0], boxes[i])
            iou_vals.append(iou_val)
        
        iou_vals = np.array(iou_vals) if iou_vals else np.array([0])
        mask = iou_vals < iou_threshold
        boxes = boxes[1:][mask]
        scores = scores[1:][mask]
        labels = labels[1:][mask]
    
    return boxes[keep], scores[keep], labels[keep]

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
        
        all_boxes = []
        all_scores = []
        all_labels = []
        
        for model in models:
            results = model.predict(
                source=str(img_path),
                conf=0.03,
                iou=0.5,
                save=False,
                verbose=False,
                max_det=200,
                augment=True
            )
            
            result = results[0]
            if result.boxes is not None:
                boxes = result.boxes.xywhn.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                labels = result.boxes.cls.cpu().numpy()
                
                valid_mask = labels < 15
                boxes = boxes[valid_mask]
                scores = scores[valid_mask]
                labels = labels[valid_mask]
                
                all_boxes.extend(boxes.tolist())
                all_scores.extend(scores.tolist())
                all_labels.extend(labels.tolist())
        
        if len(all_boxes) > 0:
            boxes_arr = np.array(all_boxes)
            scores_arr = np.array(all_scores)
            labels_arr = np.array(all_labels)
            
            final_boxes, final_scores, final_labels = [], [], []
            
            for label in np.unique(labels_arr):
                mask = labels_arr == label
                label_boxes = boxes_arr[mask]
                label_scores = scores_arr[mask]
                
                used = np.zeros(len(label_boxes))
                for i in range(len(label_boxes)):
                    if used[i]:
                        continue
                    cluster_boxes = [label_boxes[i]]
                    cluster_scores = [label_scores[i]]
                    used[i] = 1
                    
                    for j in range(i + 1, len(label_boxes)):
                        if used[j]:
                            continue
                        iou = compute_iou(label_boxes[i], label_boxes[j])
                        if iou > 0.5:
                            cluster_boxes.append(label_boxes[j])
                            cluster_scores.append(label_scores[j])
                            used[j] = 1
                    
                    if len(cluster_boxes) > 0:
                        avg_box = np.mean(cluster_boxes, axis=0)
                        max_score = max(cluster_scores)
                        final_boxes.append(avg_box)
                        final_scores.append(max_score)
                        final_labels.append(label)
            
            for box, score, label in zip(final_boxes, final_scores, final_labels):
                x_center, y_center, width, height = box
                writer.writerow({
                    "image_id": image_id,
                    "class_id": int(label),
                    "x_center": float(x_center),
                    "y_center": float(y_center),
                    "width": float(width),
                    "height": float(height),
                    "confidence": float(score),
                })

print("预测完成")