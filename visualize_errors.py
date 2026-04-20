import os
import cv2
import csv
import numpy as np
from evaluate import load_detections, polygon_iou

def draw_polygon(image, polygon, color, thickness=2, label=""):
    """Drawn a polygon and optional label on an image."""
    pts = np.array(polygon, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(image, [pts], isClosed=True, color=color, thickness=thickness)
    if label:
        x, y = int(polygon[0][0]), int(polygon[0][1])
        cv2.putText(image, label, (max(0, x), max(10, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)

def main():
    print("Generating Error Analysis visualizations...")
    os.makedirs('error_analysis', exist_ok=True)

    # 1. Load data
    gt_dict = load_detections('output_valid.csv')
    pred_dict = load_detections('output.csv')

    with open('public_valid.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        entries = list(reader)

    # We don't need to generate ALL images, just a few examples of errors so it doesn't flood the folder
    saved_count = 0
    max_save = 100  # limit to 100 images with errors

    for entry in entries:
        if saved_count >= max_save:
            break

        image_id = entry['image_id']
        image_path = entry['image_path']
        abs_img_path = os.path.join(os.path.dirname(os.path.abspath('public_valid.csv')), image_path)

        if not os.path.exists(abs_img_path):
            continue

        gt_boxes = gt_dict.get(image_id, [])
        pred_boxes = pred_dict.get(image_id, [])

        # Match predictions to GT
        matched_gt = set()
        tp_preds = []
        fp_preds = []

        for p_idx, p_box in enumerate(pred_boxes):
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, g_box in enumerate(gt_boxes):
                if g_idx in matched_gt:
                    continue
                iou = polygon_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx

            if best_iou >= 0.5 and best_gt_idx != -1:
                matched_gt.add(best_gt_idx)
                tp_preds.append(p_box)
            else:
                fp_preds.append(p_box)

        fn_gts = [g_box for i, g_box in enumerate(gt_boxes) if i not in matched_gt]

        # If there are NO mistakes (No FP, No FN), skip visualizing to save time
        if not fp_preds and not fn_gts:
            continue

        # We have an error! Load the image and draw
        img = cv2.imread(abs_img_path)
        if img is None:
            continue

        # Draw True Positives (Green)
        for box in tp_preds:
            draw_polygon(img, box, color=(0, 255, 0), thickness=3, label="TP")

        # Draw False Positives (Red)
        for box in fp_preds:
            draw_polygon(img, box, color=(0, 0, 255), thickness=3, label="FP (GHOST)")

        # Draw False Negatives (Blue)
        for box in fn_gts:
            draw_polygon(img, box, color=(255, 0, 0), thickness=3, label="FN (MISSED)")

        # Save to error_analysis folder
        out_filename = f"error_{image_id}.jpg"
        cv2.imwrite(os.path.join('error_analysis', out_filename), img)
        saved_count += 1

    print(f"Generated {saved_count} error visualization images in the 'error_analysis/' folder.")

if __name__ == "__main__":
    main()
