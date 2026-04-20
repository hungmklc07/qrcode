import cv2
import numpy as np
import csv
from evaluate import load_detections, polygon_iou

def dense_contour_candidates(gray):
    # Adaptive threshold
    bin_img = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5
    )
    
    # Optional morphological close to connect modules
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(bin_img, kernel, iterations=2)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    h, w = gray.shape
    for c in contours:
        area = cv2.contourArea(c)
        if area < 400 or area > (h*w)*0.8:
            continue
            
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        
        # Calculate aspect ratio
        w_rect = max(rect[1])
        h_rect = min(rect[1])
        if h_rect == 0: continue
        aspect = w_rect / h_rect
        if aspect > 2.0: # QR codes shouldn't be too stretched
            continue
            
        fill_ratio = area / (w_rect * h_rect)
        if fill_ratio < 0.4:
            continue
            
        candidates.append(box)
    return candidates

def test():
    print("Testing dense contour proposal generator...")
    gts = load_detections('output_train.csv')
    
    with open('public_train.csv', 'r', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
        
    found_gt = 0
    total_gt = 0
    
    for i, entry in enumerate(entries[:50]): # test first 50
        image_id = entry['image_id']
        path = entry['image_path']
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        
        boxes = dense_contour_candidates(img)
        gt_boxes = gts.get(image_id, [])
        total_gt += len(gt_boxes)
        
        for gt in gt_boxes:
            for b in boxes:
                if polygon_iou(gt, b) >= 0.5:
                    found_gt += 1
                    break
                    
    print(f"Total GT objects in 50 imgs: {total_gt}")
    print(f"Recalled by Dense Contours: {found_gt}")
    
if __name__ == '__main__':
    test()
