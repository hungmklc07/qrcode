import cv2
import numpy as np
import csv
from evaluate import load_detections, polygon_iou

def stddev_candidates(img, w_size=15):
    """Generates bounding box candidates based on high local standard deviation (texture energy)."""
    # Resize for speed
    scale = 1.0
    max_dim = 800
    h, w = img.shape
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        
    img = img.astype(np.float32)
    img_sq = img ** 2
    
    # Blur acts as a fast sum over window
    kernel_size = (w_size, w_size)
    mean = cv2.blur(img, kernel_size)
    mean_sq = cv2.blur(img_sq, kernel_size)
    
    # Var = E[X^2] - (E[X])^2
    var = mean_sq - mean**2
    var[var < 0] = 0
    std = np.sqrt(var)
    
    # Normalize to 0-255
    std_norm = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    
    # Threshold the high textued areas
    _, thresh = cv2.threshold(std_norm, 100, 255, cv2.THRESH_BINARY)
    
    # Morphological closing to merge QR modules
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    ih, iw = img.shape
    for c in contours:
        area = cv2.contourArea(c)
        if area < 400 or area > 0.8 * ih * iw:
            continue
            
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        
        # Filter by aspect ratio
        rect_w, rect_h = max(rect[1]), min(rect[1])
        if rect_h == 0 or rect_w / rect_h > 2.0:
            continue
            
        fill_ratio = area / (rect_w * rect_h)
        if fill_ratio < 0.4:
            continue
            
        # Scale back to original
        box = box / scale
        candidates.append(box)
        
    return candidates

def test():
    print("Testing Local Variance Generator...")
    gts = load_detections('output_train.csv')
    
    with open('public_train.csv', 'r', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
        
    found_gt = 0
    total_gt = 0
    
    for i, entry in enumerate(entries[:50]): # test first 50
        image_id = entry['image_id']
        path = entry['image_path']
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        
        boxes = stddev_candidates(img)
        gt_boxes = gts.get(image_id, [])
        total_gt += len(gt_boxes)
        
        for gt in gt_boxes:
            for b in boxes:
                if polygon_iou(gt, b) >= 0.5:
                    found_gt += 1
                    break
                    
    print(f"Total GT objects in 50 imgs: {total_gt}")
    print(f"Recalled by StdDev Heatmap: {found_gt}")

if __name__ == '__main__':
    test()
