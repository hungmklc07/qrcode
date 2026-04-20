import cv2
import csv
import numpy as np
from evaluate import load_detections, polygon_iou

def mser_candidates(gray):
    mser = cv2.MSER_create()
    mser.setMaxArea(gray.shape[0] * gray.shape[1] // 2)
    mser.setMinArea(25)
    
    regions, boundingBoxes = mser.detectRegions(gray)
    
    # We have thousands of bounding boxes.
    # We can cluster them or just return them as candidates
    candidates = []
    
    # Actually just take bounding boxes and group them ?
    # MSER returns many overlapping boxes for a QR code.
    # Group rects:
    rects = []
    for bbox in boundingBoxes:
        x, y, w, h = bbox
        if 0.5 < w/h < 2.0:
            rects.append([x, y, w, h])
            
    rects, weights = cv2.groupRectangles(rects, groupThreshold=2, eps=0.5)
    
    for r in rects:
        x, y, w, h = r
        box = [(x,y), (x+w, y), (x+w, y+h), (x, y+h)]
        candidates.append(box)
    return candidates

def test():
    print("Testing MSER...")
    gts = load_detections('output_train.csv')
    
    with open('public_train.csv', 'r', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
        
    found_gt = 0
    total_gt = 0
    
    for i, entry in enumerate(entries[:50]): # test first 50
        image_id = entry['image_id']
        path = entry['image_path']
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        
        boxes = mser_candidates(img)
        gt_boxes = gts.get(image_id, [])
        total_gt += len(gt_boxes)
        
        for gt in gt_boxes:
            for b in boxes:
                if polygon_iou(gt, b) >= 0.5:
                    found_gt += 1
                    break
                    
    print(f"Total GT objects in 50 imgs: {total_gt}")
    print(f"Recalled by MSER: {found_gt}")
    
if __name__ == '__main__':
    test()
