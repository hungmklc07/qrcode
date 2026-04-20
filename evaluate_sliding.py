import cv2
import numpy as np
import csv
from evaluate import load_detections, polygon_iou

def sliding_window_cands(gray):
    cands = []
    # Standardize image to max 800
    h, w = gray.shape
    scale_base = 1.0
    if max(h,w) > 800:
        scale_base = 800 / max(h,w)
        gray = cv2.resize(gray, None, fx=scale_base, fy=scale_base)
        
    # Pyramids
    for s_factor in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        scaled = cv2.resize(gray, None, fx=s_factor, fy=s_factor)
        sh, sw = scaled.shape
        window_size = 64
        stride = 16 # dense stride
        
        for y in range(0, sh - window_size, stride):
            for x in range(0, sw - window_size, stride):
                # mapped back to original coordinates BEFORE scale_base
                inv_s = 1.0 / (s_factor * scale_base)
                bx, by = x * inv_s, y * inv_s
                bw, bh = window_size * inv_s, window_size * inv_s
                
                box = [
                    (bx, by),
                    (bx+bw, by),
                    (bx+bw, by+bh),
                    (bx, by+bh)
                ]
                cands.append(box)
    return cands

def get_hog():
    return cv2.HOGDescriptor((64,64), (16,16), (8,8), (8,8), 9)

def test():
    print("Testing Dense Pyramidal Sliding Window...")
    gts = load_detections('output_train.csv')
    
    with open('public_train.csv', 'r', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
        
    svm = cv2.ml.SVM_load('hog_svm.xml')
    hog = get_hog()
    
    tp = 0
    total_gt = 0
    total_fp = 0
    
    for i, entry in enumerate(entries[:20]): # 20 images limit
        image_id = entry['image_id']
        img = cv2.imread(entry['image_path'], cv2.IMREAD_GRAYSCALE)
        
        cands = sliding_window_cands(img)
        
        preds = []
        # Batch extract HOG for all candidates
        for box in cands:
            # simple AABB extraction to 64x64
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            lx, rx, ty, by = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
            # Clip bounds
            lx, rx = max(0, lx), min(img.shape[1]-1, rx)
            ty, by = max(0, ty), min(img.shape[0]-1, by)
            
            if rx - lx < 10 or by - ty < 10:
                continue
                
            crop = cv2.resize(img[ty:by, lx:rx], (64, 64))
            feat = hog.compute(crop).flatten()
            preds.append((box, feat))
            
        if len(preds) == 0:
            continue
            
        feats_matrix = np.array([p[1] for p in preds], dtype=np.float32)
        _, sv_preds = svm.predict(feats_matrix)
        
        kept_boxes = []
        for j, pred_val in enumerate(sv_preds):
            if pred_val[0] == 1.0:
                kept_boxes.append(preds[j][0])
                
        # NMS
        final_boxes = []
        def box_iou(b1, b2):
            x1 = max(b1[0][0], b2[0][0])
            y1 = max(b1[0][1], b2[0][1])
            x2 = min(b1[2][0], b2[2][0])
            y2 = min(b1[2][1], b2[2][1])
            inter = max(0, x2-x1) * max(0, y2-y1)
            a1 = (b1[2][0]-b1[0][0]) * (b1[2][1]-b1[0][1])
            a2 = (b2[2][0]-b2[0][0]) * (b2[2][1]-b2[0][1])
            return inter / max(a1+a2-inter, 1e-6)
            
        for b in kept_boxes:
            dup = False
            for fb in final_boxes:
                if box_iou(b, fb) > 0.1: # highly dense stride needs strict merging
                    dup = True
                    break
            if not dup:
                final_boxes.append(b)
                
        gt_boxes = gts.get(image_id, [])
        total_gt += len(gt_boxes)
        
        used_gt = []
        for fb in final_boxes:
            matched = False
            for k, gb in enumerate(gt_boxes):
                if k in used_gt: continue
                if polygon_iou(gb, fb) > 0.4: # loose IoU for sliding
                    matched = True
                    used_gt.append(k)
                    break
            if matched:
                tp += 1
            else:
                total_fp += 1
                
        print(f"Image {i}: found {len(final_boxes)} boxes, TP={len(used_gt)}")
        
    print(f"Total GT: {total_gt}, TP: {tp}, FP: {total_fp}")

if __name__ == '__main__':
    test()
