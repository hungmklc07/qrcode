import sys
import csv
import os
import cv2
import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

from qr_detector import detect_qrcodes
from evaluate import load_detections, polygon_iou
from features import extract_features

def main():
    print("Extracting candidates and features from public_train.csv...")
    if not os.path.exists('public_train.csv') or not os.path.exists('output_train.csv'):
        print("Missing dataset files.")
        return

    # Load ground truth
    gts = load_detections('output_train.csv')

    with open('public_train.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        entries = list(reader)

    X = []
    y = []

    start_time = time.time()
    
    # Process images and extract features
    for idx, entry in enumerate(entries):
        image_id = entry['image_id']
        image_path = os.path.join(os.path.dirname(os.path.abspath('public_train.csv')), entry['image_path'])
        
        # We need to run detection BUT we must modify detect_qrcodes slightly for this script
        # to expose the raw candidate 'groups' before filtering them out.
        # However, our current detect_qrcodes already returns candidates through the pipeline.
        # We will just run detect_qrcodes(..., return_features=True) by modifying it slightly
        # For simplicity, let's just use the current detect_qrcodes and evaluate the features 
        # on the final candidates. If a candidate matches GT, y=1, else 0.
        
        # Actually, let's import the internals to get the features directly.
        from preprocessing import preprocess
        from finder_pattern import find_finder_patterns
        from geometry import group_finder_patterns, estimate_qr_corners, deduplicate_detections
        
        image = cv2.imread(image_path)
        if image is None: continue
            
        orig_h, orig_w = image.shape[:2]
        all_candidates = []
        scales_max_dim = [800]
        if max(orig_h, orig_w) > 1200:
            scales_max_dim.append(400)
            
        for target_dim in scales_max_dim:
            gray, binaries, scale = preprocess(image, max_dim=target_dim)
            patterns = find_finder_patterns(binaries)
            if scale != 1.0:
                inv_scale = 1.0 / scale
                for p in patterns:
                    p.cx *= inv_scale
                    p.cy *= inv_scale
                    p.module_size *= inv_scale
            if len(image.shape) == 3:
                orig_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                orig_gray = image
                
            groups = group_finder_patterns(patterns, gray=orig_gray)
            for tl, tr, bl in groups:
                corners = estimate_qr_corners(tl, tr, bl)
                if corners is None: continue
                corners = [
                    (max(0.0, min(float(orig_w - 1), x)),
                     max(0.0, min(float(orig_h - 1), y)))
                    for x, y in corners
                ]
                xs = [c[0] for c in corners]
                ys = [c[1] for c in corners]
                if max(xs) - min(xs) < 10 or max(ys) - min(ys) < 10:
                    continue
                all_candidates.append({
                    'corners': corners,
                    'tl': tl, 'tr': tr, 'bl': bl,
                    'gray': orig_gray
                })
                
        results = deduplicate_detections(all_candidates)
        
        gt_boxes = gts.get(image_id, [])
        gt_used = [False] * len(gt_boxes)
        
        for cand in results:
            features = extract_features(cand, cand['gray'])
            cand_box = cand['corners']
            
            # Check IoU with GT
            is_tp = False
            best_iou = 0.0
            best_idx = -1
            for j, gt_box in enumerate(gt_boxes):
                if gt_used[j]: continue
                iou = polygon_iou(gt_box, cand_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            
            if best_iou >= 0.5 and best_idx >= 0:
                is_tp = True
                gt_used[best_idx] = True
                
            X.append(features)
            y.append(1 if is_tp else 0)
            
        if (idx+1) % 50 == 0:
            print(f"[{idx+1}/{len(entries)}] Extracted {len(X)} samples... (Time: {time.time()-start_time:.1f}s)")
            
    X = np.array(X)
    y = np.array(y)
    
    print(f"Total samples: {len(X)}")
    print(f"True Positives (1): {np.sum(y)}")
    print(f"False Positives (0): {len(y) - np.sum(y)}")
    
    if len(X) == 0:
        print("No samples collected.")
        return
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest Classifier...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    print("\nValidation Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model
    joblib.dump(rf, 'rf_model.pkl')
    print("Saved model to rf_model.pkl")

if __name__ == "__main__":
    main()
