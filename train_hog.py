import cv2
import numpy as np
import csv
import os
import random
from evaluate import load_detections

def get_hog():
    winSize = (64,64)
    blockSize = (16,16)
    blockStride = (8,8)
    cellSize = (8,8)
    nbins = 9
    hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)
    return hog

def extract_crops(csv_path, img_dir, gts):
    hog = get_hog()
    
    pos_feats = []
    neg_feats = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
        
    print("Extracting HOG features from dataset...")
    for i, entry in enumerate(entries):
        image_id = entry['image_id']
        path = os.path.join(img_dir, entry['image_path'])
        
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        
        h, w = img.shape
        gt_boxes = gts.get(image_id, [])
        
        for box in gt_boxes:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            minx, maxx, miny, maxy = max(0, int(min(xs))), min(w-1, int(max(xs))), max(0, int(min(ys))), min(h-1, int(max(ys)))
            
            w_b = maxx - minx
            h_b = maxy - miny
            if w_b < 5 or h_b < 5: continue
            
            crop = img[miny:maxy, minx:maxx]
            crop = cv2.resize(crop, (64, 64))
            feat = hog.compute(crop).flatten()
            pos_feats.append(feat)
            
            # Augment Positives with Jittering to make SVM robust to loose candidate boxes!
            for _ in range(4): # 4 jittered samples per GT object
                shift_x = random.randint(-int(w_b*0.1), int(w_b*0.1))
                shift_y = random.randint(-int(h_b*0.1), int(h_b*0.1))
                scale_w = random.uniform(0.9, 1.2)
                scale_h = random.uniform(0.9, 1.2)
                
                nx = max(0, minx + shift_x)
                ny = max(0, miny + shift_y)
                nw = max(5, int(w_b * scale_w))
                nh = max(5, int(h_b * scale_h))
                
                n_maxx = min(w-1, nx + nw)
                n_maxy = min(h-1, ny + nh)
                if n_maxx > nx + 5 and n_maxy > ny + 5:
                    j_crop = img[ny:n_maxy, nx:n_maxx]
                    j_crop = cv2.resize(j_crop, (64, 64))
                    j_feat = hog.compute(j_crop).flatten()
                    pos_feats.append(j_feat)
                    
        # Generate random negatives
        for _ in range(5): # 5 background crops per image
            rw = random.randint(32, min(w, 200)) # Random size
            rh = random.randint(32, min(h, 200))
            rx = random.randint(0, w - rw - 1)
            ry = random.randint(0, h - rh - 1)
            
            # Check overlap with any GT
            overlap = False
            for box in gt_boxes:
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                g_minx, g_maxx, g_miny, g_maxy = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
                
                # simple AABB intersection
                xA = max(rx, g_minx)
                yA = max(ry, g_miny)
                xB = min(rx+rw, g_maxx)
                yB = min(ry+rh, g_maxy)
                interArea = max(0, xB - xA) * max(0, yB - yA)
                if interArea > 0:
                    overlap = True
                    break
                    
            if not overlap:
                crop = img[ry:ry+rh, rx:rx+rw]
                crop = cv2.resize(crop, (64, 64))
                feat = hog.compute(crop).flatten()
                neg_feats.append(feat)
                
        if (i+1) % 100 == 0:
            print(f"Processed {i+1} images...")
            
    print(f"Positives: {len(pos_feats)}, Negatives: {len(neg_feats)}")
    return pos_feats, neg_feats

def train():
    gts = load_detections('output_train.csv')
    pos_feats, neg_feats = extract_crops('public_train.csv', '.', gts)
    
    X = np.array(pos_feats + neg_feats, dtype=np.float32)
    Y = np.array([1]*len(pos_feats) + [0]*len(neg_feats), dtype=np.int32)
    
    print("Training SVM...")
    svm = cv2.ml.SVM_create()
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setC(1.0)
    
    svm.train(X, cv2.ml.ROW_SAMPLE, Y)
    svm.save('hog_svm.xml')
    print("Saved HOG SVM model to hog_svm.xml")

if __name__ == '__main__':
    train()
