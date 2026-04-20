import cv2
import numpy as np
import os
import csv
from evaluate import load_detections, polygon_iou

def extract_box_features(gray, box):
    # Warp the box content to a canonical 32x32 image
    src_pts = np.array(box, dtype=np.float32)
    dst_pts = np.array([[0, 0], [31, 0], [31, 31], [0, 31]], dtype=np.float32)
    
    # Needs 4 points.
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(gray, M, (32, 32))
    
    # 1. Image Signal features
    std_dev = np.std(warped)
    mean_val = np.mean(warped)
    
    # Edge density
    edges = cv2.Canny(warped, 50, 150)
    edge_density = np.sum(edges > 0) / (32 * 32)
    
    # HOG features
    # Standard small HOG descriptor
    hog = cv2.HOGDescriptor(
        _winSize=(32,32),
        _blockSize=(16,16),
        _blockStride=(8,8),
        _cellSize=(8,8),
        _nbins=9
    )
    # HOG expects uint8 image
    hog_features = hog.compute(warped).flatten()
    
    # Orthogonality of the box itself
    def angle(p0, p1, p2):
        v1 = np.array(p1) - np.array(p0)
        v2 = np.array(p2) - np.array(p0)
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0: return 0
        cos_th = np.dot(v1, v2) / (n1 * n2)
        return np.arccos(np.clip(cos_th, -1, 1)) * 180 / np.pi
        
    angles = [
        angle(box[0], box[1], box[3]),
        angle(box[1], box[2], box[0]),
        angle(box[2], box[3], box[1]),
        angle(box[3], box[0], box[2])
    ]
    ortho = np.std(angles)
    
    # Combine everything
    feat = [std_dev, mean_val, edge_density, ortho] + hog_features.tolist()
    return feat

def get_mser_candidates(gray):
    scale = 1.0
    h, w = gray.shape
    if max(h,w) > 800:
        scale = 800 / max(h,w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
        
    mser = cv2.MSER_create()
    mser.setMinArea(100)
    mser.setMaxArea(int(gray.shape[0]*gray.shape[1]*0.5))
    
    regions, bbox = mser.detectRegions(gray)
    
    rects = []
    for (x, y, w, h) in bbox:
        if 0.5 < w/h < 2.0:
            rects.append([x, y, w, h])
            
    # Group to reduce duplicates
    rects, _ = cv2.groupRectangles(rects, groupThreshold=1, eps=0.2)
    
    cands = []
    for (x,y,w,h) in rects:
        # Pad slightly to capture quiet zone
        pad = max(1, int(min(w,h) * 0.15))
        bx, by = x - pad, y - pad
        bw, bh = w + pad*2, h + pad*2
        box = [
            (bx/scale, by/scale),
            ((bx+bw)/scale, by/scale),
            ((bx+bw)/scale, (by+bh)/scale),
            (bx/scale, (by+bh)/scale)
        ]
        cands.append(box)
    return cands

def test():
    print("Testing MSER + HOG extraction...")
    img = cv2.imread('public_train/images/0000.jpg', cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Load a random one if 0000 is not there
        for f in os.listdir('public_train/images'):
            if f.endswith('.jpg'):
                img = cv2.imread(f'public_train/images/{f}', cv2.IMREAD_GRAYSCALE)
                break
                
    if img is None:
        print("No image found.")
        return
        
    cands = get_mser_candidates(img)
    print(f"MSER returned {len(cands)} candidates.")
    
    if len(cands) > 0:
        feat = extract_box_features(img, cands[0])
        print(f"Extracted {len(feat)} features successfully.")
        
if __name__ == '__main__':
    test()
