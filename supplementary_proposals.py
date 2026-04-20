import cv2
import numpy as np

def stddev_candidates(gray):
    img = gray.astype(np.float32)
    img_sq = img ** 2
    kernel_size = (15, 15)
    mean = cv2.blur(img, kernel_size)
    mean_sq = cv2.blur(img_sq, kernel_size)
    
    var = mean_sq - mean**2
    var[var < 0] = 0
    std = np.sqrt(var)
    std_norm = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    _, thresh = cv2.threshold(std_norm, 100, 255, cv2.THRESH_BINARY)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    ih, iw = gray.shape
    for c in contours:
        area = cv2.contourArea(c)
        if area < 400 or area > 0.8 * ih * iw:
            continue
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        rect_w, rect_h = max(rect[1]), min(rect[1])
        if rect_h == 0 or rect_w / rect_h > 2.0:
            continue
        fill_ratio = area / (rect_w * rect_h)
        if fill_ratio < 0.4:
            continue
        candidates.append(box)
    return candidates

def mser_candidates(gray):
    mser = cv2.MSER_create()
    mser.setMinArea(100)
    mser.setMaxArea(int(gray.shape[0]*gray.shape[1]*0.5))
    regions, bbox = mser.detectRegions(gray)
    
    rects = []
    for (x, y, w, h) in bbox:
        if 0.5 < w/h < 2.0:
            rects.append([x, y, w, h])
            
    rects, _ = cv2.groupRectangles(rects, groupThreshold=1, eps=0.2)
    cands = []
    for (x, y, w, h) in rects:
        pad = max(1, int(min(w,h) * 0.15))
        bx, by = x - pad, y - pad
        bw, bh = w + pad*2, h + pad*2
        box = [
            (bx, by),
            ((bx+bw), by),
            ((bx+bw), (by+bh)),
            (bx, (by+bh))
        ]
        cands.append(box)
    return cands

def get_hog():
    return cv2.HOGDescriptor((64,64), (16,16), (8,8), (8,8), 9)

def extract_hog(gray, box):
    hog = get_hog()
    src_pts = np.array(box, dtype=np.float32)
    dst_pts = np.array([[0, 0], [63, 0], [63, 63], [0, 63]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(gray, M, (64, 64))
    return hog.compute(warped).flatten()
