"""
qr_detector.py — QR Code Detection Pipeline Orchestrator.

Combines preprocessing, finder-pattern detection, and geometric analysis
to detect QR codes in images.  Supports multi-scale processing for
robustness across different QR code sizes.
"""

import cv2
import numpy as np

from preprocessing import preprocess
from finder_pattern import find_finder_patterns
from geometry import group_finder_patterns, estimate_qr_corners, deduplicate_detections


def detect_qrcodes(image_path, decode=False):
    """Detect QR codes in an image.

    Args:
        image_path: Path to the image file.
        decode: If True, attempt to decode QR content (requires decoder module).

    Returns:
        List of dicts, each with:
            'corners': [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
                       in order TL, TR, BR, BL (original image coords).
            'content': Decoded string (empty if decode=False or decoding fails).
    """
    image = cv2.imread(image_path)
    if image is None:
        return []

    orig_h, orig_w = image.shape[:2]
    all_candidates = []

    # --- Multi-scale detection ---
    scales_max_dim = [1600, 800, 400]
    max_dim = max(orig_h, orig_w)
    
    # Only use larger scales if the image is actually larger
    # to save processing time
    scales_to_use = [d for d in scales_max_dim if d <= max_dim * 1.5]
    if not scales_to_use:
        scales_to_use = [max_dim]

    for target_dim in scales_to_use:
        gray, binaries, scale = preprocess(image, max_dim=target_dim)
        patterns = find_finder_patterns(binaries)

        # Scale coordinates back to original image
        if scale != 1.0:
            inv_scale = 1.0 / scale
            for p in patterns:
                p.cx *= inv_scale
                p.cy *= inv_scale
                p.module_size *= inv_scale

        # Convert original image to grayscale for timing check
        if len(image.shape) == 3:
            orig_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            orig_gray = image

        # Group patterns into QR code triplets (with timing verification)
        groups = group_finder_patterns(patterns, gray=orig_gray)

        for tl, tr, bl in groups:
            corners = estimate_qr_corners(tl, tr, bl)
            if corners is None:
                continue

            # Clip corners to image bounds
            corners = [
                (max(0.0, min(float(orig_w - 1), x)),
                 max(0.0, min(float(orig_h - 1), y)))
                for x, y in corners
            ]

            # Validate: bounding box must have reasonable area
            xs = [c[0] for c in corners]
            ys = [c[1] for c in corners]
            bbox_w = max(xs) - min(xs)
            bbox_h = max(ys) - min(ys)
            if bbox_w < 10 or bbox_h < 10:
                continue

            all_candidates.append({
                'corners': corners,
                'content': '',
                'tl': tl,
                'tr': tr,
                'bl': bl,
                'gray': orig_gray
            })

    # Deduplicate across scales
    results = deduplicate_detections(all_candidates)

    # Optional Machine Learning filter
    import os
    if os.path.exists('rf_model.pkl'):
        try:
            import joblib
            from features import extract_features
            model = joblib.load('rf_model.pkl')
            final_results = []
            for r in results:
                feats = extract_features(r, r['gray'])
                # Probability of being class 1 (True QR Code)
                prob = model.predict_proba([feats])[0][1]
                if prob >= 0.5:
                    final_results.append(r)
            results = final_results
        except Exception:
            pass

    # --- ADVANCED HOG SVM SLIDING PROPOSALS ---
    # Catch QRs that completely lacked geometric finder patterns
    if os.path.exists('hog_svm.xml'):
        try:
            svm = cv2.ml.SVM_load('hog_svm.xml')
            from supplementary_proposals import stddev_candidates, mser_candidates, extract_hog
            
            # Fetch scale-agnostic candidates using raw image
            extra_cands = stddev_candidates(gray_original) + mser_candidates(gray_original)
            
            for box in extra_cands:
                feat = extract_hog(gray_original, box).reshape(1, -1)
                _, pred = svm.predict(feat)
                # Ensure high confidence to prevent false positive flooding
                if pred[0][0] == 1.0:
                    results.append({
                        'corners': box,
                        'gray': gray_original
                    })
        except Exception:
            pass
            
    # Final NMS to merge overlapping geometric and HOG proposals
    if len(results) > 1:
        def _box_iou(box1, box2):
            xs1, ys1 = [p[0] for p in box1], [p[1] for p in box1]
            xs2, ys2 = [p[0] for p in box2], [p[1] for p in box2]
            xA = max(min(xs1), min(xs2))
            yA = max(min(ys1), min(ys2))
            xB = min(max(xs1), max(xs2))
            yB = min(max(ys1), max(ys2))
            interArea = max(0, xB - xA) * max(0, yB - yA)
            area1 = (max(xs1)-min(xs1)) * (max(ys1)-min(ys1))
            area2 = (max(xs2)-min(xs2)) * (max(ys2)-min(ys2))
            return interArea / max(area1 + area2 - interArea, 1e-6)
            
        kept = []
        for r in results:
            is_dup = False
            for k in kept:
                if _box_iou(r['corners'], k['corners']) > 0.3:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(r)
        results = kept

    # Clean up temporary gray image references before returning
    for r in results:
        if 'gray' in r:
            del r['gray']
            
    # Optional: decode content
    if decode:
        for r in results:
            try:
                from decoder import decode_qr
                content = decode_qr(image, r['corners'])
                r['content'] = content if content else ''
            except Exception:
                r['content'] = ''

    return results
