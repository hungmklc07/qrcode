"""
evaluate.py — Evaluate QR detection output against ground truth.

Computes F1 score using Greedy IoU Matching (IoU ≥ 0.5 threshold)
with Sutherland–Hodgman polygon intersection.
"""

import csv
import sys
import numpy as np


def _polygon_area(poly):
    """Shoelace formula for polygon area."""
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += poly[i][0] * poly[j][1]
        area -= poly[j][0] * poly[i][1]
    return abs(area) / 2.0


def _clip_edge(poly, p1, p2):
    """Clip polygon against a single edge (p1→p2) using Sutherland–Hodgman."""
    if len(poly) == 0:
        return []

    def inside(p):
        return (p2[0] - p1[0]) * (p[1] - p1[1]) - (p2[1] - p1[1]) * (p[0] - p1[0]) >= 0

    def intersect(a, b):
        da = (p2[0] - p1[0]) * (a[1] - p1[1]) - (p2[1] - p1[1]) * (a[0] - p1[0])
        db = (p2[0] - p1[0]) * (b[1] - p1[1]) - (p2[1] - p1[1]) * (b[0] - p1[0])
        denom = da - db
        if abs(denom) < 1e-12:
            return a
        t = da / denom
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

    output = []
    for i in range(len(poly)):
        curr = poly[i]
        prev = poly[i - 1]

        if inside(curr):
            if not inside(prev):
                output.append(intersect(prev, curr))
            output.append(curr)
        elif inside(prev):
            output.append(intersect(prev, curr))

    return output


def polygon_iou(poly1, poly2):
    """Compute IoU of two convex polygons using Sutherland–Hodgman clipping."""
    # Clip poly1 by all edges of poly2
    clipped = list(poly1)
    for i in range(len(poly2)):
        if len(clipped) == 0:
            return 0.0
        p1 = poly2[i]
        p2 = poly2[(i + 1) % len(poly2)]
        clipped = _clip_edge(clipped, p1, p2)

    if len(clipped) < 3:
        return 0.0

    inter_area = _polygon_area(clipped)
    area1 = _polygon_area(poly1)
    area2 = _polygon_area(poly2)
    union_area = area1 + area2 - inter_area

    if union_area < 1e-12:
        return 0.0

    return inter_area / union_area


def _ensure_ccw(poly):
    """Ensure polygon vertices are in counter-clockwise order."""
    # Compute signed area
    n = len(poly)
    signed_area = 0.0
    for i in range(n):
        j = (i + 1) % n
        signed_area += poly[i][0] * poly[j][1]
        signed_area -= poly[j][0] * poly[i][1]
    if signed_area < 0:
        poly = poly[::-1]
    return poly


def load_detections(csv_path):
    """Load detection CSV into {image_id: [list of polygons]}."""
    data = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row['image_id']
            poly = [
                (float(row['x0']), float(row['y0'])),
                (float(row['x1']), float(row['y1'])),
                (float(row['x2']), float(row['y2'])),
                (float(row['x3']), float(row['y3'])),
            ]
            # Skip all-zero entries
            if all(x == 0 and y == 0 for x, y in poly):
                continue
            poly = _ensure_ccw(poly)
            data.setdefault(img_id, []).append(poly)
    return data


def evaluate(pred_path, gt_path, iou_threshold=0.5):
    """Evaluate predictions against ground truth.

    Uses Greedy IoU Matching: for each ground-truth box, find the best
    matching prediction (highest IoU ≥ threshold). Each prediction can
    match at most one ground-truth box.

    Returns (precision, recall, f1, tp, fp, fn).
    """
    preds = load_detections(pred_path)
    gts = load_detections(gt_path)

    tp = 0
    fp = 0
    fn = 0

    all_image_ids = set(list(preds.keys()) + list(gts.keys()))

    for img_id in all_image_ids:
        pred_boxes = preds.get(img_id, [])
        gt_boxes = gts.get(img_id, [])

        pred_used = [False] * len(pred_boxes)

        # Greedy matching: for each GT box, find best-matching unused prediction
        for gt_box in gt_boxes:
            best_iou = 0.0
            best_idx = -1

            for j, pred_box in enumerate(pred_boxes):
                if pred_used[j]:
                    continue
                iou = polygon_iou(gt_box, pred_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j

            if best_iou >= iou_threshold and best_idx >= 0:
                tp += 1
                pred_used[best_idx] = True
            else:
                fn += 1

        # Remaining unmatched predictions are false positives
        fp += sum(1 for u in pred_used if not u)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1, tp, fp, fn


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <prediction.csv> <ground_truth.csv>")
        sys.exit(1)

    pred_file = sys.argv[1]
    gt_file = sys.argv[2]

    p, r, f1, tp, fp, fn = evaluate(pred_file, gt_file)

    print(f"\n{'='*50}")
    print(f"  TP = {tp}  |  FP = {fp}  |  FN = {fn}")
    print(f"  Precision = {p:.4f}")
    print(f"  Recall    = {r:.4f}")
    print(f"  F1 Score  = {f1:.4f}")
    print(f"{'='*50}")
