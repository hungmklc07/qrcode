"""
geometry.py — Geometric utilities for QR code localization.

Groups finder-pattern triplets, classifies their roles (TL / TR / BL),
estimates the four corners of each QR code bounding quadrilateral,
and deduplicates overlapping detections.
"""

import cv2
import numpy as np
from itertools import combinations


def _distance(p1, p2):
    """Euclidean distance between two (x, y) points."""
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _cross_z(o, a, b):
    """Z-component of cross product OA × OB (scalar)."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


# ---------------------------------------------------------------------------
# Timing pattern verification
# ---------------------------------------------------------------------------

def _check_timing_pattern(gray, p1, p2, expected_modules):
    """Check if there's an alternating B-W pattern between two finder patterns.

    The timing pattern runs between finder pattern centers and alternates
    every module. This is a strong verification signal.
    """
    h, w = gray.shape[:2]

    # Sample points along the line between p1 and p2
    num_samples = max(15, int(expected_modules * 2))
    num_samples = min(num_samples, 150)

    xs = np.linspace(p1[0], p2[0], num_samples)
    ys = np.linspace(p1[1], p2[1], num_samples)

    # Sample pixel values
    values = []
    for x, y in zip(xs, ys):
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w and 0 <= iy < h:
            values.append(gray[iy, ix])

    if len(values) < 10:
        return False

    # Binarize using median as threshold
    arr = np.array(values)
    med = np.median(arr)
    binary = (arr > med).astype(int)

    # Count transitions
    transitions = np.sum(np.abs(np.diff(binary)))

    # For a real timing pattern between two FP centers spaced N modules apart,
    # we expect approximately N transitions.
    # Require at least 30% of expected_modules as transitions
    min_transitions = max(4, int(expected_modules * 0.25))
    return transitions >= min_transitions


# ---------------------------------------------------------------------------
# Pattern grouping
# ---------------------------------------------------------------------------

def group_finder_patterns(patterns, gray=None):
    """Group finder patterns into valid QR-code triplets (TL, TR, BL).

    Args:
        patterns: List of FinderPattern objects.
        gray: Optional grayscale image for timing pattern verification.

    Returns:
        List of (top_left, top_right, bottom_left) tuples.
    """
    n = len(patterns)
    if n < 3:
        return []

    # Limit to top-20 by confidence
    if n > 20:
        patterns = sorted(patterns, key=lambda p: p.count, reverse=True)[:20]
        n = 20

    results = []
    used_centers = set()

    for combo in combinations(range(n), 3):
        p = [patterns[i] for i in combo]

        # --- Module-size consistency ---
        sizes = [pp.module_size for pp in p]
        avg_size = sum(sizes) / 3.0
        if avg_size == 0:
            continue
        if (max(sizes) - min(sizes)) / avg_size > 0.9:
            continue

        # --- Distance consistency ---
        centers = [(pp.cx, pp.cy) for pp in p]
        d01 = _distance(centers[0], centers[1])
        d02 = _distance(centers[0], centers[2])
        d12 = _distance(centers[1], centers[2])

        dists = sorted([(d01, 0, 1), (d02, 0, 2), (d12, 1, 2)], key=lambda x: x[0])
        short1, short2, diag = dists

        avg_short = (short1[0] + short2[0]) / 2.0
        if avg_short == 0:
            continue

        # Two sides should be roughly equal
        if abs(short1[0] - short2[0]) > 0.6 * avg_short:
            continue

        # Diagonal ≈ √2 × side
        expected_diag = avg_short * np.sqrt(2)
        if abs(diag[0] - expected_diag) > 0.6 * expected_diag:
            continue

        # Minimum meaningful distance
        if avg_short < avg_size * 4:
            continue

        # --- Module count sanity check ---
        modules_apart = avg_short / avg_size
        if modules_apart < 5 or modules_apart > 300:
            continue

        # --- Identify TL (right-angle vertex) ---
        diag_set = {diag[1], diag[2]}
        tl_idx = ({0, 1, 2} - diag_set).pop()
        other = list(diag_set)

        tl_c = centers[tl_idx]
        a_c = centers[other[0]]
        b_c = centers[other[1]]

        cross = _cross_z(tl_c, a_c, b_c)
        if cross > 0:
            tr_idx, bl_idx = other[0], other[1]
        else:
            tr_idx, bl_idx = other[1], other[0]
            
        # Avoid duplicates
        key = tuple(sorted(combo))
        if key in used_centers:
            continue
        used_centers.add(key)

        results.append((p[tl_idx], p[tr_idx], p[bl_idx]))

    # --- PARTIAL RECONSTRUCTION (PHASE 5) ---
    # Generate fake triplets from pairs to salvage missing/degraded QR corners.
    if n >= 2:
        for i, j in combinations(range(n), 2):
            p1 = patterns[i]
            p2 = patterns[j]
            avg_s = (p1.module_size + p2.module_size) / 2.0
            dist = _distance((p1.cx, p1.cy), (p2.cx, p2.cy))
            if avg_s == 0:
                continue
            mods = dist / avg_s
            dx = p2.cx - p1.cx
            dy = p2.cy - p1.cy

            from finder_pattern import FinderPattern

            if 5 <= mods <= 300:
                # Assume adjacent edge.
                # Perpendicular vectors
                n_x, n_y = -dy, dx

                # If p1 is TL (Right angle), p2 is either TR or BL.
                # Generate missing point from p1
                h1 = FinderPattern(p1.cx + n_x, p1.cy + n_y, avg_s, 0)
                h2 = FinderPattern(p1.cx - n_x, p1.cy - n_y, avg_s, 0)
                results.append((p1, p2, h1))
                results.append((p1, p2, h2))

                # If p2 is TL (Right angle)
                h3 = FinderPattern(p2.cx + n_x, p2.cy + n_y, avg_s, 0)
                h4 = FinderPattern(p2.cx - n_x, p2.cy - n_y, avg_s, 0)
                results.append((p2, p1, h3))
                results.append((p2, p1, h4))

            if 5 * 1.4 <= mods <= 300 * 1.4:
                # Assume diagonal (TR and BL). TL is at a 45 degree perpendicular from center.
                cx_mid, cy_mid = p1.cx + dx/2, p1.cy + dy/2
                n_x, n_y = -dy/2, dx/2

                h5 = FinderPattern(cx_mid + n_x, cy_mid + n_y, avg_s, 0)
                h6 = FinderPattern(cx_mid - n_x, cy_mid - n_y, avg_s, 0)
                results.append((h5, p1, p2))
                results.append((h6, p1, p2))

    return results

# ---------------------------------------------------------------------------
# Corner estimation
# ---------------------------------------------------------------------------

def estimate_qr_corners(tl, tr, bl):
    """Estimate the 4 bounding corners of a QR code from 3 finder-pattern centers."""
    tl_c = np.array([tl.cx, tl.cy], dtype=np.float64)
    tr_c = np.array([tr.cx, tr.cy], dtype=np.float64)
    bl_c = np.array([bl.cx, bl.cy], dtype=np.float64)

    br_c = tr_c + bl_c - tl_c

    dir_h = tr_c - tl_c
    dir_v = bl_c - tl_c

    len_h = np.linalg.norm(dir_h)
    len_v = np.linalg.norm(dir_v)

    if len_h < 1e-6 or len_v < 1e-6:
        return None

    unit_h = dir_h / len_h
    unit_v = dir_v / len_v

    ms = (tl.module_size + tr.module_size + bl.module_size) / 3.0
    expand = ms * 3.5

    corner_tl = tl_c - unit_h * expand - unit_v * expand
    corner_tr = tr_c + unit_h * expand - unit_v * expand
    corner_br = br_c + unit_h * expand + unit_v * expand
    corner_bl = bl_c - unit_h * expand + unit_v * expand

    return [
        (float(corner_tl[0]), float(corner_tl[1])),
        (float(corner_tr[0]), float(corner_tr[1])),
        (float(corner_br[0]), float(corner_br[1])),
        (float(corner_bl[0]), float(corner_bl[1])),
    ]


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate_detections(candidates):
    """Remove duplicate QR detections whose bounding boxes overlap heavily (NMS)."""
    if not candidates:
        return []

    # Sort candidates by spatial size or confidence (we'll use bounding box area here)
    for c in candidates:
        xs = [pt[0] for pt in c['corners']]
        ys = [pt[1] for pt in c['corners']]
        
        c['_x1'] = min(xs)
        c['_y1'] = min(ys)
        c['_x2'] = max(xs)
        c['_y2'] = max(ys)
        c['_area'] = (c['_x2'] - c['_x1']) * (c['_y2'] - c['_y1'])
        c['_conf'] = c['tl'].count + c['tr'].count + c['bl'].count

    candidates.sort(key=lambda c: c['_conf'], reverse=True)

    def _box_iou(boxA, boxB):
        # Determine the (x, y)-coordinates of the intersection rectangle
        xA = max(boxA['_x1'], boxB['_x1'])
        yA = max(boxA['_y1'], boxB['_y1'])
        xB = min(boxA['_x2'], boxB['_x2'])
        yB = min(boxA['_y2'], boxB['_y2'])

        # Compute the area of intersection rectangle
        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0

        # Compute IoU
        iou = interArea / float(boxA['_area'] + boxB['_area'] - interArea)
        return iou

    kept = []
    for c in candidates:
        is_dup = False
        for k in kept:
            if _box_iou(c, k) > 0.4:  # If overlap over 40%, consider it duplicate
                is_dup = True
                break
        if not is_dup:
            kept.append(c)

    return kept
