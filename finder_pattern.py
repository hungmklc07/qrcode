"""
finder_pattern.py — QR Code Finder Pattern Detection.

Detects the three characteristic finder patterns (bullseye squares) of QR codes
using ratio-based line scanning (1:1:3:1:1 black-white pattern) with
horizontal+vertical cross-validation and clustering.
"""

import cv2
import numpy as np


class FinderPattern:
    """Represents a detected QR code finder pattern."""

    __slots__ = ['cx', 'cy', 'module_size', 'count']

    def __init__(self, cx, cy, module_size, count=1):
        self.cx = float(cx)
        self.cy = float(cy)
        self.module_size = float(module_size)
        self.count = count

    def __repr__(self):
        return f"FP({self.cx:.0f},{self.cy:.0f},mod={self.module_size:.1f},n={self.count})"

    @property
    def estimated_size(self):
        return self.module_size * 7


# ---------------------------------------------------------------------------
# Ratio checking
# ---------------------------------------------------------------------------

def _check_ratio(counts, tolerance=0.7):
    """Check if 5 run-length counts match the 1:1:3:1:1 finder pattern ratio."""
    total = int(counts[0]) + int(counts[1]) + int(counts[2]) + int(counts[3]) + int(counts[4])
    if total < 7:
        return False
    module = total / 7.0
    expected = (1, 1, 3, 1, 1)
    for i in range(5):
        exp = expected[i] * module
        if abs(int(counts[i]) - exp) > tolerance * exp:
            return False
    return True


# ---------------------------------------------------------------------------
# Line scanning
# ---------------------------------------------------------------------------

def _scan_line(line):
    """Scan a 1-D binary array for 1:1:3:1:1 patterns."""
    n = len(line)
    if n < 7:
        return []

    diffs = np.diff(line.astype(np.int16))
    change_pos = np.flatnonzero(diffs)
    if len(change_pos) == 0:
        return []

    num_changes = len(change_pos)
    starts = np.empty(num_changes + 1, dtype=np.int32)
    starts[0] = 0
    starts[1:] = change_pos + 1

    lengths = np.empty(num_changes + 1, dtype=np.int32)
    lengths[:-1] = np.diff(starts)
    lengths[-1] = n - starts[-1]

    values = line[starts]
    num_runs = len(lengths)
    results = []

    for i in range(num_runs - 4):
        if values[i] != 0:
            continue
        if values[i+1] == 0 or values[i+2] != 0 or values[i+3] == 0 or values[i+4] != 0:
            continue

        c0, c1, c2, c3, c4 = int(lengths[i]), int(lengths[i+1]), int(lengths[i+2]), int(lengths[i+3]), int(lengths[i+4])
        total = c0 + c1 + c2 + c3 + c4
        if total < 7:
            continue

        module = total / 7.0
        tol = module * 0.7

        if (abs(c0 - module) < tol and
            abs(c1 - module) < tol and
            abs(c2 - 3 * module) < 3 * tol and
            abs(c3 - module) < tol and
            abs(c4 - module) < tol):

            center = int(starts[i]) + total // 2
            results.append((center, module))

    return results


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def _cross_check_vertical(binary, cx, cy, expected_module):
    """Verify a horizontal candidate vertically. Returns refined cy or None."""
    h = binary.shape[0]
    cx = int(round(cx))
    cy = int(round(cy))
    if cx < 0 or cx >= binary.shape[1] or cy < 0 or cy >= h:
        return None

    col = binary[:, cx]
    counts = [0, 0, 0, 0, 0]

    y = cy
    while y >= 0 and col[y] == 0:
        counts[2] += 1; y -= 1
    if y < 0: return None
    top_center = y + 1

    while y >= 0 and col[y] != 0:
        counts[1] += 1; y -= 1
    if counts[1] == 0: return None

    while y >= 0 and col[y] == 0:
        counts[0] += 1; y -= 1
    if counts[0] == 0: return None

    y = cy + 1
    while y < h and col[y] == 0:
        counts[2] += 1; y += 1
    if y >= h: return None
    bot_center = y - 1

    while y < h and col[y] != 0:
        counts[3] += 1; y += 1
    if counts[3] == 0: return None

    while y < h and col[y] == 0:
        counts[4] += 1; y += 1
    if counts[4] == 0: return None

    if not _check_ratio(counts, tolerance=0.7):
        return None

    total = sum(counts)
    vert_module = total / 7.0
    if abs(vert_module - expected_module) > expected_module * 0.8:
        return None

    return (top_center + bot_center) / 2.0


def _cross_check_horizontal(binary, cx, cy, expected_module):
    """Verify a vertical candidate horizontally. Returns refined cx or None."""
    w = binary.shape[1]
    cx = int(round(cx))
    cy = int(round(cy))
    if cy < 0 or cy >= binary.shape[0] or cx < 0 or cx >= w:
        return None

    row = binary[cy, :]
    counts = [0, 0, 0, 0, 0]

    x = cx
    while x >= 0 and row[x] == 0:
        counts[2] += 1; x -= 1
    if x < 0: return None
    left_center = x + 1

    while x >= 0 and row[x] != 0:
        counts[1] += 1; x -= 1
    if counts[1] == 0: return None

    while x >= 0 and row[x] == 0:
        counts[0] += 1; x -= 1
    if counts[0] == 0: return None

    x = cx + 1
    while x < w and row[x] == 0:
        counts[2] += 1; x += 1
    if x >= w: return None
    right_center = x - 1

    while x < w and row[x] != 0:
        counts[3] += 1; x += 1
    if counts[3] == 0: return None

    while x < w and row[x] == 0:
        counts[4] += 1; x += 1
    if counts[4] == 0: return None

    if not _check_ratio(counts, tolerance=0.7):
        return None

    total = sum(counts)
    horiz_module = total / 7.0
    if abs(horiz_module - expected_module) > expected_module * 0.8:
        return None

    return (left_center + right_center) / 2.0


def _find_patterns_by_contours(binary):
    """Detect finder patterns via nested contour analysis."""
    contours, hierarchy = cv2.findContours(
        cv2.bitwise_not(binary), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None or len(contours) == 0:
        return []

    hierarchy = hierarchy[0]
    patterns = []

    for i in range(len(contours)):
        child_idx = hierarchy[i][2]
        if child_idx == -1: continue

        grandchild_idx = hierarchy[child_idx][2]
        if grandchild_idx == -1: continue

        areas = []
        valid = True
        for idx in [i, child_idx, grandchild_idx]:
            c = contours[idx]
            area = cv2.contourArea(c)
            if area < 10:  # Reduced from 30
                valid = False
                break

            rect = cv2.minAreaRect(c)
            rw, rh = rect[1]
            if rw == 0 or rh == 0:
                valid = False
                break

            aspect = max(rw, rh) / min(rw, rh)
            if aspect > 3.0:  # Expanded from 1.8
                valid = False
                break

            areas.append(area)

        if not valid or len(areas) < 3: continue

        outer, middle, inner = areas
        if middle == 0 or inner == 0: continue
        r1 = outer / middle
        r2 = middle / inner

        if 0.5 < r1 < 8.0 and 0.5 < r2 < 10.0:  # Significantly relaxed
            M = cv2.moments(contours[i])
            if M['m00'] > 0:
                cx = M['m10'] / M['m00']
                cy = M['m01'] / M['m00']
                rect = cv2.minAreaRect(contours[i])
                module_size = max(rect[1]) / 7.0
                if module_size >= 0.5:
                    patterns.append(FinderPattern(cx, cy, module_size))

    return patterns

# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def _cluster_patterns(patterns, merge_distance_ratio=0.5):
    """Merge nearby finder pattern detections into clusters."""
    if not patterns:
        return []

    clusters = []  # Each: [sum_cx, sum_cy, sum_ms, count]

    for p in patterns:
        merged = False
        for c in clusters:
            n = c[3]
            avg_cx = c[0] / n
            avg_cy = c[1] / n
            avg_ms = c[2] / n

            dist = np.sqrt((avg_cx - p.cx) ** 2 + (avg_cy - p.cy) ** 2)
            threshold = max(avg_ms, p.module_size) * 7 * merge_distance_ratio

            if dist < threshold:
                c[0] += p.cx
                c[1] += p.cy
                c[2] += p.module_size
                c[3] += 1
                merged = True
                break

        if not merged:
            clusters.append([p.cx, p.cy, p.module_size, 1])

    result = []
    for c in clusters:
        n = c[3]
        result.append(FinderPattern(c[0] / n, c[1] / n, c[2] / n, n))

    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def find_finder_patterns(binaries):
    """Detect all finder patterns across multiple binary images."""
    all_candidates = []

    for binary in binaries:
        h, w = binary.shape

        # Row scanning
        for row_idx in range(h):
            hits = _scan_line(binary[row_idx, :])
            for cx, module in hits:
                ref_cy = _cross_check_vertical(binary, cx, row_idx, module)
                if ref_cy is not None:
                    all_candidates.append(FinderPattern(cx, ref_cy, module))

        # Column scanning
        for col_idx in range(w):
            hits = _scan_line(binary[:, col_idx])
            for cy, module in hits:
                ref_cx = _cross_check_horizontal(binary, col_idx, cy, module)
                if ref_cx is not None:
                    all_candidates.append(FinderPattern(ref_cx, cy, module))

        # Contour scanning
        contour_patterns = _find_patterns_by_contours(binary)
        all_candidates.extend(contour_patterns)

    # Cluster
    clustered = _cluster_patterns(all_candidates)

    # Filter by confidence — require at least 2 hits across all binary thresholds/scans
    # If fewer than 3 candidates, just return them as is
    if len(clustered) < 3:
        return clustered

    confirmed = [p for p in clustered if p.count >= 2]
    
    # If we couldn't even find 3 confirmed patterns, fallback to all clusters
    if len(confirmed) < 3:
        # Sort by count descending
        clustered.sort(key=lambda p: p.count, reverse=True)
        confirmed = clustered[:min(len(clustered), 20)]
        
    return confirmed
