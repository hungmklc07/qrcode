"""
features.py — Feature Extraction for ML Filtering

Extracts geometric and signal-based numerical features from a candidate
QR code triplet to be used by a classical Machine Learning classifier.
"""
import numpy as np

def extract_features(group, gray=None):
    """
    Extract geometric and signal features from a grouped candidate. 
    group is a dict with keys: 'corners', 'tl', 'tr', 'bl'
    
    Returns a list of float features.
    """
    tl = group['tl']
    tr = group['tr']
    bl = group['bl']
    
    # 1. Geometric Features
    def _distance(p1, p2):
        return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
    
    tl_c = (tl.cx, tl.cy)
    tr_c = (tr.cx, tr.cy)
    bl_c = (bl.cx, bl.cy)
    
    dist_top = _distance(tl_c, tr_c)
    dist_left = _distance(tl_c, bl_c)
    dist_diag = _distance(tr_c, bl_c)
    
    # Side aspect ratio (closer to 1 is better for QR codes)
    max_side = max(dist_top, dist_left)
    aspect_ratio = min(dist_top, dist_left) / max_side if max_side > 0 else 0
    
    # Diagonal ratio: expected is approx sqrt(2) * avg_side
    avg_side = (dist_top + dist_left) / 2
    diag_ratio = dist_diag / (avg_side * np.sqrt(2)) if avg_side > 0 else 0

    # Module size consistency
    sizes = [tl.module_size, tr.module_size, bl.module_size]
    avg_size = sum(sizes) / 3.0
    size_variance = np.std(sizes) / avg_size if avg_size > 0 else 0
    
    # FP average confidence (count)
    avg_confidence = float(tl.count + tr.count + bl.count) / 3.0
    min_confidence = float(min(tl.count, tr.count, bl.count))
    max_confidence = float(max(tl.count, tr.count, bl.count))
    
    # Number of modules between centers
    modules_h = dist_top / avg_size if avg_size > 0 else 0
    modules_v = dist_left / avg_size if avg_size > 0 else 0
    
    # Orthogonality / Rectangularity feature
    corners = group.get('corners', [])
    orthogonality_score = 0.0
    if len(corners) == 4:
        c_tl, c_tr, c_br, c_bl = corners
        def _angle(p0, p1, p2): # Angle at p0
            v1 = np.array([p1[0] - p0[0], p1[1] - p0[1]])
            v2 = np.array([p2[0] - p0[0], p2[1] - p0[1]])
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 == 0 or n2 == 0: return 0.0
            cos_theta = np.dot(v1, v2) / (n1 * n2)
            return np.arccos(np.clip(cos_theta, -1.0, 1.0)) * 180 / np.pi
            
        a1 = _angle(c_tl, c_tr, c_bl)
        a2 = _angle(c_tr, c_br, c_tl)
        a3 = _angle(c_br, c_bl, c_tr)
        a4 = _angle(c_bl, c_tl, c_br)
        orthogonality_score = float(np.std([a1, a2, a3, a4]))

    # 2. Image signal features (if gray is available)
    std_center = 0.0
    transition_h_ratio = 0.0
    transition_v_ratio = 0.0
    
    if gray is not None:
        h, w = gray.shape[:2]
        
        # Timing transitions checking
        def _get_transitions(p1, p2, expected_mods):
            if expected_mods <= 0: return 0.0
            n_samples = min(200, max(20, int(expected_mods * 2)))
            xs = np.linspace(p1[0], p2[0], n_samples)
            ys = np.linspace(p1[1], p2[1], n_samples)
            vals = []
            for x, y in zip(xs, ys):
                ix, iy = int(round(x)), int(round(y))
                if 0 <= ix < w and 0 <= iy < h:
                    vals.append(gray[iy, ix])
            if len(vals) < 10: return 0.0
            arr = np.array(vals)
            med = np.median(arr)
            bin_vals = (arr > med).astype(int)
            trans = np.sum(np.abs(np.diff(bin_vals)))
            # Normalize transition count relative to expected modules
            return float(trans) / float(expected_mods)

        transition_h_ratio = _get_transitions(tl_c, tr_c, modules_h)
        transition_v_ratio = _get_transitions(tl_c, bl_c, modules_v)
        
        # Central variance check (to ensure it's not a block of solid color)
        center_x = (tl_c[0] + tr_c[0] + bl_c[0]) / 3
        center_y = (tl_c[1] + tr_c[1] + bl_c[1]) / 3
        
        vals = []
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                nx = int(center_x + dx * avg_size * 2)
                ny = int(center_y + dy * avg_size * 2)
                if 0 <= nx < w and 0 <= ny < h:
                    vals.append(gray[ny, nx])
        if len(vals) > 0:
            std_center = float(np.std(vals))
            
    return [
        aspect_ratio,
        diag_ratio,
        size_variance,
        avg_confidence,
        min_confidence,
        max_confidence,
        modules_h,
        modules_v,
        orthogonality_score,
        std_center,
        transition_h_ratio,
        transition_v_ratio
    ]
