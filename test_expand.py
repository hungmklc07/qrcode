import csv
from evaluate import load_detections, polygon_iou

def scale_box(box, scale_factor):
    """Scale a bounding box outward from its center."""
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    cx = sum(xs) / 4.0
    cy = sum(ys) / 4.0
    
    new_box = []
    for x, y in box:
        nx = cx + (x - cx) * scale_factor
        ny = cy + (y - cy) * scale_factor
        new_box.append((nx, ny))
    return new_box

def test():
    gts = load_detections('output_valid.csv')
    preds = load_detections('output.csv')
    
    scale_factors = [1.0, 1.1, 1.15, 1.2, 1.25, 1.3]
    
    for sf in scale_factors:
        tp = 0
        total_pred = 0
        total_gt = sum(len(b) for b in gts.values())
        
        for p_id, p_list in preds.items():
            gt_list = gts.get(p_id, [])
            total_pred += len(p_list)
            
            used_gt = []
            for p_box in p_list:
                scaled_p = scale_box(p_box, sf)
                best_iou = 0
                best_g = -1
                for j, g_box in enumerate(gt_list):
                    if j in used_gt: continue
                    iou = polygon_iou(scaled_p, g_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_g = j
                if best_iou >= 0.5:
                    tp += 1
                    used_gt.append(best_g)
                    
        fp = total_pred - tp
        fn = total_gt - tp
        p = tp / max(total_pred, 1)
        r = tp / total_gt
        f1 = 2 * p * r / max(p+r, 1e-6)
        print(f"Scale: {sf:.2f} | TP: {tp} | FP: {fp} | FN: {fn} | Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f}")
        
if __name__ == '__main__':
    test()
