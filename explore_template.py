import cv2
import numpy as np

def create_template(size):
    """Creates a perfect 1:1:3:1:1 finder pattern template."""
    # Find closest odd multiple of 7
    base = int(round(size / 7.0))
    if base == 0: base = 1
    
    t_size = base * 7
    template = np.full((t_size, t_size), 255, dtype=np.uint8)
    
    # Outer black
    cv2.rectangle(template, (0, 0), (t_size-1, t_size-1), 0, base)
    # Inner black
    cv2.rectangle(template, (base*2, base*2), (t_size - base*2 - 1, t_size - base*2 - 1), 0, -1)
    
    return template

def test():
    import csv
    from evaluate import load_detections, polygon_iou
    
    print("Testing Template Matching...")
    gts = load_detections('output_train.csv')
    
    with open('public_train.csv', 'r', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
        
    found_gt = 0
    total_gt = 0
    
    for i, entry in enumerate(entries[:50]):
        image_id = entry['image_id']
        path = entry['image_path']
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        
        # Scale image to 800px max
        h, w = img.shape
        scale = 1.0
        if max(h, w) > 800:
            scale = 800 / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale)
            
        points = []
        for size in [14, 21, 28, 35, 42, 49, 56, 70]:
            template = create_template(size)
            if template.shape[0] > img.shape[0] or template.shape[1] > img.shape[1]:
                continue
                
            res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
            threshold = 0.55 # Lower threshold to catch hazy ones
            loc = np.where(res >= threshold)
            for pt in zip(*loc[::-1]):
                cx = pt[0] + template.shape[1]//2
                cy = pt[1] + template.shape[0]//2
                points.append((cx, cy))
                
        # If we have points, group them to avoid billions of boxes?
        # Let's just assume we pair them up blindly and make random boxes
        # To test RECALL of the Candidate Generator, we just check if any GT contains the points!
        # If 3 points of a FT pattern hit inside the 3 corners of the GT box, we consider it a hit!
        
        gt_boxes = gts.get(image_id, [])
        total_gt += len(gt_boxes)
        
        for gt in gt_boxes:
            # check if our points fall near the corners of the GT box
            xs = [p[0] for p in gt]
            ys = [p[1] for p in gt]
            minx, maxx, miny, maxy = min(xs)*scale, max(xs)*scale, min(ys)*scale, max(ys)*scale
            
            # Count points inside GT box
            pts_inside = [p for p in points if minx <= p[0] <= maxx and miny <= p[1] <= maxy]
            if len(pts_inside) >= 3:
                found_gt += 1
                
    print(f"Total GT objects in 50 imgs: {total_gt}")
    print(f"GT objects with >= 3 template points inside: {found_gt}")

if __name__ == '__main__':
    test()
