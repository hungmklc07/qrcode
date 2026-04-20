import cv2
import csv
from evaluate import load_detections, polygon_iou

def test():
    print("Testing cv2.QRCodeDetector...")
    gts = load_detections('output_train.csv')
    
    with open('public_train.csv', 'r', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
        
    found_gt = 0
    total_gt = 0
    detector = cv2.QRCodeDetector()
    
    for i, entry in enumerate(entries[:50]): # test first 50
        image_id = entry['image_id']
        path = entry['image_path']
        img = cv2.imread(path)
        
        # Test default detector
        retval, points = detector.detectMulti(img)
        
        boxes = []
        if retval and points is not None:
            for p in points:
                if len(p) == 4:
                    boxes.append(p)
                    
        gt_boxes = gts.get(image_id, [])
        total_gt += len(gt_boxes)
        
        for gt in gt_boxes:
            for b in boxes:
                if polygon_iou(gt, b) >= 0.5:
                    found_gt += 1
                    break
                    
    print(f"Total GT objects in 50 imgs: {total_gt}")
    print(f"Recalled by cv2.QRCodeDetector: {found_gt}")
    
if __name__ == '__main__':
    test()
