import cv2
import csv
import os
from evaluate import evaluate, load_detections
from qr_detector import detect_qrcodes
from main import scale_box_corners

def eval_subset():
    data_dir = '.'
    with open('public_train.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        entries = list(reader)[:50]
        
    results = []
    
    for i, entry in enumerate(entries):
        image_id = entry['image_id']
        image_path = os.path.join(data_dir, entry['image_path'])
        
        detections = detect_qrcodes(image_path, decode=False)
        if detections:
            for idx, det in enumerate(detections):
                corners = det['corners']
                corners = scale_box_corners(corners, 1.25)
                results.append({
                    'image_id': image_id,
                    'qr_index': idx,
                    'x0': int(round(corners[0][0])),
                    'y0': int(round(corners[0][1])),
                    'x1': int(round(corners[1][0])),
                    'y1': int(round(corners[1][1])),
                    'x2': int(round(corners[2][0])),
                    'y2': int(round(corners[2][1])),
                    'x3': int(round(corners[3][0])),
                    'y3': int(round(corners[3][1])),
                    'content': ''
                })
        print(f"[{i+1}/50] processed")
        
    output_path = 'output_subset.csv'
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'image_id', 'qr_index', 'x0', 'y0', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'content'
        ])
        writer.writeheader()
        writer.writerows(results)
        
    p, r, f1, tp, fp, fn = evaluate(output_path, 'output_train.csv')
    print(f"Subset Eval: TP={tp}, FP={fp}, FN={fn} | Precision={p:.4f}, Recall={r:.4f}, F1={f1:.4f}")

if __name__ == '__main__':
    eval_subset()
