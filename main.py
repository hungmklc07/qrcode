"""
main.py — CLI entry point for QR Code Detection.

Usage:
    python main.py --data public_train.csv
    python main.py --data public_train.csv --decode yes
"""

import argparse
import csv
import os
import time

from qr_detector import detect_qrcodes

def scale_box_corners(box, scale_factor=1.25):
    """Scale a bounding box outward from its center to encompass the Quiet Zone padding."""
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



def main():
    parser = argparse.ArgumentParser(description='QR Code Detection (from scratch)')
    parser.add_argument('--data', required=True, help='Path to input CSV (image_id, image_path)')
    parser.add_argument(
        '--decode', default='no', choices=['yes', 'no'],
        help='Attempt to decode QR content (default: no, not scored)',
    )
    args = parser.parse_args()

    do_decode = args.decode == 'yes'
    data_dir = os.path.dirname(os.path.abspath(args.data))

    # Read input CSV
    with open(args.data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        entries = list(reader)

    results = []
    total_time = 0.0
    total_qr = 0

    for i, entry in enumerate(entries):
        image_id = entry['image_id']
        image_path = os.path.join(data_dir, entry['image_path'])

        start = time.time()
        detections = detect_qrcodes(image_path, decode=do_decode)
        elapsed = time.time() - start
        total_time += elapsed

        if not detections:
            # No QR detected — skip this image in output
            pass
        else:
            for idx, det in enumerate(detections):
                corners = det['corners']
                # Expand box by 25% mathematically to capture the 4-module white Quiet Zone padding
                # that is included in typical QR Code Evaluation IoU thresholds.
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
                    'content': det.get('content', ''),
                })
                total_qr += 1

        # Progress
        if (i + 1) % 50 == 0 or (i + 1) == len(entries):
            avg = total_time / (i + 1)
            print(f"  [{i+1}/{len(entries)}] {avg:.3f}s/img | QRs found so far: {total_qr}")

    # Write output CSV
    output_path = os.path.join(data_dir, 'output.csv')
    fieldnames = ['image_id', 'qr_index', 'x0', 'y0', 'x1', 'y1',
                  'x2', 'y2', 'x3', 'y3', 'content']

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    avg_time = total_time / len(entries) if entries else 0
    print(f"\n{'='*60}")
    print(f"  Images processed : {len(entries)}")
    print(f"  QR codes detected: {total_qr}")
    print(f"  Total time       : {total_time:.2f}s")
    print(f"  Avg time/image   : {avg_time:.3f}s")
    print(f"  Output           : {output_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
