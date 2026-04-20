import cv2
import csv
import urllib.request
import os
from evaluate import load_detections, polygon_iou

def download_wechat_models():
    urls = {
        "detect.prototxt": "https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode/detect.prototxt",
        "detect.caffemodel": "https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode/detect.caffemodel",
        "sr.prototxt": "https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode/sr.prototxt",
        "sr.caffemodel": "https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode/sr.caffemodel",
    }
    
    for filename, url in urls.items():
        if not os.path.exists(filename):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(url, filename)

def test():
    try:
        download_wechat_models()
        detector = cv2.wechat_qrcode_WeChatQRCode(
            "detect.prototxt", "detect.caffemodel",
            "sr.prototxt", "sr.caffemodel"
        )
    except Exception as e:
        print("WeChat QR not available in this OpenCV build.", e)
        return

    print("Testing WeChat QR Detector...")
    gts = load_detections('output_train.csv')
    
    with open('public_train.csv', 'r', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
        
    found_gt = 0
    total_gt = 0
    
    for i, entry in enumerate(entries[:50]): # test first 50
        image_id = entry['image_id']
        path = entry['image_path']
        img = cv2.imread(path)
        
        res, points = detector.detectAndDecode(img)
        
        boxes = []
        if points is not None:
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
    print(f"Recalled by WeChatQRCode: {found_gt}")

if __name__ == '__main__':
    test()
