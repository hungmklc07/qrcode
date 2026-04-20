import cv2

def preprocess(image, max_dim=800):
    h, w = image.shape[:2]
    scale = 1.0

    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    binaries = []

    # 1. Global Otsu
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binaries.append(otsu)

    # 2. Adaptive Gaussian with MULTIPLE block sizes to capture both tiny and huge QRs!
    block_sizes = [15, 31, 71] # Added small blocks and large blocks
    for bs in block_sizes:
        if bs >= min(h, w) - 2: continue # Ensure window isn't larger than image
        adaptive_g = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, 5
        )
        binaries.append(adaptive_g)
        
        adaptive_m = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, 5
        )
        binaries.append(adaptive_m)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    final_binaries = []
    for b in binaries:
        final_binaries.append(b)
        # Add morphological variations to reconnect breaks
        final_binaries.append(cv2.morphologyEx(b, cv2.MORPH_CLOSE, kernel))
        
    return gray, final_binaries, scale
