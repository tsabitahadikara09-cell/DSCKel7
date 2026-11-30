import cv2
import numpy as np

METHOD_DESCRIPTIONS = {
    "Filtering": "Mengurangi noise dengan Mean, Median, atau Gaussian filter.",
    "Segmentation & Masking": "Segmentasi berbasis intensitas Otsu dengan mask lesi putih dan latar hitam. Ini pendekatan klasik, bukan anotasi klinis.",
    "Enhancement": "CLAHE pada kanal luminance untuk meningkatkan kontras lokal.",
    "Hair Removal": "Black-hat morphology mendeteksi kandidat rambut, lalu inpainting memperbaiki area rambut.",
    "Grayscale": "Mengubah citra RGB menjadi grayscale tiga kanal."
}

def _rgb_array(image):
    if hasattr(image, "convert"):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    return arr[:, :, :3].astype(np.uint8)

def apply_filter(image, filter_type="Gaussian", kernel=5):
    arr = _rgb_array(image)
    k = max(3, int(kernel))
    if k % 2 == 0:
        k += 1
    kind = filter_type.lower()
    if kind == "mean":
        return cv2.blur(arr, (k, k))
    if kind == "median":
        return cv2.medianBlur(arr, k)
    return cv2.GaussianBlur(arr, (k, k), 0)

def segment_lesion(image):
    arr = _rgb_array(image)
    # Saturation membantu memisahkan lesi berpigmen dari kulit pada banyak,
    # tetapi tidak semua, citra dermoskopi.
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    channel = hsv[:, :, 1]
    channel = cv2.GaussianBlur(channel, (5, 5), 0)
    _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Pilih foreground yang lebih kecil agar area lesi cenderung putih.
    if np.mean(mask > 0) > 0.5:
        mask = cv2.bitwise_not(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Ambil komponen terhubung terbesar untuk mengurangi noise.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)
    segmented = np.zeros_like(arr)
    segmented[mask > 0] = arr[mask > 0]
    return mask, segmented

def enhance_image(image, clip_limit=2.0):
    arr = _rgb_array(image)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((enhanced_l, a, b)), cv2.COLOR_LAB2RGB)

def remove_hair(image, threshold_value=None, kernel_size=17, inpaint_radius=3):
    arr = _rgb_array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    k = max(9, int(kernel_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    blackhat = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)
    if threshold_value is None:
        _, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(blackhat, int(threshold_value), 255, cv2.THRESH_BINARY)
    # Buang titik sangat kecil, tetapi pertahankan garis rambut.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cleaned = cv2.inpaint(arr, mask, float(inpaint_radius), cv2.INPAINT_TELEA)
    return blackhat, mask, cleaned

def preprocess_image(image, method, **kwargs):
    arr = _rgb_array(image)
    if method == "Filtering":
        return apply_filter(arr, kwargs.get("filter_type", "Gaussian"), kwargs.get("kernel", 5))
    if method == "Segmentation & Masking":
        return segment_lesion(arr)
    if method == "Enhancement":
        return enhance_image(arr, kwargs.get("clip_limit", 2.0))
    if method == "Hair Removal":
        return remove_hair(arr, kwargs.get("threshold_value"), kwargs.get("kernel_size", 17),
                           kwargs.get("inpaint_radius", 3))
    if method == "Grayscale":
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return arr
