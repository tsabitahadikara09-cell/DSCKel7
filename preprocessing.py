from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image


@dataclass
class ImagePreprocessConfig:
    """Konfigurasi preprocessing citra lesi kulit (aman & modular)."""

    enable_hair_removal: bool = True
    hair_kernel_size: int = 15
    hair_thresh: int = 12
    hair_inpaint_radius: int = 3

    enable_filtering: bool = True
    filter_method: str = "bilateral"  # "bilateral" | "gaussian" | "median"
    filter_ksize: int = 5

    enable_segmentation: bool = True
    segment_padding_ratio: float = 0.12
    min_mask_area_ratio: float = 0.02

    # Jika True, citra hasil dipaksa jadi 3-channel grayscale (R=G=B).
    # Umumnya disarankan False untuk klasifikasi lesi kulit agar warna tetap terbaca,
    # kecuali memang ingin menguji efek grayscale penuh.
    force_grayscale_rgb: bool = False

    # Jika True, menyisipkan channel grayscale ter-normalisasi sebagai channel ke-4
    # (hanya dipakai jika model mendukung 4 channel; default False untuk EfficientNet-B0 RGB).
    add_grayscale_channel: bool = False

    target_size: Tuple[int, int] = (224, 224)


def remove_hair_rgb(
    img_rgb: np.ndarray,
    kernel_size: int = 15,
    thresh_val: int = 12,
    inpaint_radius: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Menghilangkan rambut halus pada citra RGB menggunakan morphological black-hat
    dan cv2.inpaint. Mengembalikan (citra_bersih_rgb, mask_rambut).
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    k = max(3, int(kernel_size) | 1)  # pastikan ganjil
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, int(thresh_val), 255, cv2.THRESH_BINARY)

    # Sedikit dilasi agar helai rambut tertutup penuh saat inpaint
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hair_mask = cv2.dilate(hair_mask, dilate_kernel, iterations=1)

    if np.count_nonzero(hair_mask) == 0:
        return img_rgb.copy(), hair_mask

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(img_bgr, hair_mask, float(inpaint_radius), cv2.INPAINT_TELEA)
    cleaned_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
    return cleaned_rgb, hair_mask


def apply_smoothing_filter(
    img_rgb: np.ndarray,
    method: str = "bilateral",
    ksize: int = 5,
) -> np.ndarray:
    """Filtering noise pada citra RGB (bilateral / gaussian / median)."""
    k = max(3, int(ksize) | 1)  # pastikan ganjil
    mode = (method or "bilateral").strip().lower()

    if mode == "gaussian":
        return cv2.GaussianBlur(img_rgb, (k, k), sigmaX=0)
    if mode == "median":
        return cv2.medianBlur(img_rgb, k)

    # Default: bilateral filter (menjaga tepi lesi tetap jelas sambil meredam noise)
    return cv2.bilateralFilter(img_rgb, d=k, sigmaColor=50, sigmaSpace=50)


def segment_lesion_region(
    img_rgb: np.ndarray,
    padding_ratio: float = 0.12,
    min_mask_area_ratio: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segmentasi area lesi secara heuristik (Otsu pada LAB/grayscale + largest contour)
    dan crop area lesi dengan padding. Jika segmentasi tidak meyakinkan,
    otomatis fallback ke citra utuh agar tidak merusak sampel.
    Mengembalikan (cropped_rgb, lesion_mask).
    """
    h, w, _ = img_rgb.shape
    total_area = float(h * w)
    if total_area <= 0:
        return img_rgb.copy(), np.zeros((h, w), dtype=np.uint8)

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    # Channel L dan B sering membantu memisahkan lesi berpigmen dari kulit sekitar
    l_chan, _, b_chan = cv2.split(lab)
    blur = cv2.GaussianBlur(l_chan, (5, 5), 0)

    _, mask_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Bersihkan noise kecil & tutup lubang kecil di dalam lesi
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask_otsu, cv2.MORPH_CLOSE, close_k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_rgb.copy(), mask

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))

    # Cegah crop terlalu kecil atau hampir seluruh gambar secara tidak wajar
    if area < (total_area * min_mask_area_ratio) or area > (total_area * 0.95):
        return img_rgb.copy(), mask

    x, y, cw, ch = cv2.boundingRect(largest)
    pad_x = int(cw * padding_ratio)
    pad_y = int(ch * padding_ratio)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + cw + pad_x)
    y2 = min(h, y + ch + pad_y)

    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return img_rgb.copy(), mask

    lesion_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(lesion_mask, [largest], -1, 255, thickness=-1)

    cropped = img_rgb[y1:y2, x1:x2]
    return cropped, lesion_mask


def compute_grayscale(img_rgb: np.ndarray) -> np.ndarray:
    """Hitung citra grayscale 2D (uint8) dari citra RGB."""
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)


def preprocess_lesion_image(
    pil_image: Image.Image,
    config: Optional[ImagePreprocessConfig] = None,
) -> Tuple[Image.Image, dict]:
    """
    Pipeline utama preprocessing citra lesi:
    Hair Removal -> Filtering -> Segmentasi/Crop -> Grayscale (opsional).
    Mengembalikan (PIL.Image siap masuk transform/model, info_debug).
    """
    cfg = config or ImagePreprocessConfig()
    img_rgb = np.array(pil_image.convert("RGB"), dtype=np.uint8)

    info = {
        "hair_removed": False,
        "filtered": False,
        "segmented": False,
        "grayscale_forced": bool(cfg.force_grayscale_rgb),
        "orig_shape": img_rgb.shape[:2],
    }

    current = img_rgb

    if cfg.enable_hair_removal:
        current, _ = remove_hair_rgb(
            current,
            kernel_size=cfg.hair_kernel_size,
            thresh_val=cfg.hair_thresh,
            inpaint_radius=cfg.hair_inpaint_radius,
        )
        info["hair_removed"] = True

    if cfg.enable_filtering:
        current = apply_smoothing_filter(
            current,
            method=cfg.filter_method,
            ksize=cfg.filter_ksize,
        )
        info["filtered"] = True

    if cfg.enable_segmentation:
        cropped, _ = segment_lesion_region(
            current,
            padding_ratio=cfg.segment_padding_ratio,
            min_mask_area_ratio=cfg.min_mask_area_ratio,
        )
        if cropped.shape[:2] != current.shape[:2]:
            info["segmented"] = True
        current = cropped

    if cfg.force_grayscale_rgb:
        gray = compute_grayscale(current)
        current = np.stack([gray, gray, gray], axis=-1)

    out_pil = Image.fromarray(current, mode="RGB")
    if cfg.target_size is not None:
        out_pil = out_pil.resize(cfg.target_size, Image.Resampling.BILINEAR)

    info["final_shape"] = (out_pil.height, out_pil.width)
    return out_pil, info