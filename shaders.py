"""Purpose: Implements the redaction effects used to hide tracked regions with pixelation, inpainting, outlines, or solid blocks."""
import cv2
import numpy as np


def pixelate(roi: np.ndarray, blocks: int = 12) -> np.ndarray:
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return roi
    short = min(h, w)
    bw = max(1, round(blocks * w / short))
    bh = max(1, round(blocks * h / short))
    small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def inpaint(roi: np.ndarray, blocks: int = 12) -> np.ndarray:
    """Erase fine detail while keeping the surrounding colour/texture feel."""
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return roi
    k = max(3, (min(h, w) // 6) | 1)  # odd kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel)   # removes dark strokes
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)  # removes bright strokes
    return cv2.GaussianBlur(opened, (k, k), 0)


def outline(roi: np.ndarray, blocks: int = 12) -> np.ndarray:
    """Canny sketch on a flat background: keeps shape, hides content."""
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return roi
    fill = np.median(roi.reshape(-1, 3), axis=0).astype(np.uint8)
    out = np.empty_like(roi)
    out[:] = (fill * 0.35).astype(np.uint8)
    small = pixelate(roi, max(blocks * 2, 8))  # coarse structure only
    edges = cv2.Canny(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 40, 120)
    out[edges > 0] = (230, 230, 230)
    return out


def solid(roi: np.ndarray, blocks: int = 12) -> np.ndarray:
    out = np.empty_like(roi)
    out[:] = (24, 24, 24)
    return out


SHADERS = {"pixelate": pixelate, "inpaint": inpaint, "outline": outline, "solid": solid}


def apply_shader(frame: np.ndarray, box, name: str, blocks: int) -> None:
    """Redact box=(x, y, w, h) in place."""
    fh, fw = frame.shape[:2]
    x, y, w, h = (int(round(v)) for v in box)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = frame[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = SHADERS[name](roi, blocks)
