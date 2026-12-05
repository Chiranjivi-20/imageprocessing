"""Purpose: Detects faces, license plates, and document-like quadrilaterals to build the list of regions that need redaction."""
from dataclasses import dataclass
import cv2
import numpy as np

from .config import AnonymizerConfig


@dataclass
class Detection:
    kind: str
    box: tuple  # x, y, w, h


def _cascade(name: str) -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(cv2.data.haarcascades + name)


class Detectors:
    def __init__(self):
        self.face = _cascade("haarcascade_frontalface_default.xml")
        self.plate = _cascade("haarcascade_russian_plate_number.xml")

    def run(self, frame: np.ndarray, cfg: AnonymizerConfig) -> list:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = []
        if cfg.detect_faces:
            found += self._faces(gray)
        if cfg.detect_plates:
            found += self._plates(gray)
        if cfg.detect_documents:
            found += self._quads(gray, frame.shape, cfg)
        return found

    def _faces(self, gray):
        normalized = cv2.equalizeHist(gray)
        boxes = self.face.detectMultiScale(
            normalized, scaleFactor=1.08, minNeighbors=4, minSize=(28, 28)
        )
        return [Detection("face", tuple(int(v) for v in b)) for b in boxes]

    def _plates(self, gray):
        normalized = cv2.equalizeHist(gray)
        boxes = self.plate.detectMultiScale(
            normalized, scaleFactor=1.05, minNeighbors=3, minSize=(40, 14)
        )
        return [Detection("plate", tuple(int(v) for v in b)) for b in boxes]

    def _quads(self, gray, shape, cfg):
        fh, fw = shape[:2]
        frame_area = fh * fw
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        block_size = max(15, min(51, (min(fh, fw) // 8) | 1))
        binary_images = [
            cv2.Canny(blurred, 30, 100),
            cv2.Canny(blurred, 60, 180),
            cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, block_size, 5,
            ),
            cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
            )[1],
        ]
        kernel = np.ones((3, 3), np.uint8)
        candidates = []
        for binary in binary_images:
            closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(
                closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < frame_area * 0.0003 or area > frame_area * 0.9:
                    continue
                perimeter = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
                if len(approx) != 4 or not cv2.isContourConvex(approx):
                    continue
                x, y, w, h = cv2.boundingRect(approx)
                if w < 16 or h < 16 or area / float(w * h) < 0.55:
                    continue
                candidates.append((area, (x, y, w, h)))

        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        out = []
        kept_boxes = []
        for area, box in candidates:
            if any(self._box_iou(box, kept) > 0.7 for kept in kept_boxes):
                continue
            x, y, w, h = box
            ratio = area / frame_area
            aspect = w / float(h)
            if (
                cfg.detect_documents and ratio >= cfg.min_area_ratio
                and 0.25 < aspect < 4.0
            ):
                out.append(Detection("document", box))
                kept_boxes.append(box)
        return out

    @staticmethod
    def _box_iou(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
            0, min(ay + ah, by + bh) - max(ay, by)
        )
        union = aw * ah + bw * bh - intersection
        return intersection / union if union else 0.0
