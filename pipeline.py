"""Purpose: Orchestrates detection, tracking, exclusion toggling, and redaction across a video stream or a processed file."""
import time
import cv2
import numpy as np

from .config import AnonymizerConfig
from .detectors import Detectors
from .shaders import apply_shader
from .tracker import RegionTracker

_DETECTORS = None  # cascades are loaded once and shared


def _get_detectors() -> Detectors:
    global _DETECTORS
    if _DETECTORS is None:
        _DETECTORS = Detectors()
    return _DETECTORS


class Anonymizer:
    """Stateful per-stream pipeline: detect every N frames, track in between, redact."""

    def __init__(self, config: AnonymizerConfig | None = None):
        self.config = config or AnonymizerConfig()
        self.tracker = RegionTracker()
        self.frame_idx = 0

    def update_config(self, **changes):
        merged = {**self.config.model_dump(), **changes}
        self.config = AnonymizerConfig.model_validate(merged)

    def reset(self):
        self.tracker = RegionTracker()
        self.frame_idx = 0

    def process(self, frame: np.ndarray, manual_boxes: list | None = None):
        t0 = time.perf_counter()
        cfg = self.config
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.tracker.track(gray)

        detected = self.frame_idx % cfg.detect_interval == 0
        if detected:
            dets = _get_detectors().run(frame, cfg)
            self.tracker.update(gray, dets, cfg.smoothing)

        out = frame.copy()
        counts: dict = {}
        fh, fw = frame.shape[:2]
        objects = []
        for track_id, kind, box, excluded in self.tracker.boxes():
            objects.append({
                "id": track_id,
                "kind": kind,
                "box": [float(v) for v in box],
                "excluded": excluded,
            })
            x, y, w, h = box
            px, py = w * cfg.padding, h * cfg.padding
            padded = (x - px, y - py, w + 2 * px, h + 2 * py)
            if not excluded:
                apply_shader(out, padded, cfg.shader, cfg.blocks)
            if cfg.show_borders:
                p1 = (int(max(0, padded[0])), int(max(0, padded[1])))
                p2 = (int(min(fw - 1, padded[0] + padded[2])), int(min(fh - 1, padded[1] + padded[3])))
                color = (127, 209, 168) if excluded else (77, 90, 255)
                cv2.rectangle(out, p1, p2, color, 2)
                cv2.putText(out, kind, (p1[0] + 4, max(14, p1[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            if not excluded:
                counts[kind] = counts.get(kind, 0) + 1

        for box in manual_boxes or []:
            x, y, w, h = box
            px, py = w * cfg.padding, h * cfg.padding
            apply_shader(
                out, (x - px, y - py, w + 2 * px, h + 2 * py),
                cfg.shader, cfg.blocks,
            )

        self.frame_idx += 1
        stats = {
            "regions": sum(counts.values()),
            "by_kind": counts,
            "objects": objects,
            "detected": detected,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        return out, stats

    def toggle_exclusion(self, track_id: int) -> bool:
        return self.tracker.toggle_exclusion(track_id)
