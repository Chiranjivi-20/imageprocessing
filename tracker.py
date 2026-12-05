"""Purpose: Tracks redaction boxes between detection frames using optical flow and IoU matching so objects remain consistently anonymized."""
from dataclasses import dataclass
import cv2
import numpy as np


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    kind: str
    box: np.ndarray            # float x, y, w, h
    pts: np.ndarray = None     # Nx1x2 features inside the box
    misses: int = 0
    hits: int = 1
    excluded: bool = False


class RegionTracker:
    LK = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def __init__(self, max_misses: int = 3):
        self.tracks: list = []
        self.prev_gray = None
        self.next_id = 1
        self.max_misses = max_misses

    def _seed(self, gray, box):
        x, y, w, h = (int(v) for v in box)
        mask = np.zeros_like(gray)
        mask[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 255
        return cv2.goodFeaturesToTrack(gray, maxCorners=40, qualityLevel=0.01,
                                       minDistance=6, mask=mask)

    def add_manual_track(self, gray, box):
        """Seed a persistent track from a user-selected region."""
        if self.prev_gray is None:
            self.prev_gray = gray
        box = np.array(box, dtype=float)
        track = Track(
            self.next_id, "manual", box, self._seed(gray, box), excluded=True
        )
        self.tracks.append(track)
        self.next_id += 1
        return track.id

    def track(self, gray):
        """Move every box by the median optical-flow displacement of its features."""
        if self.prev_gray is not None:
            for t in self.tracks:
                if t.pts is None or len(t.pts) < 4:
                    t.misses += 1
                    continue
                new, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, t.pts, None, **self.LK)
                good = st.ravel() == 1
                if good.sum() < 4:
                    t.pts = None
                    t.misses += 1
                    continue
                d = (new[good] - t.pts[good]).reshape(-1, 2)
                dx, dy = np.median(d, axis=0)
                t.box[0] += dx
                t.box[1] += dy
                t.pts = new[good].reshape(-1, 1, 2)
        self.prev_gray = gray
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses or t.excluded]

    def update(self, gray, detections: list, smoothing: float):
        """Match fresh detections to tracks by IoU; smooth matched boxes; spawn new tracks."""
        unmatched = list(detections)
        for t in self.tracks:
            best, best_iou = None, 0.3
            for d in unmatched:
                if d.kind != t.kind:
                    continue
                v = iou(t.box, d.box)
                if v > best_iou:
                    best, best_iou = d, v
            if best is None:
                t.misses += 1
                continue
            unmatched.remove(best)
            t.box = smoothing * t.box + (1 - smoothing) * np.array(best.box, dtype=float)
            t.pts = self._seed(gray, t.box)
            t.misses, t.hits = 0, t.hits + 1
        for d in unmatched:
            box = np.array(d.box, dtype=float)
            self.tracks.append(Track(self.next_id, d.kind, box, self._seed(gray, box)))
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses or t.excluded]

    def boxes(self):
        return [(t.id, t.kind, t.box, t.excluded) for t in self.tracks]

    def toggle_exclusion(self, track_id: int) -> bool:
        for track in self.tracks:
            if track.id == track_id:
                track.excluded = not track.excluded
                return True
        return False
