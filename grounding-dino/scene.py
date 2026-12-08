"""Lightweight adjacent-frame hard-cut detector (CPU, no extra dependencies)."""
import cv2


class SceneDetector:
    def __init__(self, threshold=0.25):
        if not 0 < threshold <= 1:
            raise ValueError('Scene threshold must be in (0, 1]')
        self.threshold = threshold
        self.previous = None

    def update(self, frame):
        # Small colour thumbnail preserves spatial changes at low cost.
        thumbnail = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        score = 0.0 if self.previous is None else float(cv2.absdiff(thumbnail, self.previous).mean()) / 255.0
        self.previous = thumbnail
        return score >= self.threshold, score
