"""Independent OpenCV visual tracker for each detected region."""
import cv2
import math


def create_tracker(method):
    if method not in ('kcf', 'csrt'):
        raise ValueError(f'Unsupported tracker: {method}')
    name = f'Tracker{method.upper()}_create'
    for namespace in (cv2, getattr(cv2, 'legacy', None)):
        factory = getattr(namespace, name, None)
        if factory is not None:
            return factory()
    raise RuntimeError(f'{method.upper()} unavailable; install opencv-contrib-python')


def initialize_trackers(frame, regions, method):
    trackers = []
    failed = False
    for region in regions:
        tracker = create_tracker(method)
        x1, y1, x2, y2 = region['bbox']
        try:
            result = tracker.init(frame, (x1, y1, x2-x1, y2-y1))
            if result is False:
                failed = True
            else:
                trackers.append((tracker, region['label']))
        except cv2.error:
            failed = True
    return trackers, failed


def update_trackers(frame, trackers):
    height, width = frame.shape[:2]
    regions = []
    for tracker, label in trackers:
        try:
            success, box = tracker.update(frame)
        except cv2.error:
            return [], False
        if not success or not all(math.isfinite(v) for v in box):
            return [], False
        x, y, w, h = box
        bbox = [max(0, math.floor(x)), max(0, math.floor(y)), min(width, math.ceil(x+w)), min(height, math.ceil(y+h))]
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            return [], False
        regions.append({'label': label, 'score': None, 'bbox': bbox})
    return regions, True
