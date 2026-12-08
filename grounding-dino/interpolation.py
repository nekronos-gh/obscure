"""Greedy same-label IoU association and linear box interpolation."""
import math


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union else 0.0


def match_regions(left, right, min_iou=0.1):
    candidates = []
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if a['label'] == b['label']:
                overlap = iou(a['bbox'], b['bbox'])
                if overlap >= min_iou:
                    candidates.append((overlap, i, j))
    matches = []
    used_left, used_right = set(), set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in used_left and j not in used_right:
            matches.append((i, j))
            used_left.add(i)
            used_right.add(j)
    return matches, set(range(len(left))) - used_left, set(range(len(right))) - used_right


def interpolate_regions(left, right, alpha, association):
    matches, unmatched_left, unmatched_right = association
    regions = []
    for i, j in matches:
        box = [(1-alpha)*a + alpha*b for a, b in zip(left[i]['bbox'], right[j]['bbox'])]
        box = [math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])]
        regions.append({'label': left[i]['label'], 'score': None, 'bbox': box, 'source': 'interpolated'})
    # Conservative fallback: keep unmatched boxes from both endpoints.
    for endpoint, indices in ((left, unmatched_left), (right, unmatched_right)):
        for i in sorted(indices):
            regions.append({**endpoint[i], 'score': None, 'source': 'unmatched_hold'})
    return regions
