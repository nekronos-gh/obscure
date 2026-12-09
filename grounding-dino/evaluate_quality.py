#!/usr/bin/env python3
"""Evaluate OBSCURE car detections against MOT annotations (not official MOT metrics)."""
import argparse
import configparser
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = [
    (
        f'{method}{stride}',
        method.capitalize() if method not in ('kcf', 'csrt') else method.upper(),
        stride
    )
    for method in ('reuse', 'interpolation', 'kcf', 'csrt')
    for stride in (5, 10, 20)
]


def clip_box(box, width, height):
    x1, y1, x2, y2 = map(float, box)
    if not all(map(math.isfinite, (x1, y1, x2, y2))):
        raise ValueError(f'Non-finite box: {box}')
    return (max(0, min(width, x1)), max(0, min(height, y1)),
            max(0, min(width, x2)), max(0, min(height, y2)))


def area(box):
    return max(0, box[2]-box[0]) * max(0, box[3]-box[1])


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


def load_gt(path, class_id, origin, n, width, height):
    gt = defaultdict(list)
    with path.open(newline='') as f:
        for row in csv.reader(f):
            if not row:
                continue
            if int(row[7]) != class_id:
                continue
            # MOT frame IDs start at 1. Keep class 3 even when mark == 0.
            fid = int(row[0])-1
            if not 0 <= fid < n:
                raise ValueError(f'GT frame outside sequence: {row[0]}')
            x, y, w, h = map(float, row[2:6])
            box = clip_box((x-origin, y-origin, x-origin+w, y-origin+h), width, height)
            if area(box) > 0:
                gt[fid].append(box)
    return gt


def load_predictions(path, n, width, height, stride):
    with path.open() as f:
        data = json.load(f)
    if data['bbox_format'] != 'xyxy' or data['coordinate_space'] != 'pixels':
        raise ValueError(f'Unexpected bounding box format: {path}')
    if (data['width'], data['height'], data['frame_count'], data['frame_stride']) != (width, height, n, stride):
        raise ValueError(f'Unexpected video dimensions, frame count or stride: {path}')
    if data['prompt'].strip().lower().rstrip('.') != 'car':
        raise ValueError(f'Expected car prompt: {path}')
    pred = {}
    for frame in data['frames']:
        fid = frame['frame_id']
        if fid in pred:
            raise ValueError(f'Duplicate frame ID {fid}: {path}')
        # Single-target experiment: all emitted regions count as predictions.
        pred[fid] = [clip_box(r['bbox'], width, height) for r in frame['regions']]
    if set(pred) != set(range(n)):
        raise ValueError(f'Missing or unexpected frame IDs: {path}')
    return pred


def match_boxes(pred, gt, threshold):
    """Maximum-cardinality one-to-one matching, preferring higher IoU locally."""
    edges = []
    for p in pred:
        candidates = [(iou(p, g), j) for j, g in enumerate(gt)]
        edges.append(sorted((c for c in candidates if c[0] >= threshold), reverse=True))
    owners = {}  # ground-truth index -> (prediction index, IoU)

    def augment(i, seen):
        for score, j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or augment(owners[j][0], seen):
                owners[j] = (i, score)
                return True
        return False

    for i in sorted(range(len(pred)), key=lambda k: edges[k][0][0] if edges[k] else 0, reverse=True):
        augment(i, set())
    return [score for _, score in owners.values()]


def ratio(a, b):
    return a / b if b else 0.0


def evaluate(pred, gt, n, threshold):
    tp = fp = fn = 0
    iou_sum = 0.0
    for fid in range(n):
        p, g = pred[fid], gt.get(fid, [])
        matches = match_boxes(p, g, threshold)
        tp += len(matches)
        fp += len(p)-len(matches)
        fn += len(g)-len(matches)
        iou_sum += sum(matches)
    precision, recall = ratio(tp, tp+fp), ratio(tp, tp+fn)
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=ratio(2*precision*recall, precision+recall),
                mean_iou=ratio(iou_sum, tp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sequence = ROOT / 'inputs/train/MOT17-13-SDP'
    parser.add_argument('--gt', type=Path, default=sequence/'gt/gt.txt')
    parser.add_argument('--seqinfo', type=Path, default=sequence/'seqinfo.ini')
    parser.add_argument('--pred-dir', type=Path, default=ROOT/'outputs/benchmarks/MOT17-13-car/performance')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/benchmarks/MOT17-13-car/quality')
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--gt-origin', type=int, choices=(0, 1), default=1, help='MOT pixel coordinate origin')
    parser.add_argument('--allow-partial', action='store_true', help='Evaluate only completed runs')
    args = parser.parse_args()
    if not 0 < args.iou_threshold <= 1:
        parser.error('IoU threshold must be in (0, 1]')
    config = configparser.ConfigParser()
    with args.seqinfo.open() as f:
        config.read_file(f)
    seq = config['Sequence']
    n, width, height = (seq.getint(k) for k in ('seqLength', 'imWidth', 'imHeight'))
    gt = load_gt(args.gt, 3, args.gt_origin, n, width, height)
    gt_count = sum(map(len, gt.values()))
    if not gt_count:
        parser.error('No valid car annotations found')
    missing = [key for key, _, _ in RUNS if not (args.pred_dir/key/'redaction.json').is_file()]
    if missing and not args.allow_partial:
        parser.error('Missing results: ' + ', '.join(missing) + ' (use --allow-partial if intended)')
    print(f'Frames: {n} | Car GT boxes: {gt_count} | IoU threshold: {args.iou_threshold}')
    if missing:
        print('WARNING: missing runs: ' + ', '.join(missing))
    print('WARNING: MOT car annotations may be incomplete; precision and recall are relative to available annotations.')
    rows = []
    for key, method, stride in RUNS:
        if key in missing:
            continue
        pred = load_predictions(args.pred_dir/key/'redaction.json', n, width, height, stride)
        metrics = evaluate(pred, gt, n, args.iou_threshold)
        rows.append(dict(method=method, stride=stride, iou_threshold=args.iou_threshold, **metrics))
    if not rows:
        parser.error('No completed runs found')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f'{args.iou_threshold:g}'
    csv_path = args.output_dir/f'quality_iou{suffix}.csv'
    latex_path = args.output_dir/f'quality_iou{suffix}.tex'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{"Method":<16} {"Stride":>6} {"TP":>6} {"FP":>6} {"FN":>6} {"Precision":>10} {"Recall":>8} {"F1":>8} {"Mean IoU":>9}')
    with latex_path.open('w') as f:
        for r in rows:
            print(f'{r["method"]:<16} {r["stride"]:6d} {r["tp"]:6d} {r["fp"]:6d} {r["fn"]:6d} {r["precision"]:10.4f} {r["recall"]:8.4f} {r["f1"]:8.4f} {r["mean_iou"]:9.4f}')
            f.write(' & '.join([r['method'], str(r['stride'])] + [f'{r[k]:.4f}' for k in ('precision', 'recall', 'f1', 'mean_iou')]) + r' \\' + '\n')
    print(f'CSV: {csv_path}\nLaTeX rows: {latex_path}')


if __name__ == '__main__':
    main()
