#!/bin/bash

set -e
set -o pipefail

cd "$(dirname "$0")"

# Configuration
GT="inputs/train/MOT17-13-SDP/gt/gt.txt"
SEQINFO="inputs/train/MOT17-13-SDP/seqinfo.ini"

PRED="outputs/benchmarks/MOT17-13-car/performance"
OUTPUT="outputs/benchmarks/MOT17-13-car/quality"

IOU_THRESHOLD=0.50

mkdir -p "$OUTPUT"

echo "=================================================="
echo "QUALITY BENCHMARK"
echo "IoU threshold: $IOU_THRESHOLD"
echo "=================================================="

python -u evaluate_quality.py \
    --gt "$GT" \
    --seqinfo "$SEQINFO" \
    --pred-dir "$PRED" \
    --output-dir "$OUTPUT" \
    --iou-threshold "$IOU_THRESHOLD" \
    2>&1 | tee "$OUTPUT/quality.log"

echo ""
echo "=================================================="
echo "Quality benchmark completed!"
echo "Results saved in: $OUTPUT"
echo "=================================================="
