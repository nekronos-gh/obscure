#!/bin/bash

set -e
set -o pipefail

cd "$(dirname "$0")"

# Configuration
VIDEO="inputs/train/MOT17-13-SDP/MOT17-13.mp4"
PROMPT="car."
OUTPUT="outputs/benchmarks/MOT17-13-car/performance"

BOX_THRESHOLD=0.35
TEXT_THRESHOLD=0.25

METHODS=(reuse interpolation kcf csrt)
STRIDES=(5 10 20)

mkdir -p "$OUTPUT"

TOTAL_RUNS=12
RUN=0


# Temporal methods
for method in "${METHODS[@]}"
do
    for stride in "${STRIDES[@]}"
    do
        RUN=$((RUN + 1))

        echo ""
        echo "=================================================="
        echo "Benchmark $RUN/$TOTAL_RUNS | Method: $method | Stride: $stride"
        echo "=================================================="

        python -u detect.py \
            --video "$VIDEO" \
            --prompt "$PROMPT" \
            --box-threshold "$BOX_THRESHOLD" \
            --text-threshold "$TEXT_THRESHOLD" \
            --frame-stride "$stride" \
            --temporal-method "$method" \
            --output-dir "$OUTPUT/${method}${stride}" \
            2>&1 | tee "$OUTPUT/${method}${stride}.log"
    done
done

echo ""
echo "=================================================="
echo "Performance benchmark completed!"
echo "Results saved in: $OUTPUT"
echo "=================================================="
