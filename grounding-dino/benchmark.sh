#!/bin/bash

set -e
set -o pipefail

VIDEO="videos/train.mp4"
PROMPT="train."
OUTPUT="outputs/benchmarks"

mkdir -p "$OUTPUT"

# Baseline
python detect.py \
    --video "$VIDEO" \
    --prompt "$PROMPT" \
    --frame-stride 1 \
    --output-dir "$OUTPUT/baseline" \
    2>&1 | tee "$OUTPUT/baseline.log"

# Temporal methods
for method in reuse interpolation kcf csrt
do
    for stride in 5 10
    do
        echo "Method: $method | Stride: $stride"

        python detect.py \
            --video "$VIDEO" \
            --prompt "$PROMPT" \
            --frame-stride "$stride" \
            --temporal-method "$method" \
            --output-dir "$OUTPUT/${method}${stride}" \
            2>&1 | tee "$OUTPUT/${method}${stride}.log"
    done
done
