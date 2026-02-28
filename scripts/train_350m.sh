#!/bin/bash
# Train 350M PMA model on Mac Studio
# Requires: data/corpus.jsonl (run data/prepare_data.py first)

set -e

cd "$(dirname "$0")/.."

echo "=== PMA 350M Training ==="
echo "Config: 350M params, ~24 layers (16 SSM + 8 PMA)"
echo ""

python training/train.py \
    --config 350m \
    --data data/corpus.jsonl \
    --output-dir results/pma_350m \
    "$@"
