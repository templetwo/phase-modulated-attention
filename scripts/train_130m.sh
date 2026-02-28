#!/bin/bash
# Train 130M PMA model on Mac Studio
# Requires: data/corpus.jsonl (run data/prepare_data.py first)

set -e

cd "$(dirname "$0")/.."

echo "=== PMA 130M Training ==="
echo "Config: 130M params, ~12 layers (8 SSM + 4 PMA)"
echo ""

python training/train.py \
    --config 130m \
    --data data/corpus.jsonl \
    --output-dir results/pma_130m \
    "$@"
