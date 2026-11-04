#!/bin/bash
# Solve rates of every logit-lens layer on the puzzle set (Figures 3 and 4).
# Writes: results/puzzle_results.csv

set -e

# Create results directory if it doesn't exist
mkdir -p results

python scripts/evaluate_puzzles.py \
    --input_csv "data/puzzles.csv" \
    --output_csv "results/puzzle_results.csv" \
    --model_path "lc0-original.onnx" \
    --batch_size 16 \
    --get_puzzle_solved \
    "$@"
