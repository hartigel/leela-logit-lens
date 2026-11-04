#!/bin/bash
# Activation patching on both puzzle sets (Figure 5a, Figure 23a).
# Patches residual-stream activations square by square at every layer with the
# corresponding activation from the corruption, then measures the log-odds
# reduction on the correct first move.
#
# Reads:  {forgotten,solved}_puzzles_with_corruptions.pkl (make_puzzle_sets.sh)
# Writes: results/act_patching/{forgotten,solved}/residual_stream_results.pt
#
# Anything after the script name is forwarded to scripts/run_patching.py.

set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8

for set in forgotten solved; do
    python scripts/run_patching.py \
        --input "${set}_puzzles_with_corruptions.pkl" \
        --output_dir "results/act_patching/$set" \
        "$@"
done
