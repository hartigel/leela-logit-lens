#!/bin/bash
# Bilinear probing for the third-move target square on both puzzle sets
# (Figure 5c, Figure 23c). Trains a probe at each layer (5 random seeds), once on
# the trained model and once on a randomly initialized model
# (lc0-random-history.onnx) as a baseline.
#
# Reads:  {forgotten,solved}_puzzles_without_corruptions.pkl (make_puzzle_sets.sh)
# Writes: results/probing/{forgotten,solved}/{0..4}/{main,random_model}.pkl
#
# Anything after the script name is forwarded to scripts/probe_third_move.py.

set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Probes on the trained network (--main) and, as a baseline, on a randomly
# initialized network (--random_model)
for set in forgotten solved; do
    python scripts/probe_third_move.py \
        --input_pkl "${set}_puzzles_without_corruptions.pkl" \
        --split_name "$set" \
        --main \
        --random_model \
        "$@"
done
