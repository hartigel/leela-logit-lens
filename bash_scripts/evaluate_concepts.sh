#!/bin/bash
# Computes Stockfish concept deltas on 10,000 CCRL positions (Figures 6 and 24-30).
# Produces:
#   results/concept_deltas.pkl       layer-wise weighted deltas
#                                    (notebooks/concept_preferences_all.ipynb)
#   results/concept_deltas_raw.pkl   raw per-move per-concept deltas
#                                    (input for run_steering.sh)
#
# Stockfish 8 binary path differs by platform — override via STOCKFISH_PATH.
# Anything after the script name is forwarded to scripts/evaluate_concepts.py.

set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p results

DEFAULT_STOCKFISH=stockfish-8-linux/src/stockfish
[ "$(uname)" = Darwin ] && DEFAULT_STOCKFISH=stockfish-8-mac/src/stockfish
STOCKFISH_PATH=${STOCKFISH_PATH:-$DEFAULT_STOCKFISH}

python scripts/evaluate_concepts.py \
    --pgn_dir "data/cclr/train" \
    --model_path "lc0-original.onnx" \
    --stockfish_path "$STOCKFISH_PATH" \
    --total_samples 10000 \
    --max_workers 16 \
    --seed 42 \
    "$@"
