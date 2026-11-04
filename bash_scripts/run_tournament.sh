#!/bin/bash
# The paper's two tournaments (Tables 2 and 3, and the tournament rows of Table 1):
# all logit-lens engines plus the Lc0 policy network as a fixed anchor, 200
# openings, games adjudicated by Stockfish (install_stockfish.sh). The anchor needs
# lc0 from install_lc0.sh.
#
# Writes: results/tournament_temperature_{0,1}.pgn
#
# Anything passed after the script name is forwarded to scripts/tournament.py.

set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$PWD/onnxruntime-linux-x64-gpu-1.22.0/lib:$LD_LIBRARY_PATH"
mkdir -p results

common=(
    --num_openings 200
    --model_path "lc0-original.onnx"
    --in_path "data/eco_openings.pgn"
    --seed 42
    --stockfish_binary "Stockfish/src/stockfish"
    --use_policy_net_anchor
    --lc0_binary "lc0-src/build/release/lc0"
    --lc0_weights "768x15x24h-t82-swa-7464000.pb"
)

# Argmax move selection (temperature 0): one game per side
python scripts/tournament.py "${common[@]}" --temperature 0 "$@"

# Temperature 1: five games per side
python scripts/tournament.py "${common[@]}" --temperature 1 --games_per_opening 5 "$@"
