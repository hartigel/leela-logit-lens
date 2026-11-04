#!/bin/bash
# Both search experiments on the forgotten and solved puzzle sets (Section 3.4,
# Figure 7, Appendix P):
#   training target  Leela's engine runs the self-play search of the run that
#                    generated the training data (Table 39) from each puzzle
#                    position; its root visit counts are the training target (Table 40)
#   deployment       the engine with its default settings at 1 to 2,048 nodes, with
#                    the final-layer and the penultimate-layer network (Table 41)
#   prior check      only an implementation check, not a result: the engine's
#                    prior at one node, compared with our own implementation of the
#                    policy in notebooks/paper_numbers.ipynb, to confirm that the
#                    engine uses the policy we analyze
#
# The final-layer network, lc0-original.pb (lc0-original.onnx in lc0's own weights
# format), runs on lc0's CUDA backend.
# The penultimate-layer network, lc0-penultimate-policy.pb, is built from
# lc0-original.onnx on the first run and runs on the ONNX backend.
#
# Needs lc0 from install_lc0.sh.
# Writes: results/search/{training_target,deployment,prior_check}.pkl
#
# Anything after the script name is forwarded to both python scripts, so only
# options both accept, e.g. --workers or --n_puzzles.

set -e
export LD_LIBRARY_PATH="$PWD/onnxruntime-linux-x64-gpu-1.22.0/lib:$LD_LIBRARY_PATH"
mkdir -p results/search

python scripts/search_training_target.py \
    --lc0_binary "lc0-src/build/release/lc0" \
    "$@"

python scripts/search_deployment.py \
    --lc0_binary "lc0-src/build/release/lc0" \
    --prior_check \
    "$@"
