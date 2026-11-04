#!/bin/bash
# Builds the forgotten and solved puzzle sets on real game history, then adds
# the corruptions for the look-ahead experiments.
#
# Steps:
#   1. Pool unfiltered_puzzles.pkl: the first million puzzles of the Lichess
#      puzzle CSV without mate-in-1, scored by the sparring model LD2.onnx.
#      The paper's pool, that of Jenner et al. (2024), is in the Figshare
#      deposit; a current CSV gives a different pool.
#   2. Game histories of the candidates, the pool puzzles that pass the
#      sparring-model filters (hard, forcing, PV longer than 2), from the Lichess API.
#      Output: data/puzzle_histories.csv
#   3. Both sets from the candidates, with lc0-original.onnx on real game history.
#      Output: {forgotten,solved}_puzzles_without_corruptions.pkl
#   4. Corruptions for both sets. A corruption must hurt the correct move: for the
#      forgotten set a log-odds drop of at least 1.0, for the solved set a
#      probability below 0.1 (Jenner et al.).
#      Output: {forgotten,solved}_puzzles_with_corruptions.pkl
#
# Steps 1 and 2 are skipped if their output exists. Anything after the script
# name is forwarded to the python scripts of steps 1, 3 and 4.

set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# 1: candidate pool (skipped if present, e.g. from the Figshare deposit)
if [ ! -f unfiltered_puzzles.pkl ]; then
    python scripts/make_puzzle_sets.py --generate "$@"
fi

# 2: game histories (skipped if present, e.g. from the Figshare deposit)
if [ ! -f data/puzzle_histories.csv ]; then
    python scripts/fetch_puzzle_pgns.py
fi

# 3: both sets on real game history
python scripts/make_puzzle_sets.py "$@"

# 4: corruptions for both sets
python scripts/make_corruptions.py \
    --input forgotten_puzzles_without_corruptions.pkl \
    --output forgotten_puzzles_with_corruptions.pkl \
    "$@"

python scripts/make_corruptions.py \
    --input solved_puzzles_without_corruptions.pkl \
    --output solved_puzzles_with_corruptions.pkl \
    --criterion prob \
    "$@"
