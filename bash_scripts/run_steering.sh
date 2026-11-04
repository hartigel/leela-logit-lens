#!/bin/bash
# Concept steering sweep (Figures 6 and 31-37): all concepts (--concepts all) + 50
# random direction baselines × 16 layers × 12 strengths -> one pickle per condition
# in results/steering/, combined into results/steering/sweep.pkl.gz at the end.
#
# Reads results/concept_deltas_raw.pkl (output of evaluate_concepts.sh).
# The full sweep takes about two GPU-days; split across multiple workers
# with --num_workers / --worker_id to parallelize, then rerun once without them
# to write the combined file.
#
# Anything after the script name is forwarded to scripts/concept_steering.py.

set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p results/steering

python scripts/concept_steering.py \
    --concept_deltas results/concept_deltas_raw.pkl \
    --puzzles_csv data/puzzles.csv \
    --output_dir results/steering \
    --concepts all \
    --random_vectors 50 \
    --seed 42 \
    "$@"
