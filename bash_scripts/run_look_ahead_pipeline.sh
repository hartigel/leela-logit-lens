#!/bin/bash
# End-to-end look-ahead pipeline: the forgotten and solved puzzle sets + all three
# mechanistic experiments (activation patching, head ablation, probing).
#
# Run individual stages instead if you want to skip the dataset construction
# (which takes the longest).

set -e

bash bash_scripts/make_puzzle_sets.sh
bash bash_scripts/run_patching.sh
bash bash_scripts/run_head_ablation.sh
bash bash_scripts/run_probing.sh
