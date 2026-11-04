#!/bin/bash
# Attention-head ablation on both puzzle sets (Figures 5b, 22 and 23b).
# Zeroes the attention entry in which the first move's target square (query)
# attends to the third move's target square (key), and as a control all other
# entries, then measures the drop in the correct first move's log-odds.
#
# Main experiment: L12H12, the look-ahead head of Jenner et al. (2024), on both sets.
# Figure 22: the four further look-ahead heads of Cruz et al. (2025), L12H17,
# L13H3, L11H13 and L11H10, on the forgotten set.
#
# Reads:  {forgotten,solved}_puzzles_without_corruptions.pkl (make_puzzle_sets.sh)
# Writes: results/head_ablation/forgotten/L{layer}H{head}/{third_to_first,other}_ablation.pt
#         results/head_ablation/solved/L12H12/{third_to_first,other}_ablation.pt
#
# Anything after the script name is forwarded to scripts/run_head_ablation.py.

set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Main experiment: L12H12, the look-ahead head of Jenner et al. (2024), on both sets
for set in forgotten solved; do
    python scripts/run_head_ablation.py \
        --puzzles "${set}_puzzles_without_corruptions.pkl" \
        --output_dir "results/head_ablation/$set" \
        --heads L12H12 \
        "$@"
done

# Figure 22: the four further look-ahead heads of Cruz et al. (2025) on the forgotten set
python scripts/run_head_ablation.py \
    --puzzles forgotten_puzzles_without_corruptions.pkl \
    --output_dir results/head_ablation/forgotten \
    --heads L12H17 L13H3 L11H13 L11H10 \
    "$@"
