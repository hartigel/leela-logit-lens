"""
Zero ablation experiment on forgotten and solved puzzles.

Replicates the Jenner et al. approach exactly:
1. For each puzzle, ablate the attention entry from 1st move target (query) to 3rd move target (key)
2. Also ablate ALL OTHER entries as a baseline
3. Plot percentiles of the effect distribution (not sorted by attention)

Usage (the paper's runs: deployment model on real game history):
    python scripts/run_head_ablation.py
    python scripts/run_head_ablation.py --puzzles solved_puzzles_without_corruptions.pkl \
        --output_dir results/head_ablation/solved --heads L12H12

    # For testing with fewer puzzles:
    python scripts/run_head_ablation.py --n_puzzles 100
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from leela_interp import Lc0sight, LeelaBoard


# Heads to analyze: L12H12 from Jenner et al., the other four from Cruz et al. (2025)
HEADS = [
    (12, 12),  # L12H12 - most important for mate in two
    (12, 17),  # L12H17
    (13, 3),   # L13H3
    (11, 13),  # L11H13
    (11, 10),  # L11H10
]


def load_puzzles(path):
    """Load a puzzle set (Jenner-schema DataFrame)."""
    with open(path, "rb") as f:
        puzzles = pickle.load(f)
    return puzzles


def make_board(puzzle, pgn_by_id):
    """Puzzle position with the real game history: game PGN + setup move Moves[0]."""
    board = LeelaBoard.from_pgn(pgn_by_id[puzzle["PuzzleId"]])
    board.push_uci(puzzle["Moves"].split(" ")[0])
    return board


def get_move_targets(puzzles, boards):
    """Extract first and third move target squares.

    puzzles: DataFrame with 'principal_variation' column.
    """
    first_target_indices = []
    third_target_indices = []

    for (_, puzzle), board in zip(puzzles.iterrows(), boards):
        pv = puzzle['principal_variation']
        if len(pv) < 3:
            first_target_indices.append(-1)
            third_target_indices.append(-1)
            continue

        first_target = pv[0][2:4]  # First player move target
        third_target = pv[2][2:4]  # Third player move target

        first_target_indices.append(board.sq2idx(first_target))
        third_target_indices.append(board.sq2idx(third_target))

    return torch.tensor(first_target_indices), torch.tensor(third_target_indices)


def compute_log_odds(probs):
    """Compute log odds from probabilities."""
    probs = probs.clamp(1e-7, 1 - 1e-7)
    return torch.log(probs / (1 - probs))


def third_to_first_vs_other_ablations(model, puzzles, boards, layer, head,
                                       first_target_indices, third_target_indices,
                                       batch_size=64, device="cuda"):
    """
    Replicate Jenner et al.'s ablation experiment exactly.

    For each puzzle:
    1. Ablate attention[first_target, third_target] -> measure effect
    2. Ablate ALL OTHER attention entries -> measure effect

    Returns:
        third_to_first_effects: log odds reduction from ablating 3rd->1st entry (positive = hurts)
        other_effects: log odds reduction from ablating all other entries (positive = hurts)
    """
    # Get the correct move indices for each puzzle
    correct_move_indices = []
    for (_, puzzle), board in zip(puzzles.iterrows(), boards):
        # batch_uci2idx, not uci2idx: Lc0's policy encodes a knight promotion as
        # the plain move (g2f1n -> g2f1), which only the batch version handles.
        move_idx = board.batch_uci2idx([puzzle['winning_move']])[0]
        correct_move_indices.append(move_idx)
    correct_move_indices = torch.tensor(correct_move_indices, device=device)

    third_to_first_effects = torch.zeros(len(boards), device=device)
    other_effects = torch.zeros(len(boards), device=device)

    for i in tqdm(range(0, len(boards), batch_size), desc=f"L{layer}H{head} ablation"):
        batch_boards = boards[i:i+batch_size]
        batch_size_actual = len(batch_boards)
        batch_first = first_target_indices[i:i+batch_size]
        batch_third = third_target_indices[i:i+batch_size]
        batch_correct_moves = correct_move_indices[i:i+batch_size]

        # Cache legal move mask
        legal_move_mask = model._get_legal_move_mask(batch_boards)

        # Clean run (no ablation)
        with model.trace(batch_boards):
            clean_logits = model.output[0].save()

        clean_logits = clean_logits.value
        clean_probs = model.logits_to_probs(batch_boards, clean_logits, legal_move_mask=legal_move_mask)
        clean_correct_probs = clean_probs[torch.arange(batch_size_actual), batch_correct_moves]
        clean_log_odds = compute_log_odds(clean_correct_probs)

        # Ablation 1: Zero the 3rd->1st target entry
        with model.trace(batch_boards):
            attn_scores = model.attention_scores(layer).output
            for j in range(batch_size_actual):
                attn_scores[j, head, batch_first[j], batch_third[j]] = 0
            ablated_logits_1 = model.output[0].save()

        ablated_logits_1 = ablated_logits_1.value
        ablated_probs_1 = model.logits_to_probs(batch_boards, ablated_logits_1, legal_move_mask=legal_move_mask)
        ablated_correct_probs_1 = ablated_probs_1[torch.arange(batch_size_actual), batch_correct_moves]
        ablated_log_odds_1 = compute_log_odds(ablated_correct_probs_1)

        # Effect = clean - ablated (positive = ablation reduced log odds = hurts)
        third_to_first_effects[i:i+batch_size_actual] = clean_log_odds - ablated_log_odds_1

        # Ablation 2: Zero ALL OTHER entries (everything except 3rd->1st)
        with model.trace(batch_boards):
            attn_scores = model.attention_scores(layer).output
            for j in range(batch_size_actual):
                # Create mask for all entries except [first, third]
                mask = torch.ones(64, 64, dtype=torch.bool, device=device)
                mask[batch_first[j], batch_third[j]] = False
                attn_scores[j, head][mask] = 0
            ablated_logits_2 = model.output[0].save()

        ablated_logits_2 = ablated_logits_2.value
        ablated_probs_2 = model.logits_to_probs(batch_boards, ablated_logits_2, legal_move_mask=legal_move_mask)
        ablated_correct_probs_2 = ablated_probs_2[torch.arange(batch_size_actual), batch_correct_moves]
        ablated_log_odds_2 = compute_log_odds(ablated_correct_probs_2)

        other_effects[i:i+batch_size_actual] = clean_log_odds - ablated_log_odds_2

    return third_to_first_effects, other_effects


def percentile_errors(data, percentiles, confidence=0.95):
    """Compute confidence intervals for percentiles using binomial distribution."""
    from scipy.stats import binom

    n = len(data)
    data_sorted = np.sort(data)
    bounds = np.zeros((len(percentiles), 2))

    for i, p in enumerate(percentiles):
        alpha = (1 - confidence) / 2
        lower_bound_index = int(binom.ppf(alpha, n, p / 100))
        upper_bound_index = int(binom.ppf(1 - alpha, n, p / 100))

        lower_bound_index = max(0, min(lower_bound_index, n - 1))
        upper_bound_index = max(0, min(upper_bound_index, n - 1))

        bounds[i, 0] = data_sorted[lower_bound_index]
        bounds[i, 1] = data_sorted[upper_bound_index]

    return bounds


def plot_percentiles_jenner_style(third_to_first, other, output_path, title="",
                                   resolution=1000, zoom_start=94):
    """
    Replicate the exact Jenner et al. percentile plot style.

    X-axis: percentile of the effect distribution
    Y-axis: log odds reduction at that percentile
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3), width_ratios=[1, 0.7])

    xs = np.linspace(0, 100, resolution + 1)

    colors = {
        r"3rd$\to$1st target": "#00b894",
        "Other": "#495057",
    }

    data = {
        r"3rd$\to$1st target": third_to_first,
        "Other": other,
    }

    # Main plot (full range)
    for name, series in data.items():
        percentiles = np.percentile(series, xs)
        errors = percentile_errors(series, xs)
        ax1.plot(xs, percentiles, label=name, color=colors[name], linewidth=1.5)
        ax1.fill_between(xs, errors[:, 0], errors[:, 1], color=colors[name], alpha=0.3, linewidth=0)

    ax1.legend()
    ax1.set_xlabel("Percentile")
    ax1.set_ylabel("Log odds reduction")
    ax1.set_title(title)
    ax1.set_xlim(-1, 101)
    ax1.set_ylim(bottom=-1)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.axhline(y=0, color='gray', linestyle='-', alpha=0.3)

    # Zoomed plot (high percentiles)
    zoom_xs = np.linspace(zoom_start - 0.5, 100, resolution + 1)
    for name, series in data.items():
        percentiles = np.percentile(series, zoom_xs)
        errors = percentile_errors(series, zoom_xs)
        ax2.plot(zoom_xs, percentiles, label=name, color=colors[name], linewidth=1.5)
        ax2.fill_between(zoom_xs, errors[:, 0], errors[:, 1], color=colors[name], alpha=0.3, linewidth=0)

    ax2.set_xlabel("Percentile")
    ax2.set_title("Zoomed in")
    ax2.set_xlim(zoom_start - 0.5, 100.5)
    ax2.set_ylim(ax1.get_ylim())
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {output_path}")


def main(args):
    base_dir = Path(args.base_dir)

    # Load model
    model_path = base_dir / args.model_path
    print(f"Loading model {model_path}...")
    model = Lc0sight(str(model_path), device=args.device)

    # Load puzzles (Jenner-schema DataFrame)
    puzzles_path = Path(args.puzzles) if args.puzzles else base_dir / "forgotten_puzzles_without_corruptions.pkl"
    print(f"Loading puzzles from {puzzles_path}...")
    puzzles = load_puzzles(puzzles_path)
    print(f"Loaded {len(puzzles)} puzzles")
    pgn_by_id = pd.read_csv(base_dir / args.pgn_csv, usecols=["PuzzleId", "PGN"]).set_index("PuzzleId")["PGN"]

    if args.n_puzzles:
        puzzles = puzzles.iloc[:args.n_puzzles].copy()
        print(f"Using first {len(puzzles)} puzzles")

    # Filter for puzzles with at least 3 moves in PV
    puzzles = puzzles[puzzles["principal_variation"].apply(len) >= 3].reset_index(drop=True)
    print(f"After filtering for PV length >= 3: {len(puzzles)} puzzles")

    print("Creating boards...")
    boards = [make_board(p, pgn_by_id) for _, p in tqdm(puzzles.iterrows(), total=len(puzzles), desc="Creating boards")]

    # Get move targets
    print("Getting move targets...")
    first_target_indices, third_target_indices = get_move_targets(puzzles, boards)

    # Filter out invalid puzzles (e.g. PV extraction failed)
    valid_mask = (first_target_indices >= 0) & (third_target_indices >= 0)
    valid_indices = torch.where(valid_mask)[0].tolist()
    puzzles = puzzles.iloc[valid_indices].reset_index(drop=True)
    boards = [boards[i] for i in valid_indices]
    first_target_indices = first_target_indices[valid_indices]
    third_target_indices = third_target_indices[valid_indices]
    print(f"After filtering invalid puzzles: {len(puzzles)} puzzles")

    # Results go under `<output_dir>/L{layer}H{head}/` so the layout matches
    # Jenner's (see leela-interp: `results/L{layer}H{head}/`).
    base_results_dir = Path(args.output_dir) if args.output_dir else base_dir / "results" / "head_ablation" / "forgotten"
    base_results_dir.mkdir(parents=True, exist_ok=True)
    (base_results_dir / "puzzle_ids.txt").write_text("\n".join(puzzles["PuzzleId"]))

    heads = [(l, h) for l, h in HEADS if not args.heads or f"L{l}H{h}" in args.heads]
    for layer, head in heads:
        key = f"L{layer}H{head}"
        head_dir = base_results_dir / key
        head_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Running ablation for {key}")
        print('='*60)

        third_to_first, other = third_to_first_vs_other_ablations(
            model, puzzles, boards, layer, head,
            first_target_indices, third_target_indices,
            batch_size=args.batch_size, device=args.device
        )

        # Save per-head as two separate tensors — matches leela-interp layout
        torch.save(third_to_first.cpu(), head_dir / "third_to_first_ablation.pt")
        torch.save(other.cpu(), head_dir / "other_ablation.pt")

        # Print summary stats
        print(f"\n{key} Summary:")
        print(f"  3rd→1st effect: mean={third_to_first.mean():.4f}, median={third_to_first.median():.4f}")
        print(f"  Other effect: mean={other.mean():.4f}, median={other.median():.4f}")

        # Print percentiles
        for p in [50, 90, 95, 99]:
            val_3to1 = np.percentile(third_to_first.cpu().numpy(), p)
            val_other = np.percentile(other.cpu().numpy(), p)
            print(f"  {p}th percentile: 3rd→1st={val_3to1:.2f}, Other={val_other:.2f}")

        # Create individual plot for this head
        plot_percentiles_jenner_style(
            third_to_first.cpu().numpy(),
            other.cpu().numpy(),
            head_dir / f"{key}_ablation.png",
            title=f"{key} Attention Ablation"
        )

    print(f"\nSaved all per-head results under {base_results_dir}")

    # Create combined plot comparing all heads (3rd->1st only)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(heads)))
    xs = np.linspace(0, 100, 1001)

    for (layer, head), color in zip(heads, colors):
        key = f"L{layer}H{head}"
        data = torch.load(base_results_dir / key / "third_to_first_ablation.pt",
                          map_location="cpu", weights_only=False).numpy()
        percentiles = np.percentile(data, xs)
        ax.plot(xs, percentiles, label=key, color=color, linewidth=2)

    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Percentile', fontsize=12)
    ax.set_ylabel('Log odds reduction', fontsize=12)
    ax.set_title('3rd→1st Target Ablation Effect (All Heads)', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 100)

    plt.tight_layout()
    plt.savefig(base_results_dir / "all_heads_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved combined plot to {base_results_dir / 'all_heads_comparison.png'}")

    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--base_dir", default=".", type=str)
    parser.add_argument("--n_puzzles", default=0, type=int)
    parser.add_argument("--puzzles", default=None, type=str,
                        help="Puzzle set (default: <base_dir>/forgotten_puzzles_without_corruptions.pkl)")
    parser.add_argument("--model_path", default="lc0-original.onnx", type=str, help="Relative to base_dir")
    parser.add_argument("--pgn_csv", default="data/puzzle_histories.csv", type=str,
                        help="PuzzleId/PGN table from scripts/fetch_puzzle_pgns.py, relative to base_dir")
    parser.add_argument("--output_dir", default=None, type=str,
                        help="Default: <base_dir>/results/head_ablation/forgotten")
    parser.add_argument("--heads", nargs="*", default=None, help="Subset of heads, e.g. L12H12 (default: all)")
    args = parser.parse_args()
    main(args)
