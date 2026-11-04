"""
Residual-stream activation patching on forgotten and solved puzzles.

Replicates Jenner et al.'s global patching (Figure 3): for every (layer, square)
location (15 x 64), the clean run gets the corrupted run's residual-stream
activation, and the effect is measured on the log-odds of the CORRECT puzzle
move at the final output (not the model's top-1, since the model doesn't solve
forgotten puzzles).

Usage (the paper's runs: deployment model on real game history):
    python scripts/run_patching.py
    python scripts/run_patching.py --input solved_puzzles_with_corruptions.pkl \
        --output_dir results/act_patching/solved

    Add --shard_index i --num_shards n to split a run over n jobs, then merge the
    outputs with scripts/merge_shards.py.

Use the encoding the corruptions were selected with (see
leela_logit_lens.tools.board_encoding and make_corruptions.py).
"""

import argparse
import pickle
from pathlib import Path

import pandas as pd
import torch
from leela_interp import Lc0sight
from leela_interp.tools import patching
from leela_logit_lens.tools.board_encoding import ENCODINGS, clean_board, corrupted_board


def make_correct_move_output_func(device):
    """Create an output function that measures log-odds of the correct puzzle move.

    Uses a closure to capture the device so tensors are created on the right device.
    Ignores `move_indices` (the model's top-1 move) and instead uses the
    correct move index stored on each board as `_correct_move_idx`.
    """
    def output_func(move_indices, model, boards, legal_move_mask=None):
        correct_indices = torch.tensor(
            [b._correct_move_idx for b in boards],
            device=device,
        ).unsqueeze(1)
        logits = model.output[0]
        probs = model.logits_to_probs(boards, logits, legal_move_mask=legal_move_mask)
        move_probs = probs.take_along_dim(correct_indices, dim=1).squeeze(dim=1)
        log_odds = torch.log(move_probs / (1 - move_probs))
        return log_odds
    return output_func


def main(args):
    torch.set_num_threads(args.num_threads)
    base_dir = Path(args.base_dir)

    # Load puzzles (Jenner-schema DataFrame with corrupted_fen column)
    print("Loading puzzles...")
    with open(base_dir / args.input, "rb") as f:
        puzzles = pickle.load(f)

    if args.n_puzzles > 0:
        puzzles = puzzles.iloc[:args.n_puzzles]
    if args.num_shards > 1:
        puzzles = puzzles.iloc[args.shard_index::args.num_shards]
    print(f"Using {len(puzzles)} puzzles")

    pgn_by_id = None
    if args.encoding == "history":
        pgn_by_id = pd.read_csv(base_dir / args.pgn_csv, usecols=["PuzzleId", "PGN"]).set_index("PuzzleId")["PGN"]

    # Load model
    print("Loading model...")
    model = Lc0sight(str(base_dir / args.model_path), device=args.device)

    # Construct boards and corrupted boards. All per-puzzle info needed for
    # downstream analysis (PV, FEN, corrupted_fen, winning_move) lives on the
    # DataFrame itself.
    print("Constructing boards...")
    boards = []
    corrupted_boards = []

    for _, puzzle in puzzles.iterrows():
        pgn = pgn_by_id[puzzle['PuzzleId']] if pgn_by_id is not None else None
        board = clean_board(puzzle, args.encoding, pgn)
        board._correct_move_idx = board.batch_uci2idx([puzzle['winning_move']])[0]
        boards.append(board)
        corrupted_boards.append(corrupted_board(board, puzzle['corrupted_fen'], args.encoding))

    save_dir = Path(args.output_dir) if args.output_dir else base_dir / "results" / "act_patching" / "forgotten"
    save_dir.mkdir(parents=True, exist_ok=True)
    # Sharded runs write <name>.shard{i}of{n}.pt; results are in the order of puzzle_ids.
    tag = f".shard{args.shard_index}of{args.num_shards}" if args.num_shards > 1 else ""
    (save_dir / f"puzzle_ids{tag}.txt").write_text("\n".join(puzzles["PuzzleId"]))

    output_func = make_correct_move_output_func(args.device)

    print("\nRunning residual stream activation patching...")
    print("  (15 layers × 64 squares = 960 interventions per puzzle)")
    effects = patching.residual_stream_activation_patch(
        model=model,
        boards=boards,
        corrupted_boards=corrupted_boards,
        output_func=output_func,
        batch_size=args.batch_size,
    )
    torch.save(effects, save_dir / f"residual_stream_results{tag}.pt")
    print(f"  Saved: {save_dir / f'residual_stream_results{tag}.pt'}")
    print(f"  Shape: {effects.shape}")  # (n_puzzles, 15, 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--base_dir", default=".", type=str)
    parser.add_argument("--n_puzzles", default=0, type=int)
    parser.add_argument("--num_threads", default=1, type=int)
    parser.add_argument("--input", default="forgotten_puzzles_with_corruptions.pkl",
                        help="Puzzle set with corrupted_fen (make_corruptions.py output)")
    parser.add_argument("--model_path", default="lc0-original.onnx", help="Relative to base_dir")
    parser.add_argument("--encoding", default="history", choices=ENCODINGS,
                        help="Use the encoding the corruptions were selected with")
    parser.add_argument("--pgn_csv", default="data/puzzle_histories.csv",
                        help="PuzzleId/PGN table from scripts/fetch_puzzle_pgns.py, relative to base_dir "
                             "(used by --encoding history)")
    parser.add_argument("--output_dir", default=None, help="Default: <base_dir>/results/act_patching/forgotten")
    parser.add_argument("--shard_index", default=0, type=int)
    parser.add_argument("--num_shards", default=1, type=int)
    args = parser.parse_args()
    main(args)
