"""
Generate corrupted board states for activation patching.

Adapted from Jenner et al.'s make_corruptions.py. A corruption is a single-piece
edit of the puzzle position.

Filters:
  1. Sparring model (LD2) log-odds decrease < 0.2 — corruption doesn't make the
     move obviously bad for a weak model
  2. Value doesn't improve (< -0.1) — corruption makes position worse, not better
  3. The corruption hurts the correct move:
       forgotten puzzles (--criterion log_odds): log-odds decrease >= 1.0, since
         the correct move already has a low probability at the final layer
       solved puzzles (--criterion prob): probability < 0.1 (Jenner et al.)
  4. Lowest JSD on sparring model — pick the most "subtle" corruption

Usage (the paper's runs: deployment model on real game history):
    python scripts/make_corruptions.py
    python scripts/make_corruptions.py --input solved_puzzles_without_corruptions.pkl \
        --output solved_puzzles_with_corruptions.pkl --criterion prob

    Add --shard_index i --num_shards n to split a run over n jobs, then merge the
    outputs with scripts/merge_shards.py.

Encodings (leela_logit_lens.tools.board_encoding): history (default; real game
history with only the current frame corrupted), tiled (the position in every
history frame; the robustness check in the paper's appendix) and jenner
(Jenner et al.'s setup, for the history-free fine-tune lc0.onnx). The sparring
model is unaffected: leela_interp always feeds it the position tiled, as in
Jenner et al.
"""

import argparse
import pickle
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
import tqdm
from leela_interp import Lc0Model, LeelaBoard
from leela_logit_lens.tools.board_encoding import ENCODINGS, clean_board, corrupted_board


def corruption_generator(board):
    """Generates small changes to a board (from Jenner et al.).

    Returns a generator of (description, new_board) tuples.

    The change is one of:
    - Removing or adding a single pawn of either color.
    - Moving a single non-pawn piece to an empty square.
    """
    # Add or remove pawns
    for i in range(64):
        piece_type = board.piece_type_at(i)
        if piece_type == chess.PAWN:
            new_board = board.copy()
            new_board.remove_piece_at(i)
            yield f"remove {chess.SQUARE_NAMES[i]}", new_board
        elif piece_type is None:
            new_board = board.copy()
            new_board.set_piece_at(i, chess.Piece(chess.PAWN, chess.WHITE))
            yield f"add white {chess.SQUARE_NAMES[i]}", new_board
            new_board = board.copy()
            new_board.set_piece_at(i, chess.Piece(chess.PAWN, chess.BLACK))
            yield f"add black {chess.SQUARE_NAMES[i]}", new_board

    # Move non-pawn pieces to other squares
    for source in range(64):
        piece = board.piece_at(source)
        if piece is None or piece.piece_type == chess.PAWN:
            continue
        for target in range(64):
            if board.piece_type_at(target) is not None:
                continue
            new_board = board.copy()
            new_board.set_piece_at(target, new_board.remove_piece_at(source))
            yield f"{chess.SQUARE_NAMES[source]}{chess.SQUARE_NAMES[target]}", new_board


def get_corruptions(board, required_legal_move):
    """Generate valid corruptions that preserve a given move as legal."""
    rv = {}
    required_legal_move = chess.Move.from_uci(required_legal_move)

    for key, new_board in corruption_generator(board):
        if not new_board.is_valid():
            continue
        if required_legal_move not in new_board.legal_moves:
            continue
        rv[key] = new_board

    return rv


def value_fn(wdl):
    """Compute win probability minus loss probability."""
    if isinstance(wdl, tuple):
        return wdl[0] - wdl[2]
    else:
        return wdl[..., 0] - wdl[..., 2]


def compute_scores(
    corrupted_policy,
    original_sparring_policy,
    sparring_corrupted_policy,
    original_wdl,
    corrupted_wdl,
    move_idx,
    original_policy,
    log_odds_threshold=1.0,
    criterion="log_odds",
    prob_threshold=0.1,
):
    """Score corruptions for forgotten puzzles.

    Adapted from Jenner et al. Key change: instead of requiring
    corrupted_policy[move_idx] < 0.1, we require a log-odds decrease
    of at least `log_odds_threshold` on the correct move.
    """
    # 1. Sparring model stability: don't want corruption to make the move
    # obviously bad for a weak model
    sparring_log_odds = torch.log(
        original_sparring_policy[move_idx] / (1 - original_sparring_policy[move_idx])
    )
    sparring_corrupted_log_odds = torch.log(
        sparring_corrupted_policy[:, move_idx]
        / (1 - sparring_corrupted_policy[:, move_idx])
    )
    sparring_decrease = sparring_log_odds[None] - sparring_corrupted_log_odds
    mask = (sparring_decrease < 0.2).float()

    # 2. Value doesn't improve — corruption should make position worse
    value = value_fn(original_wdl)
    corrupted_value = value_fn(corrupted_wdl)
    value_change = corrupted_value - value
    mask *= (value_change < -0.1).float()

    # 3. The corruption must hurt the correct move. Solved puzzles use Jenner's
    # criterion (probability below prob_threshold); forgotten puzzles, whose
    # correct move is already unlikely, a log-odds decrease >= threshold.
    if criterion == "prob":
        mask *= (corrupted_policy[:, move_idx] < prob_threshold).float()
    eps = 1e-7
    original_log_odds = torch.log(
        original_policy[move_idx].clamp(min=eps)
        / (1 - original_policy[move_idx]).clamp(min=eps)
    )
    corrupted_log_odds = torch.log(
        corrupted_policy[:, move_idx].clamp(min=eps)
        / (1 - corrupted_policy[:, move_idx]).clamp(min=eps)
    )
    log_odds_decrease = original_log_odds[None] - corrupted_log_odds
    if criterion == "log_odds":
        mask *= (log_odds_decrease >= log_odds_threshold).float()

    # 4. Pick corruption with lowest JSD between sparring model on
    # original vs corrupted position
    original_sparring_policy_expanded = original_sparring_policy.unsqueeze(0)
    M = (original_sparring_policy_expanded + sparring_corrupted_policy) / 2
    kl_terms_1 = original_sparring_policy_expanded * torch.log(
        original_sparring_policy_expanded / M
    )
    kl_terms_2 = sparring_corrupted_policy * torch.log(
        sparring_corrupted_policy / M
    )
    kl_terms_1 = torch.where(original_sparring_policy_expanded > 0, kl_terms_1, 0.0)
    kl_terms_2 = torch.where(sparring_corrupted_policy > 0, kl_terms_2, 0.0)
    kl1 = torch.sum(kl_terms_1, dim=1)
    kl2 = torch.sum(kl_terms_2, dim=1)
    jsd = 0.5 * (kl1 + kl2)

    scores = torch.where(mask.bool(), jsd, float("inf"))
    return scores.topk(1, largest=False)


def get_best_corruption(
    original_board,
    corruptions,
    big_model,
    sparring_model,
    log_odds_threshold=1.0,
    jsd_threshold=0.2,
    criterion="log_odds",
    prob_threshold=0.1,
):
    """Find the best corruption for a puzzle."""
    if len(corruptions) == 0:
        return None

    # Append original board to batch for efficiency
    corruptions.append(original_board)

    policy, wdl, _ = big_model.batch_play(corruptions)
    sparring_policy, *_ = sparring_model.batch_play(corruptions)

    original_policy = policy[-1]
    original_wdl = wdl[-1]
    original_sparring_policy = sparring_policy[-1]

    corrupted_policy = policy[:-1]
    corrupted_wdl = wdl[:-1]
    sparring_corrupted_policy = sparring_policy[:-1]

    # Use the CORRECT move index (not the model's top-1, since the model
    # doesn't solve these puzzles)
    move_idx = original_board.batch_uci2idx([original_board._correct_move])[0]

    score, idx = compute_scores(
        corrupted_policy=corrupted_policy,
        original_sparring_policy=original_sparring_policy,
        sparring_corrupted_policy=sparring_corrupted_policy,
        original_wdl=original_wdl,
        corrupted_wdl=corrupted_wdl,
        move_idx=move_idx,
        original_policy=original_policy,
        log_odds_threshold=log_odds_threshold,
        criterion=criterion,
        prob_threshold=prob_threshold,
    )
    score = score.item()
    idx = idx.item()
    if score > jsd_threshold:
        return None
    return corruptions[idx]


def main(args):
    torch.set_num_threads(args.num_threads)
    base_dir = Path(args.base_dir)

    # Load forgotten puzzles (DataFrame with Jenner-compatible columns)
    print(f"Loading puzzles from {args.input}...")
    with open(base_dir / args.input, "rb") as f:
        puzzles = pickle.load(f)

    # Filter for puzzles with at least 3 moves in PV
    puzzles = puzzles[puzzles['principal_variation'].apply(len) >= 3].copy()
    print(f"Total puzzles with PV >= 3: {len(puzzles)}")

    if args.n_puzzles > 0:
        puzzles = puzzles.iloc[:args.n_puzzles]
        print(f"Using first {len(puzzles)} puzzles")
    if args.num_shards > 1:
        puzzles = puzzles.iloc[args.shard_index::args.num_shards]
        print(f"Shard {args.shard_index}/{args.num_shards}: {len(puzzles)} puzzles")

    pgn_by_id = None
    if args.encoding == "history":
        pgn_by_id = pd.read_csv(base_dir / args.pgn_csv, usecols=["PuzzleId", "PGN"]).set_index("PuzzleId")["PGN"]

    # Load models
    print("Loading models...")
    big_model = Lc0Model(base_dir / args.model_path, device=args.device)
    sparring_model = Lc0Model(base_dir / "LD2.onnx", device=args.device)

    # Process each puzzle
    corrupted_fens = []
    n_no_corruptions = 0
    n_no_passing = 0

    for i, (idx, puzzle) in enumerate(tqdm.tqdm(
        puzzles.iterrows(), total=len(puzzles), desc="Generating corruptions"
    )):
        # Create board at puzzle position
        pgn = pgn_by_id[puzzle['PuzzleId']] if pgn_by_id is not None else None
        board = clean_board(puzzle, args.encoding, pgn)
        correct_move = puzzle['winning_move']

        # Store correct move on the board object so get_best_corruption can access it
        board._correct_move = correct_move

        # Generate candidate corruptions
        corruptions = get_corruptions(board.pc_board, correct_move)
        if len(corruptions) == 0:
            corrupted_fens.append(None)
            n_no_corruptions += 1
            continue

        corruption_boards = [corrupted_board(board, v.fen(), args.encoding) for v in corruptions.values()]

        # Find best corruption
        best = get_best_corruption(
            board, corruption_boards, big_model, sparring_model,
            log_odds_threshold=args.log_odds_threshold,
            jsd_threshold=args.jsd_threshold,
            criterion=args.criterion,
            prob_threshold=args.prob_threshold,
        )

        if best is None:
            corrupted_fens.append(None)
            n_no_passing += 1
        else:
            corrupted_fens.append(best.pc_board.fen())

    # Report statistics
    n_total = len(puzzles)
    n_success = sum(1 for f in corrupted_fens if f is not None)
    n_failed = n_total - n_success
    print(f"\n{'='*60}")
    print(f"CORRUPTION GENERATION RESULTS")
    print(f"{'='*60}")
    print(f"Total puzzles:          {n_total}")
    print(f"Successful corruptions: {n_success} ({n_success/n_total:.1%})")
    print(f"Failed:                 {n_failed} ({n_failed/n_total:.1%})")
    print(f"  No valid corruptions: {n_no_corruptions}")
    print(f"  No passing filters:   {n_no_passing}")

    # Save: DataFrame with corrupted_fen column (only successful corruptions)
    # Naming and schema mirror Jenner's interesting_puzzles.pkl.
    corrupted_fens_series = pd.Series(corrupted_fens, index=puzzles.index)
    mask = corrupted_fens_series.notna()
    results = puzzles[mask].copy()
    results['corrupted_fen'] = corrupted_fens_series[mask].values

    results_path = base_dir / args.output
    if args.num_shards > 1:
        results_path = results_path.with_name(f"{results_path.stem}.shard{args.shard_index}of{args.num_shards}{results_path.suffix}")
    with open(results_path, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved {len(results)} puzzles with corruptions to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--base_dir", default=".", type=str)
    parser.add_argument("--n_puzzles", default=0, type=int)
    parser.add_argument("--num_threads", default=1, type=int)
    parser.add_argument("--log_odds_threshold", default=1.0, type=float,
                        help="Minimum log-odds decrease on correct move")
    parser.add_argument("--jsd_threshold", default=0.2, type=float,
                        help="Maximum JSD score for a corruption to be accepted")
    parser.add_argument("--input", default="forgotten_puzzles_without_corruptions.pkl")
    parser.add_argument("--output", default="forgotten_puzzles_with_corruptions.pkl")
    parser.add_argument("--model_path", default="lc0-original.onnx", help="Big model, relative to base_dir")
    parser.add_argument("--encoding", default="history", choices=ENCODINGS,
                        help="history: the paper's setting (real history, corrupted current frame); "
                             "tiled: the appendix robustness check; jenner: Jenner et al.'s setup for lc0.onnx")
    parser.add_argument("--pgn_csv", default="data/puzzle_histories.csv",
                        help="PuzzleId/PGN table from scripts/fetch_puzzle_pgns.py, relative to base_dir "
                             "(used by --encoding history)")
    parser.add_argument("--criterion", default="log_odds", choices=["log_odds", "prob"],
                        help="log_odds: decrease >= --log_odds_threshold (forgotten); "
                             "prob: corrupted probability < --prob_threshold (Jenner et al., solved)")
    parser.add_argument("--prob_threshold", default=0.1, type=float)
    parser.add_argument("--shard_index", default=0, type=int)
    parser.add_argument("--num_shards", default=1, type=int)
    args = parser.parse_args()
    main(args)
