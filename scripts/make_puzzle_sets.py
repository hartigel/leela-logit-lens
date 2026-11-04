"""
make_puzzle_sets.py

Builds the forgotten and solved puzzle sets on real game history.

Steps (bash_scripts/make_puzzle_sets.sh runs all three, skipping finished ones):
    # 1. Candidate pool: the first 1,000,000 puzzles of the Lichess puzzle CSV
    #    without mate-in-1, scored by the sparring model LD2.onnx.
    #    The paper's pool (unfiltered_puzzles.pkl) is in the Figshare deposit;
    #    a current Lichess CSV gives a different pool.
    python scripts/make_puzzle_sets.py --generate

    # 2. Game histories of the candidates
    python scripts/fetch_puzzle_pgns.py --pool unfiltered_puzzles.pkl --output data/puzzle_histories.csv

    # 3. Both sets with lc0-original.onnx on real game history
    python scripts/make_puzzle_sets.py

Filtering (Jenner et al., 2024, except for the first move):
1. Sparring-model filters, from the pool:
   - principal variation longer than 2 moves
   - hard: sparring model < 5% on the first move
   - forcing: sparring model > 70% on the opponent's reply
2. The big model and the logit lens are rerun on boards built from each
   puzzle's game PGN:
   - solved set: every player move > 50% (Jenner et al.)
   - forgotten set: every later player move > 50%, and the first move is top-1
     at some intermediate lens layer but not at the final one

Outputs (in --base_dir): forgotten_puzzles_without_corruptions.pkl,
solved_puzzles_without_corruptions.pkl, and the per-candidate table
puzzle_candidates_<model>.pkl.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from leela_interp import Lc0Model, Lc0sight, LeelaBoard, get_lc0_pv_probabilities
from leela_logit_lens import LeelaLogitLens
from leela_logit_lens.tools.puzzle_datasets import select_candidates

def top1_layers(lens_result, winning_move):
    """Lens indices at which winning_move is the top-1 move (0=Input, 1-14=L0-L13, 15=Final)."""
    solved_layers = []
    for layer_idx in range(16):
        policy = lens_result['layers'][layer_idx]['policy_as_dict']
        top_move = max(policy.items(), key=lambda x: x[1])[0]
        if top_move == winning_move:
            solved_layers.append(layer_idx)
    return solved_layers


def is_forgotten_layers(solved_layers):
    """Not top-1 at the final layer (index 15), but top-1 at some intermediate layer."""
    return 15 not in solved_layers and any(l < 15 for l in solved_layers)


def min_subsequent_player_prob(probs):
    """Smallest full-model probability on the player's 2nd, 3rd, ... moves.

    Player moves are at indices 0, 2, 4, ... of full_pv_probs; the first one is
    skipped because the forgotten test checks it with the logit lens.
    """
    subsequent = probs[2::2]
    if len(subsequent) == 0:
        return 1.0  # No subsequent moves, consider it "correct"
    return np.min(subsequent)


def boards_from_pgn(puzzles, pgn_by_id):
    """Puzzle position s with the real game history: game PGN + opponent setup move Moves[0]."""
    boards = []
    for row in puzzles.itertuples():
        board = LeelaBoard.from_pgn(pgn_by_id[row.PuzzleId])
        board.push_uci(row.Moves.split(" ")[0])
        boards.append(board)
    return boards


@torch.no_grad()
def pv_probabilities_with_history(model, puzzles, pgn_by_id, batch_size):
    """leela_interp's get_lc0_pv_probabilities, but starting from the real game
    history instead of from_puzzle's zero-filled one. Each later PV position
    carries the game plus the PV moves played so far."""
    probs, moves, wdls = [], [], []
    for start in tqdm(range(0, len(puzzles), batch_size), desc="PV probabilities"):
        batch = puzzles.iloc[start:start + batch_size]
        boards = boards_from_pgn(batch, pgn_by_id)
        batch_probs = [[] for _ in boards]
        batch_moves = [[] for _ in boards]
        for i in range(batch.principal_variation.apply(len).max()):
            policies, wdl, _ = model.batch_play(boards, return_probs=True)
            if i == 0:
                wdls.extend(wdl.tolist())
            for j, board in enumerate(boards):
                pv = batch.iloc[j].principal_variation
                if i < len(pv):
                    top_moves = model.top_moves(board, policies[j], top_k=None)
                    batch_probs[j].append(top_moves[pv[i]])
                    batch_moves[j].append(next(iter(top_moves)))
                    board.push_uci(pv[i])
        probs.extend(batch_probs)
        moves.extend(batch_moves)
    return (
        pd.Series(probs, index=puzzles.index),
        pd.Series(moves, index=puzzles.index),
        pd.Series(wdls, index=puzzles.index),
    )


@torch.no_grad()
def lens_solved_layers_with_history(lens, puzzles, pgn_by_id, batch_size):
    """Lens indices at which the first solution move Moves[1] is top-1, batched."""
    solved_layers = []
    for start in tqdm(range(0, len(puzzles), batch_size), desc="Logit lens"):
        batch = puzzles.iloc[start:start + batch_size]
        boards = boards_from_pgn(batch, pgn_by_id)
        results = lens.multi_layer_lens(boards, output="policy", return_probs=True, return_policy_as_dict=True)
        for row, result in zip(batch.itertuples(), results):
            solved_layers.append(top1_layers(result, row.Moves.split(" ")[1]))
    return pd.Series(solved_layers, index=puzzles.index)


def build_sets_with_history(candidates, args, base_dir):
    """Both datasets for one model, evaluated on real game history.

    candidates: puzzles passing Jenner et al.'s sparring-model filters (PV > 2,
    hard, forcing). The big model (args.model_path) is run on boards built from
    each puzzle's game PGN, then:
      solved set:    every player move > correctness threshold (Jenner et al.)
      forgotten set: every later player move > threshold, and the first move is
                     top-1 at some intermediate lens index but not at the final one
    The per-candidate table is saved too, so overlaps can be computed without
    rerunning the model.
    """
    model_path = Path(args.model_path) if args.model_path else base_dir / "lc0-original.onnx"
    tag = model_path.stem
    pgn_csv = Path(args.pgn_csv) if args.pgn_csv else base_dir / "data" / "puzzle_histories.csv"
    pgn_by_id = pd.read_csv(pgn_csv, usecols=["PuzzleId", "PGN"]).set_index("PuzzleId")["PGN"]
    missing = ~candidates["PuzzleId"].isin(pgn_by_id.index)
    if missing.any():
        print(f"Dropping {missing.sum()} candidates without a PGN")
    table = candidates[~missing].copy()
    print(f"{len(table)} candidates, model {model_path}")

    model = Lc0Model(model_path, device=args.device)
    table["full_pv_probs"], table["full_model_moves"], table["full_wdl"] = pv_probabilities_with_history(
        model, table, pgn_by_id, args.batch_size
    )
    del model

    lens = LeelaLogitLens(Lc0sight(str(model_path), device=args.device))
    table["solved_layers"] = lens_solved_layers_with_history(lens, table, pgn_by_id, args.lens_batch_size)
    table["winning_move"] = table["Moves"].str.split(" ").str[1]
    table["different_targets"] = table["principal_variation"].apply(
        lambda pv: len({move[2:4] for move in pv[:3]}) == 3
    )

    with open(base_dir / f"puzzle_candidates_{tag}.pkl", "wb") as f:
        pickle.dump(table, f)

    player_min_prob = table["full_pv_probs"].apply(lambda p: np.min(p[::2]))
    subsequent_min_prob = table["full_pv_probs"].apply(min_subsequent_player_prob)
    solved = table[player_min_prob > args.correctness_threshold]
    forgotten = table[
        (subsequent_min_prob > args.correctness_threshold)
        & table["solved_layers"].apply(is_forgotten_layers)
    ]

    for name, df in [("solved", solved), ("forgotten", forgotten)]:
        path = base_dir / f"{name}_puzzles_without_corruptions.pkl"
        with open(path, "wb") as f:
            pickle.dump(df, f)
        print(f"{name}: {len(df)} puzzles -> {path}")


def main(args):
    base_dir = Path(args.base_dir)

    # =========================================================================
    # PHASE 1: Generate unfiltered puzzles (same as original)
    # =========================================================================
    if args.generate:
        if (base_dir / "unfiltered_puzzles.pkl").exists():
            raise FileExistsError(
                "Unfiltered puzzles already exist, run without --generate option."
            )

        try:
            puzzles = pd.read_csv("lichess_db_puzzle.csv", nrows=args.n_puzzles)
        except FileNotFoundError:
            raise FileNotFoundError(
                "Lichess puzzle database not found. "
                "Please download `lichess_db_puzzle.csv.zst` "
                "from https://database.lichess.org/#puzzles. "
                "Then decompress using `zstd -d lichess_db_puzzle.csv.zst`."
            )
        puzzles = puzzles[~puzzles.Themes.apply(lambda x: "mateIn1" in x)]

        small_model = Lc0Model(base_dir / "LD2.onnx", device=args.device)
        puzzles["principal_variation"] = pd.Series(
            [p.Moves.split(" ")[1:] for p in puzzles.itertuples()], index=puzzles.index
        )
        batch_size = 100
        (
            puzzles["sparring_full_pv_probs"],
            puzzles["sparring_full_model_moves"],
            puzzles["sparring_wdl"],
        ) = get_lc0_pv_probabilities(small_model, puzzles, batch_size=batch_size)

        with open(base_dir / "unfiltered_puzzles.pkl", "wb") as f:
            pickle.dump(puzzles, f)

        print(f"Generated {len(puzzles)} unfiltered puzzles")
        return

    # =========================================================================
    # PHASE 2: Sparring-model filters, then both sets on real game history
    # =========================================================================
    try:
        with open(base_dir / "unfiltered_puzzles.pkl", "rb") as f:
            puzzles = pickle.load(f)
    except FileNotFoundError:
        raise ValueError("Unfiltered puzzles not found, run with --generate")

    if args.n_puzzles:
        puzzles = puzzles.iloc[: args.n_puzzles]

    # Sparring-model filters (Jenner et al.); the big-model criteria are
    # computed on real game history in build_sets_with_history
    candidates = select_candidates(puzzles, args.hardness_threshold, args.forcing_threshold)
    print(f"{len(candidates)} candidates of {len(puzzles)} puzzles (PV > 2, hard, forcing)")

    build_sets_with_history(candidates, args, base_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--batch_size", default=100, type=int)
    parser.add_argument("--base_dir", default=".", type=str)
    parser.add_argument("--generate", action="store_true",
                        help="Generate unfiltered_puzzles.pkl from lichess database")
    parser.add_argument("--n_puzzles", default=1_000_000, type=int,
                        help="Rows of the Lichess puzzle CSV read by --generate, and cap on the pool "
                             "afterwards (Jenner et al.'s default)")
    parser.add_argument("--hardness_threshold", default=0.05, type=float)
    parser.add_argument("--correctness_threshold", default=0.5, type=float,
                        help="Min probability on the player's moves (solved set: all of them; "
                             "forgotten set: all but the first)")
    parser.add_argument("--forcing_threshold", default=0.7, type=float)
    parser.add_argument("--pgn_csv", default=None, type=str,
                        help="PuzzleId/PGN table from scripts/fetch_puzzle_pgns.py "
                             "(default: <base_dir>/data/puzzle_histories.csv)")
    parser.add_argument("--model_path", default=None, type=str,
                        help="Big model (default: <base_dir>/lc0-original.onnx)")
    parser.add_argument("--lens_batch_size", default=256, type=int,
                        help="Boards per logit-lens batch")
    args = parser.parse_args()
    main(args)
