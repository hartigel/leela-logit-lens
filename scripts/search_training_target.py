"""
search_training_target.py

The training target (Section 3.4, Appendix P): Leela's engine runs the
self-play search of the run that generated the network's training data
(Table 39) once from each puzzle position, with the full move history of its
game, until the KL-divergence stop fires (at most 10,000 visits). The root visit
counts are the target the training procedure would assign to the puzzle.

Released network on lc0's CUDA backend (lc0 0.33 at commit d8ce482, see the
README). Writes <output_dir>/training_target.pkl: one row per puzzle (set,
PuzzleId, m*, and per move the root visits, prior and q).

Usage:
    python scripts/search_training_target.py --lc0_binary lc0 \
        --weights lc0-original.pb
"""

import argparse
from pathlib import Path

import pandas as pd

from leela_logit_lens.tools.search import TRAINING_TARGET_CAP, puzzle_move_lists, run_search

SETS = {"forgotten": "forgotten_puzzles_without_corruptions.pkl", "solved": "solved_puzzles_without_corruptions.pkl"}


def main(args):
    out = Path(args.output_dir)
    pgn_by_id = pd.read_csv(args.pgn_csv, usecols=["PuzzleId", "PGN"]).set_index("PuzzleId")["PGN"]
    runs = []
    for name in args.sets.split(","):
        positions = puzzle_move_lists(pd.read_pickle(SETS[name]), pgn_by_id)
        if args.n_puzzles:
            positions = positions[:args.n_puzzles]
        runs.append(run_search(positions, "training_target", [TRAINING_TARGET_CAP], out, args.lc0_binary,
                               args.weights, "cuda", args.workers, args.minibatch).assign(set=name))
    runs = pd.concat(runs, ignore_index=True)[["set", "PuzzleId", "m_star", "visits", "prior", "q"]]
    runs.to_pickle(out / "training_target.pkl")
    print(f"{len(runs)} puzzles -> {out / 'training_target.pkl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training target of the self-play search on the puzzle sets.")
    parser.add_argument("--sets", default="forgotten,solved")
    parser.add_argument("--pgn_csv", default="data/puzzle_histories.csv")
    parser.add_argument("--lc0_binary", default="lc0")
    parser.add_argument("--weights", default="lc0-original.pb", help="lc0-original.onnx in lc0's own weights format")
    parser.add_argument("--workers", type=int, default=8, help="engine processes sharing the GPU")
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--n_puzzles", type=int, default=0, help="only the first N puzzles of each set (testing)")
    parser.add_argument("--output_dir", default="results/search")
    main(parser.parse_args())
