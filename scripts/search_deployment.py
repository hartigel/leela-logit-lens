"""
search_deployment.py

Search in deployment (Section 3.4, Appendix P): Leela's engine with its default
settings at 1, 8, 32, 128, 800 and 2,048 nodes, each budget a separate search
from the puzzle position with the full move history of its game. A puzzle is
solved if the engine plays the first move of the solution.

Two networks: the final-layer network (the released network, CUDA backend) and
the penultimate-layer network, whose policy head reads the logit lens at the
penultimate layer (ONNX backend); it is built from lc0-original.onnx on the
first run.

With --prior_check, it also runs the check that the engine uses the policy we
analyze: one node with temperature 1 and smart pruning off, recording the
engine's prior for comparison with our own implementation of the policy, for
both networks and for the final-layer network on the ONNX backend, so that both
backends are checked.

lc0 0.33 at commit d8ce482, built with the CUDA and ONNX backends (README).
Writes <output_dir>/deployment.pkl (one row per network, set, puzzle and budget,
with the move played) and, with --prior_check, <output_dir>/prior_check.pkl (one
row per engine setup, set and puzzle, with the engine's prior per move).

Usage (the paper's run, with the prior check):
    python scripts/search_deployment.py --lc0_binary lc0 \
        --weights lc0-original.pb --prior_check
"""

import argparse
from pathlib import Path

import pandas as pd

from leela_logit_lens.tools.search import (DEPLOYMENT_BUDGETS, build_penultimate_policy_network, puzzle_move_lists,
                                           run_search, wrap_for_lc0)

SETS = {"forgotten": "forgotten_puzzles_without_corruptions.pkl", "solved": "solved_puzzles_without_corruptions.pkl"}


def main(args):
    pb = Path(args.penultimate_weights)
    if not pb.exists():
        onnx_path = pb.with_suffix(".onnx")
        build_penultimate_policy_network(args.model_path, onnx_path)
        wrap_for_lc0(args.lc0_binary, onnx_path, pb)
    engines = {"final_cuda": (args.weights, "cuda"), "final_onnx": (args.weights, "onnx-cuda"),
               "penultimate_onnx": (str(pb), "onnx-cuda")}
    out = Path(args.output_dir)
    pgn_by_id = pd.read_csv(args.pgn_csv, usecols=["PuzzleId", "PGN"]).set_index("PuzzleId")["PGN"]
    prior, deploy = [], []
    for name in args.sets.split(","):
        positions = puzzle_move_lists(pd.read_pickle(SETS[name]), pgn_by_id)
        if args.n_puzzles:
            positions = positions[:args.n_puzzles]
        if args.prior_check:
            for engine, (weights, backend) in engines.items():
                prior.append(run_search(positions, "prior_check", [1], out, args.lc0_binary, weights, backend,
                                        args.workers, args.minibatch).assign(engine=engine, set=name))
        for net, engine in [("final", "final_cuda"), ("penultimate", "penultimate_onnx")]:
            weights, backend = engines[engine]
            deploy.append(run_search(positions, "deployment", DEPLOYMENT_BUDGETS, out, args.lc0_binary, weights,
                                     backend, args.workers, args.minibatch).assign(network=net, set=name))
    deploy = pd.concat(deploy, ignore_index=True)[["network", "set", "PuzzleId", "budget", "m_star", "bestmove"]]
    deploy.to_pickle(out / "deployment.pkl")
    print(f"{len(deploy)} rows -> {out / 'deployment.pkl'}")
    if args.prior_check:
        prior = pd.concat(prior, ignore_index=True)[["engine", "set", "PuzzleId", "prior"]]
        prior.to_pickle(out / "prior_check.pkl")
        print(f"{len(prior)} rows -> {out / 'prior_check.pkl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deployment search and prior check on the puzzle sets.")
    parser.add_argument("--sets", default="forgotten,solved")
    parser.add_argument("--pgn_csv", default="data/puzzle_histories.csv")
    parser.add_argument("--lc0_binary", default="lc0")
    parser.add_argument("--weights", default="lc0-original.pb", help="lc0-original.onnx in lc0's own weights format")
    parser.add_argument("--model_path", default="lc0-original.onnx", help="source of the penultimate-layer network")
    parser.add_argument("--penultimate_weights", default="lc0-penultimate-policy.pb")
    parser.add_argument("--workers", type=int, default=8, help="engine processes sharing the GPU")
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--prior_check", action="store_true",
                        help="also record the engine's prior at one node for comparison with our implementation")
    parser.add_argument("--n_puzzles", type=int, default=0, help="only the first N puzzles of each set (testing)")
    parser.add_argument("--output_dir", default="results/search")
    main(parser.parse_args())
