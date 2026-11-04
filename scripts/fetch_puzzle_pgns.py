"""
fetch_puzzle_pgns.py

Game histories for the puzzle-dataset candidates, needed to build the datasets
with the deployment model on real game history (scripts/make_puzzle_sets.py).

Candidates are Jenner et al.'s filters that depend only on the sparring model
(cached in the pool): principal variation longer than 2, hard (sparring model
< hardness on the first move) and forcing (sparring model > forcing on the
opponent's reply). The big-model criteria are recomputed later with history,
so they are not applied here.

Games are fetched with Lichess's bulk game export (300 games per request, one
request at a time, 60 s pause after HTTP 429) and cut at the puzzle position,
before the opponent's setup move Moves[0] (build_puzzle_pgn in
leela_logit_lens.tools.puzzle_datasets). Resumable: puzzles already
in --output are skipped.

Usage:
    python scripts/fetch_puzzle_pgns.py
"""

import argparse
import csv
import io
import time
from collections import defaultdict
from pathlib import Path

import chess.pgn
import pandas as pd
import requests

from leela_logit_lens.tools.puzzle_datasets import build_puzzle_pgn, extract_game_id, select_candidates

EXPORT_URL = "https://lichess.org/api/games/export/_ids"
BATCH_SIZE = 300  # Lichess maximum per request


def fetch_batch(game_ids: list[str]) -> dict[str, str]:
    """Full PGNs keyed by game id; games Lichess no longer has are simply absent."""
    while True:
        response = requests.post(
            EXPORT_URL,
            data=",".join(game_ids),
            params={"moves": "true", "tags": "true", "clocks": "false", "evals": "false", "opening": "false"},
            headers={"Accept": "application/x-chess-pgn"},
            timeout=300,
        )
        if response.status_code == 429:
            print("  HTTP 429, waiting 60 s")
            time.sleep(60)
            continue
        response.raise_for_status()
        break

    games = {}
    stream = io.StringIO(response.text)
    while (game := chess.pgn.read_game(stream)) is not None:
        game_id = game.headers.get("Site", "").rstrip("/").split("/")[-1]
        games[game_id] = str(game)
    return games


def main(args):
    pool = pd.read_pickle(args.pool)
    candidates = select_candidates(pool, args.hardness_threshold, args.forcing_threshold)
    print(f"{len(candidates)} candidates of {len(pool)} puzzles (PV > 2, hard, forcing)")

    output = Path(args.output)
    done = set()
    if output.exists():
        done = set(pd.read_csv(output, usecols=["PuzzleId"])["PuzzleId"])
        print(f"Resuming: {len(done)} puzzles already in {output}")
    todo = candidates[~candidates["PuzzleId"].isin(done)]

    new_file = not output.exists()
    out = open(output, "a", newline="")
    writer = csv.writer(out)
    if new_file:
        writer.writerow(["PuzzleId", "GameUrl", "PGN"])
    print(f"{len(todo)} to fetch")

    # Fetch the rest, grouped by game (several puzzles can share a game)
    puzzles_by_game = defaultdict(list)
    for row in todo.itertuples():
        puzzles_by_game[extract_game_id(row.GameUrl)].append(row)
    game_ids = list(puzzles_by_game)

    failures = []
    for start in range(0, len(game_ids), BATCH_SIZE):
        batch = game_ids[start:start + BATCH_SIZE]
        games = fetch_batch(batch)
        for game_id in batch:
            for row in puzzles_by_game[game_id]:
                if game_id not in games:
                    failures.append((row.PuzzleId, row.GameUrl, "game not returned"))
                    continue
                try:
                    pgn = build_puzzle_pgn(games[game_id], row.FEN)
                except ValueError as e:
                    failures.append((row.PuzzleId, row.GameUrl, str(e)))
                    continue
                writer.writerow([row.PuzzleId, row.GameUrl, pgn])
        out.flush()
        print(f"  games {start + len(batch)}/{len(game_ids)} fetched, {len(failures)} failures so far")
        time.sleep(5)
    out.close()

    if failures:
        failure_path = output.with_name(output.stem + "_failures.csv")
        pd.DataFrame(failures, columns=["PuzzleId", "GameUrl", "reason"]).to_csv(failure_path, index=False)
        print(f"{len(failures)} puzzles without PGN, listed in {failure_path}")
    print(f"Done: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch game-history PGNs for puzzle-dataset candidates.")
    parser.add_argument("--pool", type=str, default="unfiltered_puzzles.pkl",
                        help="Jenner et al.'s (2024) candidate pool from their release (also in the Figshare deposit)")
    parser.add_argument("--output", type=str, default="data/puzzle_histories.csv")
    parser.add_argument("--hardness_threshold", type=float, default=0.05)
    parser.add_argument("--forcing_threshold", type=float, default=0.7)
    main(parser.parse_args())
