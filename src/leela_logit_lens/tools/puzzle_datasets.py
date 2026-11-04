"""
puzzle_datasets.py

Building the puzzle sets from Jenner et al.'s candidate pool, shared by
scripts/fetch_puzzle_pgns.py and scripts/make_puzzle_sets.py:

  select_candidates  Jenner et al.'s sparring-model filters for the candidates
  extract_game_id    the Lichess game id of a puzzle's GameUrl
  build_puzzle_pgn   the game's moves up to the puzzle FEN as a one-line SAN
                     PGN, the game history the model gets for the puzzle
"""

import io

import chess
import chess.pgn
import pandas as pd


def select_candidates(pool: pd.DataFrame, hardness: float = 0.05, forcing: float = 0.7) -> pd.DataFrame:
    """Puzzles of the pool with a principal variation longer than 2 moves that
    are hard (sparring model < hardness on the first move) and forcing (sparring
    model > forcing on the opponent's reply).

    The PV filter comes first, since shorter puzzles have fewer sparring
    probabilities.
    """
    pool = pool[pool["principal_variation"].apply(len) > 2]
    hard = pool["sparring_full_pv_probs"].apply(lambda x: x[0]) < hardness
    forced = pool["sparring_full_pv_probs"].apply(lambda x: x[1]) > forcing
    return pool[hard & forced]


def extract_game_id(game_url: str) -> str:
    """
    Convert a GameUrl to its game id. Older Lichess puzzle databases (the paper's
    pool) use 'https://lichess.org/787zsVup/black#48' or 'https://lichess.org/sWYVW7b3#52',
    newer ones 'https://lichess.org/game/787zsVup/black#48'; all give '787zsVup' or 'sWYVW7b3'.
    """
    parts = game_url.split("#")[0].split("/")[3:]
    if parts[0] == "game":
        parts = parts[1:]
    return parts[0]


def build_puzzle_pgn(full_pgn: str, puzzle_fen: str) -> str:
    """
    Build a PGN that ends exactly at puzzle_fen, with no further moves.

    Steps:
      1) Parse full_pgn into a python-chess Game.
      2) Traverse the main line until board.fen() == puzzle_fen.
      3) Reconstruct a new PGN of only the moves leading up to puzzle_fen.
      4) Remove headers and trailing '*' so it looks like a simple SAN move list.
      5) Remove line breaks so everything is a single line.
    """
    base_game = chess.pgn.read_game(io.StringIO(full_pgn))
    board = base_game.board()
    node = base_game

    moves_to_fen = []
    found_position = False
    while node.variations:
        move = node.variations[0].move
        board.push(move)
        moves_to_fen.append(move)
        node = node.variations[0]
        if board.fen() == puzzle_fen:
            found_position = True
            break

    if not found_position:
        raise ValueError(f"Puzzle FEN {puzzle_fen} not found in mainline of game PGN")

    # Rebuild a partial game
    puzzle_board = chess.Board()
    puzzle_game = chess.pgn.Game()
    puzzle_node = puzzle_game
    for move in moves_to_fen:
        puzzle_board.push(move)
        puzzle_node = puzzle_node.add_variation(move)

    # Remove headers
    puzzle_game.headers.clear()

    # Export PGN (as a string with possible newlines)
    exporter = chess.pgn.StringExporter(headers=False, variations=False, comments=False)
    puzzle_pgn = puzzle_game.accept(exporter)  # get the raw PGN

    # 1) Strip leading/trailing whitespace
    puzzle_pgn = puzzle_pgn.strip()

    # 2) Remove trailing '*' if present
    if puzzle_pgn.endswith("*"):
        puzzle_pgn = puzzle_pgn[:-1].strip()

    # 3) Replace newlines with a space
    puzzle_pgn = puzzle_pgn.replace("\n", " ")

    # 4) Collapse multiple spaces into a single space
    puzzle_pgn = " ".join(puzzle_pgn.split())

    return puzzle_pgn
