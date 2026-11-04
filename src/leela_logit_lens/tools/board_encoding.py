"""
How puzzle positions and their corruptions are fed to Leela.

Corrupted positions (Jenner et al.'s single-piece edits) have no game history,
so a history-using network needs a convention for them. Three encodings:

  jenner   clean: FEN + setup move (one real previous position, rest zero);
           corrupted: FEN only (zero-filled history). Jenner et al.'s setup,
           meant for the history-free fine-tune lc0.onnx.
  history  clean: the real game (PGN + setup move). Corrupted: the same real
           history frames, with only the current frame replaced by the
           corrupted position.
  tiled    clean and corrupted: the position repeated 8 times with the
           repetition planes off, which is how lc0 fills history for a
           FEN-only position (HistoryFill=fen_only).

The paper uses history (it keeps the clean run identical to how the model sees
the puzzle everywhere else). tiled is the robustness check in the paper's
appendix, which gives the same qualitative results.
"""

import chess

from leela_interp import LeelaBoard

ENCODINGS = ("jenner", "history", "tiled")


def puzzle_position_fen(puzzle):
    """FEN of the puzzle position s (the Lichess FEN plus the setup move Moves[0])."""
    board = chess.Board(puzzle["FEN"])
    board.push_uci(puzzle["Moves"].split(" ")[0])
    return board.fen()


def tiled_board(fen):
    """The position repeated in all 8 history frames, repetition planes off.

    LeelaBoard.from_fen(..., history_synthesis=True) pushes the position again,
    which counts as a repetition and sets the repetition planes; lc0's own fill
    copies the frame instead. Reusing the one frame object reproduces that.
    """
    board = LeelaBoard.from_fen(fen)
    board.lcz_stack = board.lcz_stack * 8
    return board


def with_current_position(history_board, fen):
    """history_board's history frames, with the current frame replaced by `fen`."""
    board = LeelaBoard.from_fen(fen)
    board.lcz_stack = history_board.lcz_stack[:-1] + board.lcz_stack
    return board


def clean_board(puzzle, encoding, pgn=None):
    if encoding == "jenner":
        return LeelaBoard.from_puzzle(puzzle)
    if encoding == "history":
        board = LeelaBoard.from_pgn(pgn)
        board.push_uci(puzzle["Moves"].split(" ")[0])
        return board
    if encoding == "tiled":
        return tiled_board(puzzle_position_fen(puzzle))
    raise ValueError(f"unknown encoding {encoding!r}, expected one of {ENCODINGS}")


def corrupted_board(clean, corrupted_fen, encoding):
    if encoding == "jenner":
        return LeelaBoard.from_fen(corrupted_fen)
    if encoding == "history":
        return with_current_position(clean, corrupted_fen)
    if encoding == "tiled":
        return tiled_board(corrupted_fen)
    raise ValueError(f"unknown encoding {encoding!r}, expected one of {ENCODINGS}")
