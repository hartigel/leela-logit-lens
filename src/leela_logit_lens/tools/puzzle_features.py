"""
puzzle_features.py

Move and line features of puzzles used in the paper's characterisation of the
forgotten puzzles (Section 3.2).
"""

import chess

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material_balance(board, color):
    """Material of `color` minus the opponent's, with piece values 1/3/3/5/9."""
    return sum(v * (len(board.pieces(p, color)) - len(board.pieces(p, not color)))
               for p, v in PIECE_VALUES.items())


def involves_sacrifice(fen, moves):
    """Whether the puzzle line involves a sacrifice.

    fen and moves are the Lichess puzzle's FEN and Moves (moves[0] is the
    opponent's setup move that reaches the puzzle position s). True if, at some
    player decision point along the line (after an opponent reply), the
    player's material balance is below its value at s.
    """
    board = chess.Board(fen)
    board.push_uci(moves[0])  # opponent setup move -> puzzle position s
    player = board.turn
    start = material_balance(board, player)
    for i, move in enumerate(moves[1:]):
        board.push_uci(move)
        if i % 2 == 1 and material_balance(board, player) < start:  # after an opponent reply
            return True
    return False
