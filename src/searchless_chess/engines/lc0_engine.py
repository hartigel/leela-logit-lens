# Copyright 2025 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Implements a Leela Chess Zero engine. Adapted from the searchless chess paper: the binary and weights
paths are arguments, the backend is set to cuda-auto, and the engine takes LeelaBoards (it plays on their
python-chess board)."""

import chess.engine

from searchless_chess.engines import engine
from leela_interp import LeelaBoard


class Lc0Engine(engine.Engine):
  """Leela Chess Zero with the biggest available network.

  WARNING: This can only be used with CUDA (i.e. Nvidia GPUs) for now.
  """

  DEFAULT_BIN_PATH = 'lc0-src/build/release/lc0'
  DEFAULT_WEIGHTS_PATH = '768x15x24h-t82-swa-7464000.pb'

  def __init__(
      self,
      limit: chess.engine.Limit,
      bin_path: str = None,
      weights_path: str = None,
  ) -> None:
    self._limit = limit
    bin_path = bin_path or self.DEFAULT_BIN_PATH
    weights_path = weights_path or self.DEFAULT_WEIGHTS_PATH
    options = [f'--weights={weights_path}', '--backend=cuda-auto']
    self._raw_engine = chess.engine.SimpleEngine.popen_uci(
        command=[bin_path] + options,
    )
    self._raw_engine.configure({'Threads': 1})

  def __del__(self) -> None:
    self._raw_engine.close()

  @property
  def limit(self) -> chess.engine.Limit:
    return self._limit

  def analyse(self, board: LeelaBoard) -> engine.AnalysisResult:
    """Returns various analysis results from the Lc0 engine."""
    outcome = board.pc_board.outcome()
    if outcome is not None:
      # The game has now ended.
      if outcome.winner is None:
        score = chess.engine.Cp(0)
      elif outcome.winner == board.pc_board.turn:
        score = -chess.engine.Mate(moves=0)
      else:
        score = chess.engine.Mate(moves=0)
      return {'score': chess.engine.PovScore(score, turn=board.pc_board.turn)}
    return self._raw_engine.analyse(board.pc_board, limit=self._limit)

  def play(self, board: LeelaBoard) -> chess.Move:
    """Returns the best move from the Lc0 engine."""
    best_move = self._raw_engine.play(board.pc_board, limit=self._limit).move
    if best_move is None:
      raise ValueError('No best move found, something went wrong.')
    return best_move
