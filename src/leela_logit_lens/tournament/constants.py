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

"""Constants for the engines. This file has been adapted from the searchless chess paper implementation."""

import chess
import chess.engine
from searchless_chess.engines import lc0_engine

from leela_interp import Lc0sight
from leela_logit_lens import LeelaLogitLens, LogitLensEngine
from leela_logit_lens.tools.utils import set_device


def _build_leela_logit_lens_engine(
        model_path: str,
        layer_idx: int = 15,
        temperature: float = 1.0,
) -> "LogitLensEngine":
    """
    Builds a LogitLensEngine based on the given model path to the onnx model, and sets the device
    according to the available hardware (CUDA, or else CPU).

    Args:
        model_path: Path to the ONNX model file.
        layer_idx: The layer index at which to apply the logit lens.
        temperature: Sampling temperature. 0 = argmax, 1.0 = sample from raw distribution.

    Returns:
        LogitLensEngine instance configured with the specified parameters.
    """

    # Determine the device (cuda, or else cpu)
    device = set_device()

    # Initialize the model with the provided path
    model = Lc0sight(path=model_path, device=device)

    lens = LeelaLogitLens(model=model)
    return LogitLensEngine(model=model, lens=lens, layer_idx=layer_idx, temperature=temperature)


def create_policy_net_builder(lc0_binary=None, lc0_weights=None):
    """Create the policy net engine builder as implemented in the searchless chess paper."""
    return {
        'leela_chess_zero_policy_net': lambda: lc0_engine.Lc0Engine(
            limit=chess.engine.Limit(nodes=1),
            bin_path=lc0_binary,
            weights_path=lc0_weights,
        )
    }


def create_logit_lens_builders(model_path: str):
    """Create logit lens engine builders with the specified model path."""
    return {
        ('leela_logit_lens_input' if layer == 0 else
         'leela_logit_lens_full_model' if layer == 15 else
         f'leela_logit_lens_layer_{layer - 1}'):
            (lambda temperature=1.0, layer=layer: _build_leela_logit_lens_engine(
                model_path=model_path,
                layer_idx=layer,
                temperature=temperature
            ))
        for layer in range(16)
    }


# Start with empty ENGINE_BUILDERS
ENGINE_BUILDERS = {}
