"""
concept_steering.py

Compute and apply concept steering vectors to Leela Chess Zero.

The core idea: given pre-computed Stockfish concept deltas for each legal move,
we compute the gradient of the policy-weighted concept delta w.r.t. residual
stream activations. This gradient direction, when added to the residual stream,
steers the model toward (or away from) that concept.

The steering vector is the mean gradient across positions and squares.

The sweep over concepts, layers and strengths (scripts/concept_steering.py) is
stored as one DataFrame: one row per setting (concept, layer, strength) plus a
"baseline" row without steering, and one boolean column per puzzle (full
principal variation solved). Choosing the best steering setting on the same
puzzles it is reported on overstates its effect, so the held-out evaluation
selects every setting on a random half of the puzzles and reports it on the
other half, over many random 50/50 splits.
"""

import ast
import pickle
import re
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import torch

from leela_interp import Lc0sight, LeelaBoard


# Default module for encoder layers; input layer uses a different module.
INPUT_MODULE = "attn_body/ma_gating/rehape2"
INPUT_TAG = "input"
PUZZLE_BATCH_SIZE = 2048


def _encoder_module(layer: int) -> str:
    return f"encoder{layer}/ln2"


def compute_concept_gradient(
    model: Lc0sight,
    boards: List[LeelaBoard],
    concept_deltas: List[Dict[str, Dict[str, float]]],
    concept_key: str,
    layer: int,
    module_name: Optional[str] = None,
) -> torch.Tensor:
    """
    Compute gradient of the policy-weighted concept delta w.r.t. residual
    stream activations, averaged over positions and squares.

    The weighted concept delta is:
        L = Σ_i Σ_m P(m|board_i) × concept_delta[i][m][concept_key]

    where P(m) comes from the differentiable policy head and concept_delta
    values are constants pre-computed from Stockfish.

    Args:
        model: Lc0sight model instance
        boards: List of chess positions (one batch)
        concept_deltas: Per-board dict mapping move -> concept -> delta value.
                       concept_deltas[i][move_uci][concept_key] = float
        concept_key: Which concept to compute gradient for
        layer: Encoder layer index (0 to N_LAYERS-1). Ignored if module_name
               is provided.
        module_name: Override module to hook for gradient capture. Use
                     INPUT_MODULE for input-layer steering. If None, uses
                     encoder{layer}/ln2.

    Returns:
        Steering vector of shape (d_model,), averaged over positions and
        the 64 board squares.
    """
    if module_name is None:
        module_name = _encoder_module(layer)

    batch_size = len(boards)

    # Capture activations with gradient tracking via a forward hook
    captured = {}

    def capture_hook(module, inp, output):
        output.requires_grad_(True)
        captured["act"] = output
        return output

    target = getattr(model._lc0_model, module_name)
    handle = target.register_forward_hook(capture_hook)

    policy, wdl, _ = model.batch_play(boards, return_probs=True)
    handle.remove()

    # Compute weighted concept delta (preserves gradient flow)
    weighted_delta = torch.tensor(0.0, device=model.device)

    for i, board in enumerate(boards):
        board_policy = policy[i]
        board_deltas = concept_deltas[i]

        legal_indices, legal_uci = model.legal_moves(board)

        delta_values = []
        for uci in legal_uci:
            if uci in board_deltas and concept_key in board_deltas[uci]:
                delta_values.append(board_deltas[uci][concept_key])
            else:
                delta_values.append(0.0)

        delta_tensor = torch.tensor(delta_values, device=model.device,
                                    dtype=torch.float32)
        legal_indices_tensor = torch.tensor(legal_indices, device=model.device,
                                            dtype=torch.long)
        legal_probs = board_policy[legal_indices_tensor]

        weighted_delta = weighted_delta + (legal_probs * delta_tensor).sum()

    weighted_delta.backward()

    gradients = captured["act"].grad
    if gradients is None:
        d_model = captured["act"].shape[-1]
        return torch.zeros(d_model, device=model.device)

    # Reshape (batch*64, d_model) -> (batch, 64, d_model) if needed
    if gradients.dim() == 2 and gradients.shape[0] == batch_size * 64:
        gradients = gradients.view(batch_size, 64, -1)

    # Mean over batch and squares → single (d_model,) vector
    return gradients.mean(dim=(0, 1)).detach().cpu()


def module_for_layer(layer):
    """Return the hook module name for a given layer key (an encoder index or INPUT_TAG)."""
    if layer == INPUT_TAG:
        return INPUT_MODULE
    return _encoder_module(layer)


def is_correct_move(board, top_move, solution):
    if top_move == solution:
        return True
    bc = board.copy()
    bc.push_uci(top_move)
    return bc.pc_board.is_checkmate()


def evaluate_steered(model, puzzles_df, steering_vector, layer, alpha):
    """Evaluate full PV solve rate under steering at a given layer/strength."""
    module_name = module_for_layer(layer)
    device = model.device
    v_hat = (steering_vector / steering_vector.norm()).to(device).reshape(1, -1)

    def hook_fn(module, inp, output):
        return output + alpha * v_hat

    # Build puzzle state
    puzzles = []
    for idx in range(len(puzzles_df)):
        row = puzzles_df.iloc[idx]
        try:
            board = LeelaBoard.from_pgn(row["PGN"])
            moves_list = row["Moves"].split()
            board.push_uci(moves_list[0])
            puzzles.append({"board": board, "solution": moves_list[1:],
                           "fm": False, "pv": True, "entropy": 0.0,
                           "valid": True})
        except Exception:
            puzzles.append({"board": None, "solution": [], "fm": False,
                           "pv": False, "entropy": 0.0, "valid": False})

    max_steps = max((len(p["solution"]) + 1) // 2 for p in puzzles if p["valid"])
    for step in range(max_steps):
        move_idx = step * 2
        active = [(i, p) for i, p in enumerate(puzzles)
                  if p["valid"] and p["pv"] and move_idx < len(p["solution"])]
        if not active:
            break
        for bs in range(0, len(active), PUZZLE_BATCH_SIZE):
            batch = active[bs:bs + PUZZLE_BATCH_SIZE]
            boards = [p["board"] for _, p in batch]
            target = getattr(model._lc0_model, module_name)
            handle = target.register_forward_hook(hook_fn)
            try:
                with torch.no_grad():
                    policy, _, _ = model.batch_play(boards, return_probs=True)
            finally:
                handle.remove()
            for j, (pi, p) in enumerate(batch):
                expected = p["solution"][move_idx]
                li, lu = model.legal_moves(p["board"])
                if step == 0:
                    legal_probs = policy[j, li]
                    legal_probs = legal_probs / (legal_probs.sum() + 1e-10)
                    p["entropy"] = -(legal_probs * (legal_probs + 1e-10).log()
                                     ).sum().item()
                top = lu[policy[j][li].argmax().item()]
                if is_correct_move(p["board"], top, expected):
                    if step == 0:
                        p["fm"] = True
                    p["board"].push_uci(expected)
                    oi = move_idx + 1
                    if oi < len(p["solution"]):
                        p["board"].push_uci(p["solution"][oi])
                else:
                    p["pv"] = False

    return {
        "fm": np.array([p["fm"] for p in puzzles]),
        "pv": np.array([p["pv"] for p in puzzles]),
        "entropy": np.array([p["entropy"] for p in puzzles]),
    }


# =========================================================================
# Sweep and held-out evaluation
# =========================================================================

RANDOM_PREFIX = "random_v"
BASELINE = ("baseline", "none", 0.0)
NAME_RE = re.compile(r"^(?P<concept>.+)_L(?P<layer>input|\d+)_s(?P<strength>-?[\d.]+)\.pkl$")


def combine_sweep(sweep_dir, puzzle_ids):
    """One DataFrame from the sweep's per-setting result files and baseline.pkl.

    Rows are in file-name order, which decides ties when a setting is selected.
    """
    keys, rows = [], []
    for path in sorted(Path(sweep_dir).glob("*_L*_s*.pkl")):
        m = NAME_RE.match(path.name)
        if m is None:
            continue
        with open(path, "rb") as f:
            rows.append(pickle.load(f)["pv"].astype(bool))
        keys.append((m["concept"], m["layer"], float(m["strength"])))
    with open(Path(sweep_dir) / "baseline.pkl", "rb") as f:
        rows.append(pickle.load(f)["pv"].astype(bool))
    keys.append(BASELINE)
    index = pd.MultiIndex.from_tuples(keys, names=["concept", "layer", "strength"])
    return pd.DataFrame(np.stack(rows), index=index, columns=pd.Index(list(puzzle_ids), name="PuzzleId"))


def puzzle_groups(puzzle_results_csv):
    """Forgotten = solved (full PV) at some lens layer but not by the full model;
    never solved = solved at no layer (from scripts/evaluate_puzzles.py output)."""
    df = pd.read_csv(puzzle_results_csv, usecols=["PuzzleId", "solved_by_layer"])
    solved = np.array([[bool(d[k]) for k in sorted(d)] for d in df["solved_by_layer"].map(ast.literal_eval)])
    forgotten = solved[:, :-1].any(axis=1) & ~solved[:, -1]
    never = ~solved.any(axis=1)
    return forgotten, never


def splits(n_puzzles, n_splits, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n_splits):
        a = np.zeros(n_puzzles, dtype=bool)
        a[rng.permutation(n_puzzles)[: n_puzzles // 2]] = True
        yield a


def heldout(sweep, n_splits=200, seed=0):
    """Returns (per_concept_layer, headline).

    per_concept_layer: for each (concept, layer), the strength is chosen on one
        half and the solve rate measured on the other; mean and standard
        deviation over splits and the most often selected strength (random
        directions included).
    headline: per split, the best (concept, layer, strength) over the whole
        concept grid (random directions excluded) chosen on one half, and its
        solve rate on the other half.
    """
    settings = sweep.drop(index=[BASELINE])
    keys = settings.index.to_frame(index=False)
    pv = settings.to_numpy()
    n_puzzles = pv.shape[1]

    keys["cell"] = keys["concept"] + "|" + keys["layer"]
    cells = keys["cell"].unique()
    cell_rows = [np.flatnonzero(keys["cell"].values == c) for c in cells]
    concept_rows = np.flatnonzero(~keys["concept"].str.startswith(RANDOM_PREFIX).values)
    pv_f = pv.astype(np.float32)

    cell_heldout = np.zeros((len(cells), n_splits))
    cell_strength = np.zeros((len(cells), n_splits))
    headline = []
    for s, a in enumerate(splits(n_puzzles, n_splits, seed)):
        b = ~a
        rate_a = pv_f @ a.astype(np.float32) / a.sum()  # = pv_f[:, a].mean(axis=1), without copying
        rate_b = pv_f @ b.astype(np.float32) / b.sum()
        # Per cell: strength chosen on A (ties -> first row), reported on B
        for c, rows in enumerate(cell_rows):
            chosen = rows[np.argmax(rate_a[rows])]
            cell_heldout[c, s] = rate_b[chosen]
            cell_strength[c, s] = keys["strength"].values[chosen]
        # Headline: best setting over the whole concept grid, chosen on A
        best = concept_rows[np.argmax(rate_a[concept_rows])]
        headline.append({"split": s, **keys.loc[best, ["concept", "layer", "strength"]].to_dict(),
                         "solve_rate_b": pv[best][b].mean()})

    per_concept_layer = pd.DataFrame({
        "concept": [c.split("|")[0] for c in cells],
        "layer": [c.split("|")[1] for c in cells],
        "heldout_mean": cell_heldout.mean(axis=1),
        "heldout_sd": cell_heldout.std(axis=1, ddof=1),
        "most_selected_strength": [pd.Series(row).mode().iloc[0] for row in cell_strength],
    })
    return per_concept_layer, pd.DataFrame(headline)
