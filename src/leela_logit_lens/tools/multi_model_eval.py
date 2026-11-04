"""
multi_model_eval.py

Forgotten puzzles across Lc0 networks (Appendix G, Figure 9): the per-layer
puzzle evaluation of Figure 4 on other Lc0 networks, called by
notebooks/puzzle_solve_rates_multi_model.ipynb.

Lens recipe (the production LeelaLogitLens): for each readout K, zero the
attention and FFN sublayer outputs of every encoder j >= K and subtract the
LN1/LN2 biases of the same encoders. The two sublayer module names differ
between the architectures of the networks in Figure 9 (alpha*input +
ffn/alpha vs mha/out/dense/b + ffn/dense2/b); other architectures are not
supported.

Solved at K: replay the principal variation with the layer-K top move; the
puzzle stays alive while that move is the expected one or delivers checkmate,
and is solved if it completes the whole line (as evaluate_puzzles.py).
Every network gets the real game history (all 8 frames).
"""

import types

import numpy as np
import torch
from tqdm import tqdm

from leela_interp import Lc0sight, LeelaBoard
from leela_interp.core.lc0 import Lc0Model


def use_original_forward(model):
    """Run the ONNX graph as converted (original_forward=True), so the hooks below see its modules."""
    orig_fwd = Lc0Model.forward

    def forward(self, x, original_forward=False):
        return orig_fwd(self, x, original_forward=True)
    model._model.forward = types.MethodType(forward, model._model)


def detect_arch_and_layers(model):
    m = model._lc0_model
    n = 0
    while hasattr(m, f"encoder{n}/ln1") or hasattr(m, f"encoder{n}/mha/out/dense/b"):
        n += 1
    if n and hasattr(m, "encoder0/alpha*input") and hasattr(m, "encoder0/ffn/alpha"):
        return "alpha", n
    if n and hasattr(m, "encoder0/mha/out/dense/b") and hasattr(m, "encoder0/ffn/dense2/b"):
        return "bt3", n
    raise ValueError("unsupported network architecture: neither the alpha-style nor the BT3-style encoder modules")


def install_hooks(model, arch, ablate_from, n_layers):
    """Zero the attention and FFN sublayer outputs and subtract the LN1/LN2 biases of every encoder >= ablate_from."""
    m = model._lc0_model
    hooks = []

    def zero_hook(module, inp, output):
        return torch.zeros_like(output)

    def make_ln_hook(bias):
        def hook(module, inp, output):
            return output - bias.unsqueeze(0)
        return hook

    if arch == "alpha":
        zero_names = lambda j: (f"encoder{j}/alpha*input", f"encoder{j}/ffn/alpha")
    else:
        zero_names = lambda j: (f"encoder{j}/mha/out/dense/b", f"encoder{j}/ffn/dense2/b")

    for j in range(ablate_from, n_layers):
        for name in zero_names(j):
            hooks.append(getattr(m, name).register_forward_hook(zero_hook))
        for ln_name in (f"encoder{j}/ln1", f"encoder{j}/ln2"):
            ln = getattr(m, ln_name, None)
            if ln is not None and getattr(ln, "bias", None) is not None:
                hooks.append(ln.register_forward_hook(make_ln_hook(ln.bias)))
    return hooks


def predict(model, boards):
    """One forward pass on a batch of boards; returns the policy probabilities per board."""
    with torch.no_grad():
        out = model._model(model.make_inputs(boards))
    return model.logits_to_probs(boards, out[0])


def solved_by_layer(model_path, puzzles, device="cuda", batch_size=1024):
    """`puzzles` with a solved_by_layer column: {K: solved at readout K} for K = 0..n_layers."""
    model = Lc0sight(path=model_path, device=device)
    # leela-interp feeds small nets (few ONNX initializers, here t1-256x10) the position tiled
    # over all history frames unless this is set; every network gets the real history
    model._model._sparring_use_history = True
    use_original_forward(model)
    arch, n_layers = detect_arch_and_layers(model)

    pairs = []  # (puzzle index, board at the puzzle position, principal variation)
    for idx, row in enumerate(puzzles.itertuples()):
        board = LeelaBoard.from_pgn(row.PGN)
        moves = row.Moves.split()
        board.push_uci(moves[0])  # setup move
        pairs.append((idx, board, moves[1:]))

    solved = np.zeros((n_layers + 1, len(puzzles)), dtype=bool)
    for K in tqdm(range(n_layers + 1), desc=str(model_path)):
        states = [{"idx": idx, "board": b.copy(history=8), "pv": pv, "ply": 0, "alive": True} for idx, b, pv in pairs]
        for _ in range(0, max(len(s["pv"]) for s in states), 2):
            active = [s for s in states if s["alive"] and s["ply"] < len(s["pv"])]
            if not active:
                break
            for start in range(0, len(active), batch_size):
                batch = active[start:start + batch_size]
                hooks = install_hooks(model, arch, K, n_layers)
                try:
                    probs = predict(model, [s["board"] for s in batch])
                finally:
                    for h in hooks:
                        h.remove()
                for p, s in zip(probs, batch):
                    expected = s["pv"][s["ply"]]
                    top = list(model.top_moves(s["board"], p, top_k=1).keys())[0]
                    if top == expected:
                        s["board"].push_uci(expected)
                        s["ply"] += 1
                        if s["ply"] < len(s["pv"]):
                            s["board"].push_uci(s["pv"][s["ply"]])  # opponent reply
                            s["ply"] += 1
                    else:
                        board = s["board"].pc_board.copy()
                        board.push_uci(top)
                        if board.is_checkmate():
                            s["ply"] = len(s["pv"])
                        else:
                            s["alive"] = False
        for s in states:
            solved[K, s["idx"]] = s["alive"] and s["ply"] >= len(s["pv"])

    del model
    torch.cuda.empty_cache()
    return puzzles.assign(solved_by_layer=[{K: bool(solved[K, i]) for K in range(n_layers + 1)}
                                           for i in range(len(puzzles))])
