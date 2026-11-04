"""
search.py

The search experiments (Section 3.4 and Appendix P). Leela's engine (lc0 0.33
at commit d8ce482) searches from each puzzle position with the full move
history of its game, scoring only the first move of the solution m*.

  training target  the self-play search of the run that generated the network's
                   training data (Table 39): stops when the KL-divergence gain
                   per visit falls below 5e-5 (checked every 100 visits, at most
                   10,000 visits), root noise; records the root visit counts
  deployment       engine defaults at fixed node budgets; records the move played
  prior check      one node, temperature 1, smart pruning off: the engine's prior,
                   compared with our own implementation of the policy

Networks: the final-layer network is the released network (CUDA backend); the
penultimate-layer network is identical except that its policy head reads the
logit lens at the penultimate layer (lens index 14), while its value and
moves-left heads still use the full model (ONNX backend).
"""

import io
import json
import math
import multiprocessing as mp
import re
import subprocess
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import onnx
import pandas as pd
import torch
from onnx import helper, numpy_helper
from tqdm import tqdm

from leela_interp import Lc0sight, LeelaBoard
from leela_logit_lens import LeelaLogitLens

DEPLOYMENT_BUDGETS = [1, 8, 32, 128, 800, 2048]
TRAINING_TARGET_CAP = 10_000

# Engine options per experiment; deployment uses the engine defaults
SEARCH_SETTINGS = {
    "training_target": {
        "PolicyTemperature": "1.45",
        "CPuct": "1.32",
        "CPuctAtRoot": "2.0",
        "RootHasOwnCpuctParams": "true",
        "FpuStrategy": "reduction",
        "FpuValue": "0.26",
        "FpuStrategyAtRoot": "absolute",
        "FpuValueAtRoot": "1.0",
        "MovesLeftMaxEffect": "0.2",
        "MovesLeftThreshold": "0.0",
        "MovesLeftSlope": "0.007",
        "MovesLeftQuadraticFactor": "0.85",
        "MovesLeftScaledFactor": "0.15",
        "MovesLeftConstantFactor": "0.0",
        "SmartPruningFactor": "0",
        # KL-gain stop and root noise: hidden in lc0's help but honored over UCI. lc0 has
        # no seed option, so each puzzle gets a single noise draw.
        "MinimumKLDGainPerNode": "0.00005",
        "KLDGainAverageInterval": "100",
        "DirichletNoiseEpsilon": "0.1",
        "DirichletNoiseAlpha": "0.12",
    },
    "deployment": {},
    "prior_check": {"PolicyTemperature": "1.0", "SmartPruningFactor": "0"},
}

# lc0 writes castling as king-takes-rook (e1h1), Lichess solutions in standard UCI (e1g1)
CASTLE = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}


def norm_dict(d):
    """Castling keys to standard UCI. e1h1 is castling only if the king is on e1, in which
    case no e1g1 move exists."""
    return {(CASTLE[k] if k in CASTLE and CASTLE[k] not in d else k): v for k, v in d.items()}


def puzzle_move_lists(puzzles, pgn_by_id):
    """Per puzzle: the moves from the start position to the puzzle position s (the game's
    PGN, which ends one ply before s, plus the setup move Moves[0]) and m*."""
    out = []
    for p in puzzles.itertuples():
        game = chess.pgn.read_game(io.StringIO(pgn_by_id[p.PuzzleId]))
        board = game.board()
        moves = []
        for move in game.mainline_moves():
            moves.append(move.uci())
            board.push(move)
        assert board.board_fen() == chess.Board(p.FEN).board_fen(), p.PuzzleId
        setup, m_star = p.Moves.split(" ")[:2]
        out.append({"puzzle_id": p.PuzzleId, "uci_moves": moves + [setup], "m_star": m_star})
    return out


# =========================================================================
# Running the engine
# =========================================================================

# Per-move statistics with VerboseMoveStats; unvisited moves print dashes for WL/Q
STAT_RE = re.compile(
    r"info string ([a-h][1-8][a-h][1-8][qrbn]?)\s+\(\s*-?\d+\s*\)"
    r".*?N:\s*(\d+)"
    r".*?\(P:\s*([0-9.]+)%\)"
    r".*?\(WL:\s*(-?[0-9.]+|-\.-+)\)"
    r".*?\(Q:\s*(-?[0-9.]+|-\.-+)\)"
)


def _num(s):
    return None if s.startswith("-.") else float(s)


class Lc0Uci:
    """One lc0 process over UCI, one search thread."""

    def __init__(self, binary, weights, backend, minibatch, options):
        self.proc = subprocess.Popen([binary, f"--weights={weights}", f"--backend={backend}"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self._send("uci")
        self._read_until("uciok")
        for name, value in {"Threads": "1", "MinibatchSize": str(minibatch), "VerboseMoveStats": "true",
                            **options}.items():
            self._send(f"setoption name {name} value {value}")
        self._ready()

    def _send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, token):
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("lc0 terminated unexpectedly")
            if line.startswith("error"):
                # e.g. CUDA out of memory; lc0 then never answers, so stop instead of waiting
                raise RuntimeError(f"lc0: {line.strip()} (if out of memory, lower --workers)")
            lines.append(line.rstrip("\n"))
            if line.startswith(token):
                return lines

    def _ready(self):
        self._send("isready")
        self._read_until("readyok")

    def set_option(self, name, value):
        self._send(f"setoption name {name} value {value}")
        self._ready()

    def search(self, uci_moves, nodes):
        """Fresh-tree search; returns (bestmove, {move: {N, P, WL, Q}})."""
        self._send("ucinewgame")
        self._ready()
        self._send("position startpos moves " + " ".join(uci_moves))
        self._send(f"go nodes {nodes}")
        lines = self._read_until("bestmove")
        stats = {}
        for line in lines:
            m = STAT_RE.search(line)
            if m:
                stats[m.group(1)] = {"N": int(m.group(2)), "P": float(m.group(3)) / 100.0,
                                     "WL": _num(m.group(4)), "Q": _num(m.group(5))}
        return lines[-1].split()[1], stats

    def quit(self):
        try:
            self._send("quit")
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def _search_worker(positions, binary, weights, backend, minibatch, options, budgets, path):
    engine = Lc0Uci(binary, weights, backend, minibatch, options)
    current = None
    with open(path, "w") as out:
        for pos in positions:
            for budget in budgets:
                # lc0 can overshoot a small budget by up to a minibatch, so the minibatch is capped at the budget
                mb = min(minibatch, budget)
                if mb != current:
                    engine.set_option("MinibatchSize", mb)
                    current = mb
                bestmove, stats = engine.search(pos["uci_moves"], budget)
                out.write(json.dumps({
                    "PuzzleId": pos["puzzle_id"], "m_star": pos["m_star"], "budget": budget, "bestmove": bestmove,
                    "visits": {mv: s["N"] for mv, s in stats.items()},
                    "prior": {mv: s["P"] for mv, s in stats.items()},
                    "q": {mv: s["Q"] for mv, s in stats.items() if s["N"] > 0},
                }) + "\n")
    engine.quit()


def run_search(positions, experiment, budgets, work_dir, lc0_binary, weights, backend, workers=8, minibatch=256):
    """Search every position at every budget with `workers` engine processes (each with its
    own lc0 on the same GPU). Returns one row per (puzzle, budget): PuzzleId, m_star, budget,
    bestmove, and per move the root visits, prior and q (mean value, visited moves only).
    The workers stream their results to part files in `work_dir`."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    parts = [work_dir / f"{experiment}.part{w}" for w in range(workers)]
    procs = [mp.Process(target=_search_worker, args=(positions[w::workers], lc0_binary, weights, backend, minibatch,
                                                      SEARCH_SETTINGS[experiment], budgets, parts[w]))
             for w in range(workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode != 0 for p in procs):
        raise RuntimeError("an engine worker failed")
    rows = []
    for part in parts:
        rows += [json.loads(line) for line in part.read_text().splitlines()]
        part.unlink()
    return pd.DataFrame(rows)


# =========================================================================
# The penultimate-layer network
# =========================================================================

def build_penultimate_policy_network(src="lc0-original.onnx", dst="lc0-penultimate-policy.onnx"):
    """ONNX network whose policy head reads the logit lens at index 14, while the value and
    moves-left heads keep the full 15-layer path.

    The lens branch replicates LeelaLogitLens.forward(layer_idx=14) (zero the entire
    encoder-14 attention and FFN contributions, keep DeepNorm alpha scaling and LN
    scaling, zero the LN biases):

        h13 = /encoder13/ln2
        z0  = h13 * alpha                      (reuses /encoder14/alpha*input/w)
        z1  = LayerNorm(z0; scale=ln1.scale, bias=0)
        z2  = z1 * alpha                       (reuses /encoder14/alpha*out1/w)
        z3  = LayerNorm(z2; scale=ln2.scale, bias=0)
        policy = policy_head(z3)               (weights shared with the original)

    The original policy-head nodes are removed; /output/wdl and /output/mlh are untouched.
    """
    h13, final = "/encoder13/ln2", "/encoder14/ln2"
    model = onnx.load(src)
    graph = model.graph
    producer = {out: node for node in graph.node for out in node.output}
    init_names = {i.name for i in graph.initializer}

    # The policy head: ancestors of /output/policy strictly downstream of the final layer
    policy_nodes, seen, stack = [], set(), [producer["/output/policy"]]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        policy_nodes.append(node)
        stack += [producer[i] for i in node.input if i != final and i not in init_names and i in producer]
    policy_outputs = {out for n in policy_nodes for out in n.output}
    for node in graph.node:
        if id(node) not in seen:
            assert not set(node.input) & policy_outputs, f"{node.name} consumes a policy-head tensor"

    def ln_eps(name):
        return next((a.f for a in producer[name].attribute if a.name == "epsilon"), 1e-5)

    graph.initializer.append(numpy_helper.from_array(np.zeros(768, dtype=np.float32), "/l13/zero_bias"))
    branch = [
        helper.make_node("Mul", [h13, "/encoder14/alpha*input/w"], ["/l13/z0"], name="/l13/alpha_in"),
        helper.make_node("LayerNormalization", ["/l13/z0", "/encoder14/ln1/w/scale", "/l13/zero_bias"],
                         ["/l13/z1"], name="/l13/ln1", epsilon=ln_eps("/encoder14/ln1")),
        helper.make_node("Mul", ["/l13/z1", "/encoder14/alpha*out1/w"], ["/l13/z2"], name="/l13/alpha_out"),
        helper.make_node("LayerNormalization", ["/l13/z2", "/encoder14/ln2/w/scale", "/l13/zero_bias"],
                         ["/l13/z3"], name="/l13/ln2", epsilon=ln_eps("/encoder14/ln2")),
    ]

    def remap(t):
        if t == final:
            return "/l13/z3"
        return "/l13" + t if t in policy_outputs else t

    head = []
    for node in [n for n in graph.node if id(n) in seen]:  # in the original topological order
        new = helper.make_node(node.op_type, [remap(i) for i in node.input],
                               ["/output/policy" if o == "/output/policy" else "/l13" + o for o in node.output],
                               name="/l13" + (node.name or node.output[0]))
        new.attribute.extend(node.attribute)
        head.append(new)
    keep = [n for n in graph.node if id(n) not in seen]
    del graph.node[:]
    graph.node.extend(keep + branch + head)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, dst)


def wrap_for_lc0(lc0_binary, onnx_path, pb_path):
    """Wrap an ONNX network as an lc0 network file (run with an ONNX backend, e.g. onnx-cuda).
    lc0's defaults (classical 112-plane input and policy, WDL value) fit this network."""
    subprocess.run([lc0_binary, "onnx2leela", f"--input={onnx_path}", f"--output={pb_path}",
                    "--onnx-input=/input/planes", "--onnx-output-policy=/output/policy",
                    "--onnx-output-wdl=/output/wdl", "--onnx-output-mlh=/output/mlh"], check=True)


# =========================================================================
# Analysis
# =========================================================================

@torch.no_grad()
def reference_policies(positions, model_path, device="cuda", batch_size=64):
    """Our own implementation of the two policies the engine uses as priors, temperature 1:
    {puzzle_id: {"final": {move: p}, "penultimate": {move: p}}} (logit lens index 14)."""
    lens = LeelaLogitLens(Lc0sight(model_path, device=device))
    out = {}
    for start in tqdm(range(0, len(positions), batch_size), desc="reference policies"):
        batch = positions[start:start + batch_size]
        boards = [LeelaBoard.from_uci(p["uci_moves"]) for p in batch]
        full = lens.forward(boards, layer_idx=None, return_policy_as_dict=True)
        pen = lens.forward(boards, layer_idx=14, return_policy_as_dict=True)
        for pos, f, q in zip(batch, full, pen):
            out[pos["puzzle_id"]] = {"final": norm_dict({m: float(p) for m, p in f["policy_as_dict"].items()}),
                                     "penultimate": norm_dict({m: float(p) for m, p in q["policy_as_dict"].items()})}
    return out


def cross_entropy(target, policy):
    return -sum(t * math.log(max(policy.get(mv, 0.0), 1e-12)) for mv, t in target.items() if t > 0)


def training_target_table(runs, references):
    """One row per puzzle: the training target's visit distribution against the final and the
    penultimate layer's policy. runs: rows of training_target.pkl for one puzzle set."""
    rows = []
    for r in runs.itertuples():
        ref = references[r.PuzzleId]
        visits = norm_dict(r.visits)
        total = sum(visits.values())
        target = {mv: n / total for mv, n in visits.items()}
        q = norm_dict(r.q)
        m_star = r.m_star
        target_top = max(target, key=target.get)
        rows.append({
            "PuzzleId": r.PuzzleId,
            "visits_at_stop": total,
            "target_m_star": target.get(m_star, 0.0),
            "target_top_is_m_star": target_top == m_star,
            "q_m_star": q.get(m_star),
            "m_star_highest_q": bool(q) and max(q, key=q.get) == m_star,
            "final_m_star": ref["final"].get(m_star, 0.0),
            "penultimate_m_star": ref["penultimate"].get(m_star, 0.0),
            "penultimate_top_agrees": max(ref["penultimate"], key=ref["penultimate"].get) == target_top,
            "ce_final": cross_entropy(target, ref["final"]),
            "ce_penultimate": cross_entropy(target, ref["penultimate"]),
        })
    return pd.DataFrame(rows)


def prior_check_table(runs, references, network):
    """One row per puzzle: whether the engine's prior and ours have the same top move, their
    largest probability difference, and the gap between our two most likely moves.
    runs: rows of prior_check.pkl for one engine setup and puzzle set; network: "final" or
    "penultimate", the policy of ours to compare with."""
    rows = []
    for r in runs.itertuples():
        engine = norm_dict(r.prior)
        ours = references[r.PuzzleId][network]
        top2 = sorted(ours.values(), reverse=True)[:2]
        rows.append({"PuzzleId": r.PuzzleId,
                     "same_top_move": max(engine, key=engine.get) == max(ours, key=ours.get),
                     "max_abs_diff": max(abs(engine.get(mv, 0.0) - p) for mv, p in ours.items()),
                     "our_top2_gap": top2[0] - top2[1] if len(top2) == 2 else 1.0})
    return pd.DataFrame(rows)


def deployment_table(runs):
    """Puzzle x budget: whether the engine plays m*. runs: rows of deployment.pkl for one
    network and puzzle set."""
    return runs.assign(solved=runs.bestmove == runs.m_star).pivot(index="PuzzleId", columns="budget", values="solved")


def stockfish_scores(positions, moves, stockfish_path, depth=22):
    """Stockfish's score (centipawns, mate as +-10,000) of `moves[puzzle_id]` at the puzzle
    position, from the mover's side."""
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 4, "Hash": 256})
    out = {}
    for pos in positions:
        board = chess.Board()
        for mv in pos["uci_moves"]:
            board.push_uci(mv)
        info = engine.analyse(board, chess.engine.Limit(depth=depth),
                              root_moves=[chess.Move.from_uci(moves[pos["puzzle_id"]])])
        out[pos["puzzle_id"]] = info["score"].pov(board.turn).score(mate_score=10_000)
    engine.quit()
    return out
