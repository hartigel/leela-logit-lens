"""
paper_numbers.py

The computations behind numbers that the paper states in its text, called by
notebooks/paper_numbers.ipynb, which compares them with the paper. One section
per paper item:

  Section 3.2  the forgotten puzzles: forgotten_set_statistics
  Appendix L   presence and necessity of look-ahead: lookahead_necessity, cut_rates
  Appendix M   value head evaluation: value_head_expansion, stockfish_move_evals,
               win_decomposition
  Appendix O   early-layer steering: lens_trajectory
  Appendix O   concepts versus move types: move_type_deltas, move_types, within_position_auc

The transfer of the selected steering setting to the forgotten set uses
evaluate_steered from tools/concept_steering.py directly.
"""

import contextlib
import multiprocessing as mp
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from leela_interp import Lc0Model, Lc0sight, LeelaBoard
from leela_logit_lens import LeelaLogitLens
from leela_logit_lens.tools.board_encoding import clean_board
from leela_logit_lens.tools.concept_spec import (MINE_OPPONENT_CONCEPT_KEYS, convert_to_mine_opponent_perspective,
                                                 extract_concept_values)
from leela_logit_lens.tools.evaluate_concepts import (StockfishEvaluator, calculate_concept_deltas,
                                                      evaluate_single_move_worker, init_stockfish_worker)
from leela_logit_lens.tools.puzzle_features import involves_sacrifice


# =========================================================================
# Section 3.2: the forgotten puzzles
# =========================================================================
#
# The characterisation of the forgotten puzzles, one row per puzzle
# (m* = the solution's first move, m_hat = the full model's top move at the
# puzzle position s):
#
#   sacrifice        along the PV, at some player decision point (after an
#                    opponent reply) the player's material balance (1/3/3/5/9)
#                    dips below its value at s
#   check / capture  m* gives check / captures
#   quiet m_hat      m_hat is neither a capture nor a check
#   mate             "mate" in the Lichess themes (mateIn2 recorded too)
#   value prefers m* the model's value head gives the player a higher win
#                    probability after m* than after m_hat
#   after last MHA   m* is top-1 when the policy is read out after the last
#                    block's attention sublayer (only the final FFN ablated)
#
# The last two run the model on real game history (PGN + Moves[0]).
# notebooks/paper_numbers.ipynb turns the table into the shares in the text.

def position_stats(puzzles):
    rows = []
    for p in puzzles.itertuples():
        moves = p.Moves.split(" ")
        board = chess.Board(p.FEN)
        board.push_uci(moves[0])
        m_star = chess.Move.from_uci(moves[1])
        m_hat = chess.Move.from_uci(p.full_model_moves[0])
        rows.append({
            "sacrifice": involves_sacrifice(p.FEN, moves),
            "m_star_check": board.gives_check(m_star),
            "m_star_capture": board.is_capture(m_star),
            "m_hat_quiet": not board.is_capture(m_hat) and not board.gives_check(m_hat),
            "mate": "mate" in p.Themes,
            "mate_in_2": "mateIn2" in p.Themes,
        })
    return pd.DataFrame(rows, index=puzzles.index)


def boards_at_s(puzzles, pgn_by_id):
    boards = []
    for p in puzzles.itertuples():
        board = LeelaBoard.from_pgn(pgn_by_id[p.PuzzleId])
        board.push_uci(p.Moves.split(" ")[0])
        boards.append(board)
    return boards


@torch.no_grad()
def model_stats(puzzles, pgn_by_id, model_path, device, batch_size):
    plain = Lc0Model(model_path, device=device)
    lens = LeelaLogitLens(Lc0sight(str(model_path), device=device))
    value_prefers, after_mha = [], []
    for start in tqdm(range(0, len(puzzles), batch_size)):
        batch = puzzles.iloc[start:start + batch_size]
        win = {}
        for label, move_of in [("m_star", lambda p: p.Moves.split(" ")[1]),
                               ("m_hat", lambda p: p.full_model_moves[0])]:
            boards = boards_at_s(batch, pgn_by_id)
            for board, p in zip(boards, batch.itertuples()):
                board.push_uci(move_of(p))
            _, wdl, _ = plain.batch_play(boards, return_probs=True)
            # WDL is from the side to move after the move (the opponent), so
            # the player's win probability is the opponent's loss probability.
            win[label] = wdl[:, 2].float().cpu().numpy()
        value_prefers.extend(win["m_star"] > win["m_hat"])

        results = lens.forward_advanced(boards_at_s(batch, pgn_by_id), layer_idx=14,
                                        project_after_attention=True, output="policy",
                                        return_policy_as_dict=True)
        for result, p in zip(results, batch.itertuples()):
            top_move = max(result["policy_as_dict"].items(), key=lambda x: x[1])[0]
            after_mha.append(top_move == p.Moves.split(" ")[1])
    return pd.DataFrame({"value_prefers_m_star": value_prefers, "m_star_top1_after_last_mha": after_mha},
                        index=puzzles.index)


def forgotten_set_statistics(puzzles, pgn_by_id, model_path, device="cuda", batch_size=256):
    """One row per puzzle (PuzzleId and the features above)."""
    stats = position_stats(puzzles).join(model_stats(puzzles, pgn_by_id, model_path, device, batch_size))
    stats.insert(0, "PuzzleId", puzzles.PuzzleId.values)
    return stats


# =========================================================================
# Appendix L: presence and necessity of look-ahead
# =========================================================================
#
# How often does cutting the look-ahead attention entries remove the correct
# move m* from the top of the policy at the penultimate layer (lens K=14)?
#
#   Entry:     query = the first move's target square, key = the third move's
#              target square, in L12H12 (as in Fig 5b) and in L13H3.
#   Cuts:      the L12H12 entry; all other 4,095 entries of L12H12; the most-
#              attended other entry of L12H12; both entries; each head's most-
#              attended other entry (control for both).
#   Presence:  look-ahead counts as present if patching the third move's target
#              square (stored Fig 5a effects, strongest layer, full model) lowers
#              m*'s log-odds by more than the 95th percentile of the same patch
#              on a random square that is neither on the principal variation nor
#              corrupted. Defined on the Fig 5a patching set (valid corruption,
#              overlap excluded).
#
# The rates in the text are shares of the puzzles with m* on top at K=14 without
# any cut (and with presence). Interventions are PyTorch forward hooks on the
# attention softmax, so the production logit lens does the readout.

LOOKAHEAD_READOUT = 14
LOOKAHEAD_HEADS = {"L12H12": (12, 12), "L13H3": (13, 3)}
# condition -> list of (head, key), key "third" or "top_other"; None = every other entry of L12H12
LOOKAHEAD_CUTS = {
    "clean": [],
    "L12H12_entry": [("L12H12", "third")],
    "L12H12_others": None,
    "L12H12_top_other": [("L12H12", "top_other")],
    "both_entries": [("L12H12", "third"), ("L13H3", "third")],
    "both_top_other": [("L12H12", "top_other"), ("L13H3", "top_other")],
}


@contextlib.contextmanager
def hook(module, fn):
    handle = module.register_forward_hook(fn)
    try:
        yield
    finally:
        handle.remove()


def readout_probs(lens, boards, layer_idx):
    res = lens.forward(boards, layer_idx=layer_idx, output="policy", return_probs=True)
    return torch.stack([r["policy"] for r in res]).float().cpu()


def attention_hook(head, first, key, keep_only):
    """Zero entry [query=first, key] of `head`, or (keep_only) every other entry."""
    def fn(module, inputs, output):
        out = output.clone()
        rows = torch.arange(out.shape[0])
        if keep_only:
            kept = out[rows, head, first, key].clone()
            out[:, head] = 0
            out[rows, head, first, key] = kept
        else:
            out[rows, head, first, key] = 0
        return out
    return fn


def capture_attention_row(store, name, head, first):
    """Save the attention row of `head` for query `first` (64 key weights per board)."""
    def fn(module, inputs, output):
        store[name] = output[torch.arange(output.shape[0]), head, first].detach().float().cpu()
    return fn


def pv_squares(pv):
    return {m[0:2] for m in pv} | {m[2:4] for m in pv}


def corrupted_squares(board, corrupted_fen):
    cor = chess.Board(corrupted_fen)
    return {chess.SQUARE_NAMES[s] for s in chess.SQUARES
            if board.pc_board.piece_at(s) != cor.piece_at(s)}


def overlap_excluded(pv, patch_sq):
    """Fig 5a's exclusion: corrupted squares, first target and later targets must not overlap."""
    first = {pv[0][2:4]}
    later = {m[2:4] for m in pv[2:]}
    return bool(patch_sq & first or patch_sq & later or first & later)


def log_odds(p):
    p = p.clamp(1e-7, 1 - 1e-7)
    return torch.log(p / (1 - p))


def lookahead_necessity(puzzles, corruptions, pgn_by_id, patching_dir, model_path,
                        device="cpu", batch_size=64, seed=0):
    """One row per forgotten puzzle: whether m* is on top at K=14 and its log-odds,
    without any cut ("clean") and after each cut in LOOKAHEAD_CUTS, plus the presence flag.

    puzzles: the forgotten set; corruptions: the forgotten set with corruptions
    (Fig 5a); pgn_by_id: PuzzleId -> game PGN; patching_dir: the stored Fig 5a
    patching results (puzzle_ids.txt, residual_stream_results.pt); seed: for the
    random control squares.
    """
    rng = np.random.default_rng(seed)
    model = Lc0sight(model_path, device=device)
    lens = LeelaLogitLens(model)
    raw = model._model._lc0_model
    modules = {name: getattr(raw, f"encoder{layer}/mha/QK/softmax") for name, (layer, _) in LOOKAHEAD_HEADS.items()}
    corr = corruptions.set_index("PuzzleId")["corrupted_fen"]

    rows = []
    for start in tqdm(range(0, len(puzzles), batch_size), desc="batches"):
        batch = puzzles.iloc[start:start + batch_size]
        boards = [clean_board(p, "history", pgn_by_id[p["PuzzleId"]]) for _, p in batch.iterrows()]
        pvs = list(batch["principal_variation"])
        m_star = torch.tensor([b.batch_uci2idx([pv[0]])[0] for b, pv in zip(boards, pvs)])
        first = torch.tensor([b.sq2idx(pv[0][2:4]) for b, pv in zip(boards, pvs)])
        third = torch.tensor([b.sq2idx(pv[2][2:4]) for b, pv in zip(boards, pvs)])
        idx = torch.arange(len(boards))
        rec = [{"PuzzleId": p, "third_sq": int(t)} for p, t in zip(batch["PuzzleId"], third.tolist())]

        # Each head's attention row for the first move's target; the control key is the
        # most-attended key other than the third move's target
        att = {}
        with contextlib.ExitStack() as stack, torch.no_grad():
            for name, (_, head) in LOOKAHEAD_HEADS.items():
                stack.enter_context(hook(modules[name], capture_attention_row(att, name, head, first)))
            readout_probs(lens, boards, 15)
        keys = {}
        for name in LOOKAHEAD_HEADS:
            others = att[name].clone()
            others[idx, third] = -1.0
            keys[name] = {"third": third, "top_other": others.argmax(dim=1)}

        for cond, cuts in LOOKAHEAD_CUTS.items():
            with contextlib.ExitStack() as stack, torch.no_grad():
                if cuts is None:
                    stack.enter_context(hook(modules["L12H12"], attention_hook(LOOKAHEAD_HEADS["L12H12"][1], first, third, keep_only=True)))
                else:
                    for name, key in cuts:
                        stack.enter_context(hook(modules[name], attention_hook(LOOKAHEAD_HEADS[name][1], first, keys[name][key], keep_only=False)))
                probs = readout_probs(lens, boards, LOOKAHEAD_READOUT)
            top = (probs.argmax(dim=1) == m_star).tolist()
            lo = log_odds(probs[idx, m_star]).tolist()
            for r, t, l in zip(rec, top, lo):
                r[cond] = t
                r[f"{cond}_lo"] = l

        # Fig 5a patching set and a random control square for each of its puzzles
        for r, b, (_, p) in zip(rec, boards, batch.iterrows()):
            pid = p["PuzzleId"]
            if pid not in corr.index:
                continue
            csq = corrupted_squares(b, corr[pid])
            if overlap_excluded(p["principal_variation"], csq):
                continue
            free = [s for s in chess.SQUARE_NAMES if s not in pv_squares(p["principal_variation"]) and s not in csq]
            r["in_patching_set"] = True
            r["random_sq"] = b.sq2idx(free[rng.integers(len(free))])
        rows += rec

    df = pd.DataFrame(rows)
    if "in_patching_set" not in df:
        df["in_patching_set"] = False
    df["in_patching_set"] = df["in_patching_set"].eq(True)
    df["present"] = presence(df, patching_dir)
    return df


def presence(df, patching_dir):
    """Strongest-layer drop of m*'s log-odds when patching the third move's target, beyond the
    95th percentile of the same drop for the random control square (stored Fig 5a effects)."""
    ids = Path(patching_dir, "puzzle_ids.txt").read_text().split()
    effects = torch.load(Path(patching_dir, "residual_stream_results.pt"), map_location="cpu")
    pos = {p: i for i, p in enumerate(ids)}
    sub = df[df["in_patching_set"]]
    rows = torch.tensor([pos[p] for p in sub["PuzzleId"]])
    drop_third = (-effects[rows, :, torch.tensor(sub["third_sq"].values)]).amax(dim=1).numpy()
    drop_random = (-effects[rows, :, torch.tensor(sub["random_sq"].astype(int).values)]).amax(dim=1).numpy()
    present = pd.Series(False, index=df.index)
    present[sub.index] = drop_third > np.percentile(drop_random, 95)
    return present


def cut_rates(df, conds):
    """For each cut: share of puzzles where m* leaves the top, and where its log-odds drop by more than 1."""
    return pd.DataFrame({
        "m* off the top": [(~df[c].astype(bool)).mean() for c in conds],
        "log-odds drop > 1": [(df["clean_lo"] - df[f"{c}_lo"] > 1).mean() for c in conds],
    }, index=conds)


# =========================================================================
# Appendix M: value head evaluation
# =========================================================================
#
# The value head at the puzzle position s against its own one-ply expansion
# (deployment model, real game history; the position after a move m is the game
# history with m appended):
#
#   direct    value-head (win, draw, loss) at s, side to move
#   after m   value-head (win, draw, loss) of the position after m, flipped to
#             the mover's side (the head speaks for the side to move there)
#   pi        final-layer policy at s: plain softmax over legal moves (no search
#             temperature)
#   expanded  sum_m pi(m) * after(m), componentwise
#
# For the forgotten puzzles, the expansion's win component is split by what
# Stockfish 17.1 says each legal move leads to (depth 12, MultiPV over all legal
# moves, mover's side, in pawns; mates count as decisive):
#
#   solution         the solution move m*
#   drawing          -0.5 <= eval <= +0.5
#   player edge      +0.5 <  eval <  +2
#   opponent edge    -2   <  eval <  -0.5
#   losing           eval <= -2, or mated
#   another winning  eval >= +2, or mating (moves other than m*)

def puzzle_position(pgn, moves):
    board = LeelaBoard.from_pgn(pgn)
    board.push_uci(moves.split(" ")[0])
    return board


@torch.no_grad()
def value_wdl(model, boards, batch_size):
    """Value-head (win, draw, loss) for each board, side to move."""
    out = []
    for i in range(0, len(boards), batch_size):
        _, wdl, *_ = model(model.make_inputs(boards[i:i + batch_size]))
        out.append(wdl.float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def value_head_expansion(puzzles, pgn_by_id, model_path, device="cuda", batch_size=2048, chunk=256):
    """Returns (per_puzzle, per_move).

    per_puzzle: PuzzleId, m_star, direct_{w,d,l}, expanded_{w,d,l}, after_mstar_{w,d,l}, pi_mstar.
    per_move: PuzzleId, move, pi, after_{w,d,l} for every legal move at s.
    """
    model = Lc0Model(model_path, device=device)
    rows, moves_out = [], []
    for start in tqdm(range(0, len(puzzles), chunk), desc="value head"):
        batch = puzzles.iloc[start:start + chunk]
        roots = [puzzle_position(pgn_by_id[p.PuzzleId], p.Moves) for p in batch.itertuples()]
        policy, wdl_root, *_ = model.batch_play(roots, return_probs=True)
        policy, wdl_root = policy.float().cpu().numpy(), wdl_root.float().cpu().numpy()

        children, owner, ucis = [], [], []
        for j, board in enumerate(roots):
            for move in board.pc_board.legal_moves:
                child = board.copy()
                child.push(move)
                children.append(child)
                owner.append(j)
                ucis.append(move.uci())
        after = value_wdl(model, children, batch_size)[:, ::-1]  # (loss, draw, win) -> mover's (win, draw, loss)
        owner = np.array(owner)

        for j, p in enumerate(batch.itertuples()):
            idx = np.flatnonzero(owner == j)
            legal_idx, legal_uci = model.legal_moves(roots[j])
            pi = dict(zip(legal_uci, policy[j][legal_idx]))
            pi_vec = np.array([pi[ucis[i]] for i in idx])
            by_uci = {ucis[i]: after[i] for i in idx}
            m_star = p.Moves.split(" ")[1]
            expanded = pi_vec @ after[idx]
            rows.append({
                "PuzzleId": p.PuzzleId, "m_star": m_star,
                **{f"direct_{c}": float(v) for c, v in zip("wdl", wdl_root[j])},
                **{f"expanded_{c}": float(v) for c, v in zip("wdl", expanded)},
                **{f"after_mstar_{c}": float(v) for c, v in zip("wdl", by_uci[m_star])},
                "pi_mstar": float(pi[m_star]),
            })
            moves_out += [(p.PuzzleId, ucis[i], float(pi[ucis[i]]), *map(float, after[i])) for i in idx]
    return (pd.DataFrame(rows),
            pd.DataFrame(moves_out, columns=["PuzzleId", "move", "pi", "after_w", "after_d", "after_l"]))


class StockfishMultiPV:
    """Stockfish over a raw UCI pipe, one thread, scoring every legal move (MultiPV = all)."""

    def __init__(self, path):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self._send("uci")
        self._wait("uciok", 30.0)
        self._send("setoption name Threads value 1")
        self._send("setoption name Hash value 64")
        self._send("isready")
        self._wait("readyok", 30.0)

    def _send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def _wait(self, target, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None:
                raise RuntimeError("stockfish died")
            line = self.p.stdout.readline().strip()
            if target in line:
                return line
        raise TimeoutError(target)

    def all_moves(self, fen, depth, timeout=600.0):
        """{move: (cp, mate)} from the side to move, one of the two None."""
        n = chess.Board(fen).legal_moves.count()
        self._send("ucinewgame")
        self._send(f"setoption name MultiPV value {n}")
        self._send("position fen " + fen)
        self._send("isready")
        self._wait("readyok")
        self._send(f"go depth {depth}")
        best = {}
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None:
                raise RuntimeError("stockfish died")
            line = self.p.stdout.readline().strip()
            if line.startswith("bestmove"):
                return {move: score for move, score in best.values()}
            if not line.startswith("info ") or " multipv " not in line or " pv " not in line or " score " not in line:
                continue
            tok = line.split()
            try:
                idx = int(tok[tok.index("multipv") + 1])
                si = tok.index("score")
                kind, val = tok[si + 1], int(tok[si + 2])
                move = tok[tok.index("pv") + 1]
            except (ValueError, IndexError):
                continue
            best[idx] = (move, (val if kind == "cp" else None, val if kind == "mate" else None))
        raise TimeoutError("go")

    def close(self):
        try:
            self._send("quit")
            self.p.terminate()
        except Exception:
            self.p.kill()


# Stockfish process of a pool worker, created on first use and reused for its puzzles
_multipv_engine = None


def _stockfish_puzzle(task):
    global _multipv_engine
    puzzle_id, fen, setup_move, stockfish_path, depth = task
    board = chess.Board(fen)
    board.push_uci(setup_move)
    for attempt in range(3):
        try:
            if _multipv_engine is None:
                _multipv_engine = StockfishMultiPV(stockfish_path)
            return puzzle_id, _multipv_engine.all_moves(board.fen(), depth)
        except Exception:
            try:
                _multipv_engine.close()
            except Exception:
                pass
            _multipv_engine = None
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"Stockfish failed three times on {puzzle_id}")


def stockfish_move_evals(puzzles, stockfish_path, depth=12, workers=None):
    """One row per (puzzle, legal move at s): PuzzleId, move, cp, mate (Stockfish 17.1, mover's side)."""
    tasks = [(p.PuzzleId, p.FEN, p.Moves.split()[0], stockfish_path, depth) for p in puzzles.itertuples()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers or mp.cpu_count()) as ex:
        for puzzle_id, moves in tqdm(ex.map(_stockfish_puzzle, tasks, chunksize=8), total=len(tasks), desc="Stockfish"):
            rows += [(puzzle_id, m, cp, mate) for m, (cp, mate) in moves.items()]
    return pd.DataFrame(rows, columns=["PuzzleId", "move", "cp", "mate"])


WIN_BANDS = ["solution", "drawing", "player edge", "opponent edge", "losing", "another winning"]


def stockfish_band(cp, mate):
    if mate is not None and not pd.isna(mate):
        return "another winning" if mate > 0 else "losing"
    p = cp / 100
    if -0.5 <= p <= 0.5:
        return "drawing"
    if 0.5 < p < 2:
        return "player edge"
    if -2 < p < -0.5:
        return "opponent edge"
    return "losing" if p <= -2 else "another winning"


def win_decomposition(per_puzzle, per_move, sf_evals):
    """The expansion's win component split by Stockfish band (forgotten puzzles).

    Per band: policy mass = mean over puzzles of the band's summed pi; contribution =
    mean over puzzles of the band's summed pi * P(win after); win after = their ratio,
    the policy-weighted mean within the band. Contributions sum to the mean expanded
    win component.
    """
    sf = sf_evals.assign(band=[stockfish_band(c, m) for c, m in zip(sf_evals.cp, sf_evals.mate)])
    d = per_move[["PuzzleId", "move", "pi", "after_w"]].merge(sf[["PuzzleId", "move", "band"]], on=["PuzzleId", "move"], how="left")
    m_star = per_puzzle.set_index("PuzzleId").m_star
    d.loc[d.move.values == d.PuzzleId.map(m_star).values, "band"] = "solution"
    complete = d.groupby("PuzzleId").band.apply(lambda b: b.notna().all())
    d = d[d.PuzzleId.isin(complete[complete].index)]
    n = d.PuzzleId.nunique()
    d["contrib"] = d.pi * d.after_w
    per = d.groupby("band")[["pi", "contrib"]].sum().reindex(WIN_BANDS, fill_value=0.0)
    table = pd.DataFrame({"policy_mass": per.pi / n, "win_after": per.contrib / per.pi.clip(lower=1e-12),
                          "contribution": per.contrib / n})
    table["share"] = table.contribution / table.contribution.sum()
    return table


# =========================================================================
# Appendix O: early-layer steering
# =========================================================================
#
# How does steering at an early layer recover forgotten puzzles? Read the
# probability of the correct move m* with the logit lens at every index K after
# the steering layer, without and with steering.
# Steering is applied exactly as in the sweep (scripts/concept_steering.py):
# alpha * v / |v| added at encoder{l}/ln2 on every square, alpha = strength x the
# layer's mean residual norm.

def readout(lens, boards, k, m_idx):
    res = lens.forward(boards, layer_idx=None if k == 15 else k, output="policy", return_probs=True)
    probs = torch.stack([r["policy"] for r in res]).float().cpu()
    p = probs[torch.arange(len(boards)), m_idx]
    top = probs.argmax(dim=1) == m_idx
    return p.numpy(), top.numpy()


@torch.no_grad()
def lens_trajectory(puzzles, steering_vector, layer, alpha, model_path, device="cpu", batch_size=64):
    """One row per (puzzle, condition, K): P(m*) and whether m* is on top, for
    condition "none" and "steered" and every K after the steering layer.

    puzzles: Lichess puzzles with PGN and Moves (the puzzle position is the
    game plus Moves[0]); alpha: strength x the layer's mean residual norm.
    """
    model = Lc0sight(model_path, device=device)
    lens = LeelaLogitLens(model)
    raw = model._model._lc0_model
    boards, m_idx = [], []
    for _, row in puzzles.iterrows():
        b = LeelaBoard.from_pgn(row["PGN"])
        moves = row["Moves"].split()
        b.push_uci(moves[0])
        boards.append(b)
        m_idx.append(b.batch_uci2idx([moves[1]])[0])
    m_idx = torch.tensor(m_idx)
    v_hat = (steering_vector / steering_vector.norm()).reshape(1, -1)

    # Readouts before the steering point are skipped, since the hook would act downstream of them
    rows = []
    for name in ["none", "steered"]:
        handle = None
        if name == "steered":
            handle = getattr(raw, f"encoder{layer}/ln2").register_forward_hook(
                lambda m, i, o: o + alpha * v_hat.to(o.device, o.dtype))
        try:
            for k in range(layer + 1, 16):
                for start in tqdm(range(0, len(boards), batch_size), desc=f"{name} K={k}", leave=False):
                    p, top = readout(lens, boards[start:start + batch_size], k, m_idx[start:start + batch_size])
                    for j, (pj, tj) in enumerate(zip(p, top)):
                        rows.append({"PuzzleId": puzzles.PuzzleId.iloc[start + j], "condition": name, "K": k,
                                     "p_m_star": float(pj), "m_star_top": bool(tj)})
        finally:
            if handle is not None:
                handle.remove()
    return pd.DataFrame(rows)


# =========================================================================
# Appendix O: concepts versus move types
# =========================================================================
#
# How well does a concept's change delta c separate moves of one type from the
# other candidate moves in the same position?
#
# Candidates per puzzle position s: the solution's first move m*, the full
# model's top move and its eight most probable moves (deployment model, real
# game history). For each candidate, the change of every Stockfish concept,
# delta c = c(s after the move) - c(s), from the modified Stockfish 8 in the
# mine/opponent perspective of the side to move at s, as in the concept
# preference analysis (scripts/evaluate_concepts.py). This runs Stockfish on
# every candidate and is the slowest computation in this file.
#
# Move types per candidate move: capture, check, quiet (neither), and sacrifice
# (static exchange evaluation below zero, piece values 100/320/330/500/900).
# For each concept and move type, the within-position AUC is the probability
# that a move of that type has the larger delta c than a candidate of another
# type (ties count half), averaged over the positions that have both.

CANDIDATE_TOP_K = 8


@torch.no_grad()
def move_candidates(puzzles, pgn_by_id, model_path, device, batch_size):
    """Per puzzle: (board at s, m*, top move, {candidate: policy probability})."""
    model = Lc0Model(model_path, device=device)
    out = []
    for start in tqdm(range(0, len(puzzles), batch_size), desc="policy"):
        batch = puzzles.iloc[start:start + batch_size]
        boards = [clean_board(p, "history", pgn_by_id[p["PuzzleId"]]) for _, p in batch.iterrows()]
        policy, _, _ = model.batch_play(boards, return_probs=True)
        for board, pol, (_, p) in zip(boards, policy, batch.iterrows()):
            probs = model.policy_as_dict(board, pol.float().cpu())
            ranked = sorted(probs, key=probs.get, reverse=True)
            m_star = p["principal_variation"][0]
            cand = {m_star, ranked[0]} | set(ranked[:CANDIDATE_TOP_K])
            out.append((board.pc_board, m_star, ranked[0], {m: probs[m] for m in sorted(cand)}))
    return out


def initial_concepts(stockfish, stockfish_path, board):
    """Concepts at s; pawnless positions get a fresh process, as in evaluate_single_move_worker."""
    if board.pawns:
        raw = stockfish.evaluate_position(board.fen())
    else:
        fresh = StockfishEvaluator(stockfish_path)
        raw = fresh.evaluate_position(board.fen())
        fresh.close()
    return convert_to_mine_opponent_perspective(extract_concept_values(raw), board.turn == chess.WHITE)


def move_type_deltas(puzzles, pgn_by_id, model_path, stockfish_path, device="cpu", batch_size=256, workers=None):
    """One row per (puzzle, candidate move): the position (FEN of s), the move, its policy
    probability, whether it is m* or the top move, and one column per concept delta."""
    cands = move_candidates(puzzles, pgn_by_id, model_path, device, batch_size)
    jobs = [(m, board.fen(), stockfish_path, board.turn == chess.WHITE)
            for board, _, _, probs in cands for m in probs]
    with ProcessPoolExecutor(max_workers=workers or mp.cpu_count(), initializer=init_stockfish_worker,
                             initargs=(stockfish_path,)) as executor:
        move_concepts = list(tqdm(executor.map(evaluate_single_move_worker, jobs, chunksize=64),
                                  total=len(jobs), desc="Stockfish"))

    stockfish = StockfishEvaluator(stockfish_path)
    rows, i = [], 0
    for pid, (board, m_star, m_hat, probs) in tqdm(zip(puzzles["PuzzleId"], cands), total=len(cands), desc="deltas"):
        after = dict(move_concepts[i:i + len(probs)])
        i += len(probs)
        deltas = calculate_concept_deltas(initial_concepts(stockfish, stockfish_path, board), after)
        for m, p in probs.items():
            rows.append({"PuzzleId": pid, "fen": board.fen(), "move": m, "policy": p,
                         "is_m_star": m == m_star, "is_top_move": m == m_hat,
                         **{c: deltas[m][c] for c in MINE_OPPONENT_CONCEPT_KEYS}})
    stockfish.close()
    return pd.DataFrame(rows)


MOVE_TYPES = ["capture", "check", "quiet", "sacrifice"]
SEE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
              chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000}


def see_exchange(board, sq):
    attackers = board.attackers(board.turn, sq)
    if not attackers:
        return 0
    lva = min(attackers, key=lambda a: SEE_VALUES[board.piece_type_at(a)])
    occupant = board.piece_type_at(sq)
    if occupant is None:
        return 0
    mv = chess.Move(lva, sq)
    if board.piece_type_at(lva) == chess.PAWN and chess.square_rank(sq) in (0, 7):
        mv = chess.Move(lva, sq, promotion=chess.QUEEN)
    if not board.is_legal(mv):
        return 0
    board.push(mv)
    try:
        gain = SEE_VALUES[occupant] - see_exchange(board, sq)
    finally:
        board.pop()
    return max(0, gain)


def see_move(board, move):
    """Static exchange evaluation of `move`: material won minus material lost in the exchange on its target."""
    captured = board.piece_type_at(move.to_square)
    cap_val = SEE_VALUES[captured] if captured else 0
    if board.is_en_passant(move):
        cap_val = SEE_VALUES[chess.PAWN]
    board.push(move)
    try:
        loss = see_exchange(board, move.to_square)
    finally:
        board.pop()
    return cap_val - loss


def move_types(fen, uci):
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    capture, check = board.is_capture(move), board.gives_check(move)
    return {"capture": capture, "check": check, "quiet": not capture and not check,
            "sacrifice": see_move(board, move) < 0}


def within_position_auc(deltas, concepts):
    """Concept x move type DataFrame of within-position AUCs, averaged over positions.

    deltas: one row per (position, candidate move) with columns fen, move and
    one column per concept (move_type_deltas output).
    """
    labels = pd.DataFrame([move_types(f, m) for f, m in zip(deltas["fen"], deltas["move"])], index=deltas.index)
    aucs = {(c, t): [] for c in concepts for t in MOVE_TYPES}
    for _, pos in deltas.groupby("PuzzleId", sort=False):
        if len(pos) < 2:
            continue
        D = pos[concepts].to_numpy(dtype=float)
        for t in MOVE_TYPES:
            is_type = labels.loc[pos.index, t].to_numpy(dtype=bool)
            yes, no = D[is_type], D[~is_type]
            if len(yes) == 0 or len(no) == 0:
                continue
            wins = (yes[:, None, :] > no[None, :, :]).sum((0, 1))
            ties = (yes[:, None, :] == no[None, :, :]).sum((0, 1))
            auc = (wins + 0.5 * ties) / (len(yes) * len(no))
            for i, c in enumerate(concepts):
                if not np.isnan(D[:, i]).any():
                    aucs[(c, t)].append(auc[i])
    return pd.DataFrame({t: {c: np.mean(aucs[(c, t)]) if aucs[(c, t)] else np.nan for c in concepts}
                         for t in MOVE_TYPES})
