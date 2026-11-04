"""
concept_steering.py

Concept steering puzzle ablation sweep.

Consumes pre-computed Stockfish concept deltas (from evaluate_concepts.py),
computes gradient-based steering vectors, and evaluates their effect on
puzzle solving across layers and strengths.

Random-direction baselines (--random_vectors N) are sampled in the same
sweep so concept curves and the random baseline band live in a single
output directory and can be parallelized together.

The script caches gradient vectors and per-condition results so it can be
resumed after interruption. Multiple workers can run in parallel by
splitting concepts with --worker_id / --num_workers. At the end, all settings
in the output directory and the baseline are combined into sweep.pkl.gz: one
row per setting (concept, layer, strength) plus a baseline row, one column per
puzzle (full principal variation solved), which the notebooks read.

Usage:
    # The paper's sweep (all concepts + 50 random baselines, all layers and strengths):
    python scripts/concept_steering.py \\
        --concept_deltas results/concept_deltas_raw.pkl \\
        --puzzles_csv data/puzzles.csv \\
        --output_dir results/steering \\
        --concepts all \\
        --random_vectors 50

    # Only random baselines:
    python scripts/concept_steering.py ... --concepts none --random_vectors 50

    # Parallel across 8 workers (concepts + randoms split modulo worker_id):
    for i in 0 1 2 3 4 5 6 7; do
        python scripts/concept_steering.py ... --worker_id $i --num_workers 8 &
    done
    # then once more without --num_workers (everything cached) to write sweep.pkl.gz
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import filelock
from tqdm import tqdm

from leela_interp import Lc0sight, LeelaBoard
from leela_logit_lens.tools.sample_positions import sample_unique_positions
from leela_logit_lens.tools.concept_steering import (
    INPUT_TAG,
    PUZZLE_BATCH_SIZE,
    RANDOM_PREFIX,
    combine_sweep,
    compute_concept_gradient,
    evaluate_steered,
    is_correct_move,
    module_for_layer,
)
from leela_logit_lens.tools.concept_spec import MINE_OPPONENT_CONCEPT_KEYS
from leela_logit_lens.tools.utils import set_device, ensure_determinism


DEFAULT_STRENGTHS = [-1.5, -1.25, -1.0, -0.75, -0.5, -0.25,
                      0.25,  0.5,  0.75,  1.0,  1.25,  1.5]
SAFETY_CONCEPTS = [
    "threats_opponent_ph",
    "threats_mine_ph",
    "king_safety_mine_ph",
    "king_safety_opponent_ph",
]
GRADIENT_BATCH_SIZE = 32
D_MODEL = 768


def is_random_concept(name):
    """Random-direction baseline concepts are named random_v0, random_v1, ..."""
    return name.startswith(RANDOM_PREFIX)


def get_random_unit_vectors(n, seed, d_model=D_MODEL):
    """Generate n reproducible random unit vectors in R^d_model.

    Uses np.random.RandomState(seed) and consumes vectors sequentially, so
    random_v0 is always the same vector for a given seed.
    """
    rng = np.random.RandomState(seed)
    vectors = {}
    for i in range(n):
        v = rng.randn(d_model).astype(np.float32)
        v = v / np.linalg.norm(v)
        vectors[f"{RANDOM_PREFIX}{i}"] = torch.from_numpy(v)
    return vectors


def parse_layers(s):
    """Parse comma-separated layer spec: '0,1,...,14,input' or 'all'."""
    if s is None or s == "all":
        return [INPUT_TAG] + list(range(15))
    parts = [p.strip() for p in s.split(",")]
    layers = []
    for p in parts:
        if p == INPUT_TAG:
            layers.append(INPUT_TAG)
        else:
            layers.append(int(p))
    return layers


# =========================================================================
# Gradient computation
# =========================================================================

def compute_all_gradients(model, boards, concept_deltas, concepts, layers,
                          output_dir, random_vectors=None):
    """Compute and cache gradient vectors for all (concept, layer) pairs.

    For Stockfish-derived concepts the steering direction is the gradient of
    the policy-weighted concept delta. For random baseline concepts (names
    matching random_v*), the same precomputed unit vector is reused across
    layers (no gradient is computed) — they share the cache and downstream
    sweep loop with real concepts so the file naming and worker split stay
    uniform.

    Uses file locking for safe concurrent access by multiple workers.
    """
    grad_cache_path = output_dir / "gradient_vectors.pkl"
    grad_lock_path = output_dir / "gradient_vectors.lock"
    lock = filelock.FileLock(str(grad_lock_path), timeout=300)

    with lock:
        if grad_cache_path.exists():
            with open(grad_cache_path, "rb") as f:
                grad_cache = pickle.load(f)
        else:
            grad_cache = {}

    random_vectors = random_vectors or {}
    n_new = 0
    for concept in concepts:
        for layer in layers:
            key = (concept, str(layer))
            if key in grad_cache:
                continue

            if is_random_concept(concept):
                # Random baseline: reuse the same unit vector across all layers.
                grad_cache[key] = random_vectors[concept].clone()
            else:
                module_name = module_for_layer(layer)
                print(f"  gradient: {concept} L{layer} ({module_name})")

                all_batch_grads = []
                for i in range(0, len(boards), GRADIENT_BATCH_SIZE):
                    batch_b = boards[i:i + GRADIENT_BATCH_SIZE]
                    batch_d = concept_deltas[i:i + GRADIENT_BATCH_SIZE]
                    grad_vec = compute_concept_gradient(
                        model, batch_b, batch_d, concept,
                        layer=layer if isinstance(layer, int) else 0,
                        module_name=module_name,
                    )
                    all_batch_grads.append(grad_vec)
                grad_cache[key] = torch.stack(all_batch_grads).mean(dim=0)

            n_new += 1

            # Save after each with lock for concurrent worker safety
            with lock:
                # Re-read to merge with other workers' updates
                if grad_cache_path.exists():
                    with open(grad_cache_path, "rb") as f:
                        merged = pickle.load(f)
                    merged[key] = grad_cache[key]
                    grad_cache = merged
                with open(grad_cache_path, "wb") as f:
                    pickle.dump(grad_cache, f)

    print(f"Gradients: {n_new} new, {len(grad_cache)} total")
    return grad_cache


# =========================================================================
# Layer mean norms (for strength scaling)
# =========================================================================

def compute_layer_mean_norms(model, boards, layers, output_dir):
    """Compute mean activation norm at each layer for strength scaling."""
    norms_path = output_dir / "layer_mean_norms.pkl"
    if norms_path.exists():
        with open(norms_path, "rb") as f:
            return pickle.load(f)

    print("Computing layer mean activation norms...")
    norms = {}
    sample = boards[:100]
    for layer in layers:
        module_name = module_for_layer(layer)
        layer_norms = []
        for board in sample:
            captured = {}

            def hook_fn(module, inp, output, _c=captured):
                _c["act"] = output.detach()
                return output

            target = getattr(model._lc0_model, module_name)
            handle = target.register_forward_hook(hook_fn)
            with torch.no_grad():
                model.batch_play([board], return_probs=True)
            handle.remove()
            layer_norms.append(captured["act"].norm(dim=-1).mean().item())
        norms[str(layer)] = float(np.mean(layer_norms))

    with open(norms_path, "wb") as f:
        pickle.dump(norms, f)
    return norms


# =========================================================================
# Puzzle evaluation
# =========================================================================

def compute_baseline(model, puzzles_df, output_dir):
    """Compute unsteered baseline PV solve rate (no hooks)."""
    baseline_path = output_dir / "baseline.pkl"
    if baseline_path.exists():
        with open(baseline_path, "rb") as f:
            return pickle.load(f)

    print("Computing baseline (no steering)...")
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
            with torch.no_grad():
                policy, _, _ = model.batch_play(boards, return_probs=True)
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

    result = {
        "fm": np.array([p["fm"] for p in puzzles]),
        "pv": np.array([p["pv"] for p in puzzles]),
        "entropy": np.array([p["entropy"] for p in puzzles]),
    }
    with open(baseline_path, "wb") as f:
        pickle.dump(result, f)
    print(f"  baseline PV: {100 * result['pv'].mean():.1f}%")
    return result


# =========================================================================
# Main
# =========================================================================

def main(args):
    ensure_determinism(args.seed)
    device = set_device()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse concepts and layers
    if args.concepts == "all":
        concepts = list(MINE_OPPONENT_CONCEPT_KEYS)
    elif args.concepts == "safety":
        concepts = list(SAFETY_CONCEPTS)
    elif args.concepts == "none":
        concepts = []
    else:
        concepts = [c.strip() for c in args.concepts.split(",")]
    layers = parse_layers(args.layers)
    strengths = [float(s) for s in args.strengths.split(",")]

    # Random-direction baselines: append random_v0..random_v{N-1} to the
    # concept list so they share the same sweep loop, file naming, and worker
    # split. They are seeded by --seed (so re-runs reproduce identical vectors).
    random_vectors = {}
    if args.random_vectors > 0:
        random_vectors = get_random_unit_vectors(args.random_vectors,
                                                 seed=args.seed)
        concepts = concepts + list(random_vectors.keys())
        print(f"Added {len(random_vectors)} random-direction baseline vectors "
              f"(seed={args.seed})")

    # Worker parallelization: split concepts across workers
    if args.num_workers > 1:
        concepts = [c for i, c in enumerate(concepts)
                    if i % args.num_workers == args.worker_id]
        print(f"Worker {args.worker_id}/{args.num_workers}: {concepts}")

    print(f"Concepts: {concepts}")
    print(f"Layers: {layers}")
    print(f"Strengths: {strengths}")

    # Load model
    print(f"Loading model from {args.model_path}...")
    model = Lc0sight(args.model_path, device=device)

    # The concept deltas and their boards are only needed to compute gradients
    # and layer norms; when all of them are cached, the sweep can skip both.
    grad_cache_path = output_dir / "gradient_vectors.pkl"
    cached = {}
    if grad_cache_path.exists():
        with open(grad_cache_path, "rb") as f:
            cached = pickle.load(f)
    all_cached = (output_dir / "layer_mean_norms.pkl").exists() and all(
        (c, str(layer)) in cached
        for c in concepts if not is_random_concept(c) for layer in layers)

    if all_cached:
        print("All gradients and layer norms cached; skipping concept deltas and board sampling")
        boards, concept_deltas = None, None
    else:
        # Load concept deltas
        print(f"Loading concept deltas from {args.concept_deltas}...")
        with open(args.concept_deltas, "rb") as f:
            concept_deltas = pickle.load(f)
        n_positions = len(concept_deltas)
        print(f"  {n_positions} positions")

        # Load matching boards. Uses the same defaults as sample_unique_positions()
        # and evaluate_concepts.py so the positions align with the concept deltas.
        boards = sample_unique_positions(
            directory=args.pgn_dir,
            total_samples=n_positions,
            seed=args.seed,
        )[:n_positions]
        # The deltas are keyed by each position's legal moves; a different
        # sample (other seed or PGN dir) shows up as a mismatch.
        mismatched = sum(set(d) != {m.uci() for m in b.pc_board.legal_moves}
                         for b, d in zip(boards, concept_deltas))
        if mismatched:
            raise ValueError(f"{mismatched}/{n_positions} sampled positions do not "
                             f"match the concept deltas; resample with the "
                             f"settings used by evaluate_concepts.py, or put the "
                             f"cached gradient_vectors.pkl and layer_mean_norms.pkl "
                             f"(Figshare deposit) into {output_dir}, which skips sampling")

    # Compute gradients
    print("Computing gradient vectors...")
    grad_cache = compute_all_gradients(
        model, boards, concept_deltas, concepts, layers, output_dir,
        random_vectors=random_vectors,
    )

    # Compute layer mean norms
    layer_norms = compute_layer_mean_norms(model, boards, layers, output_dir)
    if args.gradients_only:
        print("Gradients and layer norms cached; skipping the sweep (--gradients_only).")
        return

    # Load puzzles
    print(f"Loading puzzles from {args.puzzles_csv}...")
    puzzles_df = pd.read_csv(args.puzzles_csv)
    print(f"  {len(puzzles_df)} puzzles")

    # Baseline
    baseline = compute_baseline(model, puzzles_df, output_dir)
    base_pv = baseline["pv"]
    print(f"Baseline PV: {100 * base_pv.mean():.1f}%")

    # Sweep
    total = len(concepts) * len(layers) * len(strengths)
    done = 0
    skipped = 0
    t0 = time.time()

    for concept in concepts:
        for layer in layers:
            sv = grad_cache[(concept, str(layer))]
            M_L = layer_norms[str(layer)]
            for s in strengths:
                done += 1
                fname = f"{concept}_L{layer}_s{s}.pkl"
                cache_path = output_dir / fname
                if cache_path.exists():
                    skipped += 1
                    continue

                alpha = s * M_L
                result = evaluate_steered(model, puzzles_df, sv, layer, alpha)
                result["strength"] = s
                result["alpha"] = alpha
                result["layer"] = layer
                with open(cache_path, "wb") as f:
                    pickle.dump(result, f)

                net = int(((~base_pv) & result["pv"]).sum()
                          - (base_pv & (~result["pv"])).sum())
                elapsed = time.time() - t0
                actual = done - skipped
                rate = actual / elapsed if elapsed > 0 else 0
                eta = (total - done) / max(rate, 0.001) / 60
                print(f"[{done}/{total}] {concept} L{layer} s={s}: "
                      f"PV={100 * result['pv'].mean():.1f}% net={net} "
                      f"({rate * 60:.1f}/min, ETA={eta:.1f}min)",
                      flush=True)

    elapsed = time.time() - t0
    print(f"\nDone. {done} total, {skipped} cached, "
          f"{done - skipped} new in {elapsed / 60:.1f} min")

    if args.num_workers > 1:
        print("When all workers are done, run once more without --num_workers to write sweep.pkl.gz")
        return
    sweep = combine_sweep(output_dir, puzzles_df["PuzzleId"])
    sweep.to_pickle(output_dir / "sweep.pkl.gz", compression={"method": "gzip", "compresslevel": 1})  # higher levels stall on this data
    print(f"Wrote {output_dir / 'sweep.pkl.gz'}: {len(sweep) - 1} settings + baseline x {sweep.shape[1]} puzzles")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--concept_deltas", type=str, required=True,
                   help="Path to raw concept deltas pickle (from evaluate_concepts.py)")
    p.add_argument("--puzzles_csv", type=str, default="data/puzzles.csv",
                   help="Puzzle CSV with PGN and Moves columns")
    p.add_argument("--output_dir", type=str, default="results/steering",
                   help="Directory for gradient caches and per-condition results")
    p.add_argument("--model_path", type=str, default="lc0-original.onnx")
    p.add_argument("--pgn_dir", type=str, default="data/cclr/train",
                   help="PGN directory for sampling gradient-computation positions")
    p.add_argument("--concepts", type=str, default="safety",
                   help="'safety' (the paper's four safety concepts), 'all' (every concept), "
                        "'none' (only random baselines), or comma-separated "
                        "concept keys")
    p.add_argument("--random_vectors", type=int, default=0,
                   help="Number of random-direction baseline vectors to "
                        "evaluate alongside concept gradients (0 = none). "
                        "Vectors are seeded by --seed; named random_v0..N-1.")
    p.add_argument("--layers", type=str, default=None,
                   help="Comma-separated layers including 'input' (default: all)")
    p.add_argument("--strengths", type=str,
                   default=",".join(str(s) for s in DEFAULT_STRENGTHS),
                   help="Comma-separated strength values")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None,
                   help="Device override (default: auto-detect)")
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--gradients_only", action="store_true",
                   help="Only compute and cache the steering vectors and layer norms")
    args = p.parse_args()
    main(args)
