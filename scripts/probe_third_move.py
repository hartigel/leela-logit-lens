"""
Bilinear probe experiment for predicting the 3rd move.

Replicates Jenner et al. Section 3.3 on our forgotten and solved puzzle sets.
Uses their exact code from leela_interp.tools.probing.

Difference from Jenner et al.: We use GROUND TRUTH t1 (since model fails on move 1).

Usage (the paper's runs: deployment model on real game history):
    python scripts/probe_third_move.py --main --random_model
    python scripts/probe_third_move.py --input_pkl solved_puzzles_without_corruptions.pkl \
        --split_name solved --main --random_model
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tqdm
import matplotlib.pyplot as plt

from leela_interp import ActivationCache, Lc0Model, LeelaBoard
from leela_interp.tools.probing import BilinearSquarePredictor, ProbeData


def train_probe(X, y, z_squares, *, n_epochs, lr, batch_size, weight_decay, k, device):
    """
    Train a bilinear probe to predict y from X and Z.

    Exactly matches Jenner et al.'s train_probe function.
    """
    Z = X[np.arange(len(X)), z_squares, :]
    assert Z.shape == (len(X), 768)

    dataset = ProbeData.create(X=X, y=y, Z=Z)
    split_data = dataset.split(val_split=0)

    probe = BilinearSquarePredictor()
    probe.train(
        split_data,
        n_epochs=n_epochs,
        lr=lr,
        batch_size=batch_size,
        weight_decay=weight_decay,
        k=k,
        device=device,
        pbar=False,
    )

    return probe


def collect_data(puzzles_df, activations, activation_name, prediction_target, n_train, train=True):
    """
    Collect data for probe training/evaluation.

    Matches Jenner et al.'s collect_data but uses ground truth t1.
    """
    ys = []
    z_squares = []

    if train:
        boards = activations.boards[:n_train]
        puzzles = puzzles_df.iloc[:n_train]
    else:
        boards = activations.boards[n_train:]
        puzzles = puzzles_df.iloc[n_train:]

    for board, (_, puzzle) in zip(boards, puzzles.iterrows()):
        if prediction_target == "target":
            # Predict the third move target from the first move target
            y = puzzle.pv[2][2:4]  # 3rd move target
            z = puzzle.pv[0][2:4]  # 1st move target (GROUND TRUTH)
        elif prediction_target == "source":
            # Predict the third move source from the third move target
            y = puzzle.pv[2][:2]   # 3rd move source
            z = puzzle.pv[2][2:4]  # 3rd move target
        ys.append(board.sq2idx(y))
        z_squares.append(board.sq2idx(z))

    if train:
        X = activations[activation_name][:n_train]
    else:
        X = activations[activation_name][n_train:]
    assert X.shape[1:] == (64, 768), X.shape

    return X, np.array(ys), np.array(z_squares)


def eval_probes(target_probe, source_probe, puzzles_df, activations, name, n_train):
    """Evaluate probes, using predicted t3 as input for source probe."""
    X, target_y, z_squares = collect_data(
        puzzles_df, activations, name, "target", n_train=n_train, train=False
    )
    _, source_y, _ = collect_data(
        puzzles_df, activations, name, "source", n_train=n_train, train=False
    )

    # Predict target squares (t3) from query squares (t1)
    Z = X[np.arange(len(X)), z_squares, :]
    target_squares = target_probe.predict(X, Z)

    # Predict source squares (s3) from PREDICTED target squares
    Z_pred = X[np.arange(len(X)), target_squares, :]
    source_squares = source_probe.predict(X, Z_pred)

    target_accuracy = (target_squares == target_y).mean()
    source_accuracy = (source_squares == source_y).mean()
    full_accuracy = ((target_squares == target_y) & (source_squares == source_y)).mean()

    return target_accuracy, source_accuracy, full_accuracy


def train_probes(activations, puzzles_df, n_train, hparams):
    """Train target and source probes for all layers."""
    target_probes = []
    for layer in range(15):
        print(f"  Training target probe for layer {layer}")
        name = f"encoder{layer}/ln2"
        X, y, z_squares = collect_data(puzzles_df, activations, name, "target", n_train=n_train)
        probe = train_probe(X, y, z_squares, **hparams)
        target_probes.append(probe)

    source_probes = []
    for layer in range(15):
        print(f"  Training source probe for layer {layer}")
        name = f"encoder{layer}/ln2"
        X, y, z_squares = collect_data(puzzles_df, activations, name, "source", n_train=n_train)
        probe = train_probe(X, y, z_squares, **hparams)
        source_probes.append(probe)

    return target_probes, source_probes


def eval_all_probes(target_probes, source_probes, puzzles_df, activations, n_train):
    """Evaluate probes for all layers."""
    accuracies = []
    target_accuracies = []
    source_accuracies = []

    for layer in tqdm.trange(15, desc="Evaluating"):
        name = f"encoder{layer}/ln2"
        target_acc, source_acc, full_acc = eval_probes(
            target_probes[layer], source_probes[layer],
            puzzles_df, activations, name, n_train
        )
        target_accuracies.append(target_acc)
        source_accuracies.append(source_acc)
        accuracies.append(full_acc)

    return {
        "accuracies": accuracies,
        "target_accuracies": target_accuracies,
        "source_accuracies": source_accuracies,
    }


def main(args):
    torch.set_num_threads(args.num_threads)
    base_dir = Path(args.base_dir)

    if not (args.main or args.random_model):
        raise ValueError("Please specify at least one of --main or --random_model")

    # Load puzzles (Jenner-schema DataFrame)
    print(f"Loading puzzles from {args.input_pkl}...")
    with open(base_dir / args.input_pkl, "rb") as f:
        puzzles_df = pickle.load(f)

    # Filter for puzzles with at least 3 moves in PV
    puzzles_df = puzzles_df[puzzles_df["principal_variation"].apply(len) >= 3].copy()
    puzzles_df = puzzles_df.reset_index(drop=True)
    print(f"Loaded {len(puzzles_df)} puzzles with PV >= 3")

    if args.n_puzzles > 0:
        puzzles_df = puzzles_df.iloc[:args.n_puzzles].copy()
        print(f"Using first {len(puzzles_df)} puzzles")

    # Create boards with the real game history: game PGN + setup move Moves[0]
    print("Creating boards...")
    pgn_df = pd.read_csv(base_dir / args.pgn_csv, usecols=["PuzzleId", "PGN"])
    pgn_map = dict(zip(pgn_df["PuzzleId"], pgn_df["PGN"]))
    boards = []
    for _, pz in puzzles_df.iterrows():
        b = LeelaBoard.from_pgn(pgn_map[pz["PuzzleId"]])
        b.push_uci(pz["Moves"].split()[0])
        boards.append(b)

    # Adapter: Jenner's collect_data reads puzzle.pv; our DataFrame uses
    # `principal_variation`. Add a `pv` alias so we don't diverge from the
    # shared logic above.
    puzzles_df["pv"] = puzzles_df["principal_variation"]

    # Train/test split (70/30)
    n_train = int(len(puzzles_df) * 0.7)
    print(f"Train: {n_train}, Test: {len(puzzles_df) - n_train}")

    hparams = {
        "n_epochs": 5,
        "lr": 1e-2,
        "weight_decay": 0,
        "k": 32,
        "batch_size": 64,
        "device": args.device,
    }

    # Layout mirrors Jenner's (leela-interp: results/probing/{split}/{seed}/...),
    # with the puzzle set (forgotten / solved) as the split name.
    results_dir = base_dir / "results" / "probing" / args.split_name
    results_dir.mkdir(parents=True, exist_ok=True)
    # The puzzles actually probed (train = first 70%); notebooks take N from here.
    (results_dir / "puzzle_ids.txt").write_text("\n".join(puzzles_df["PuzzleId"]))

    all_results = {}

    if args.main:
        print("\n" + "="*60)
        print("TRAINED MODEL")
        print("="*60)

        model = Lc0Model(base_dir / args.model_path, device=args.device)

        print("Capturing activations...")
        activations = ActivationCache.capture(
            model=model,
            boards=boards,
            names=[f"encoder{layer}/ln2" for layer in range(15)],
            n_samples=len(boards),
            overwrite=True,
            store_boards=True,
        )

        for seed in range(args.n_seeds):
            print(f"\nSeed {seed}")
            torch.manual_seed(seed)

            target_probes, source_probes = train_probes(activations, puzzles_df, n_train, hparams)
            results = eval_all_probes(target_probes, source_probes, puzzles_df, activations, n_train)

            seed_dir = results_dir / str(seed)
            seed_dir.mkdir(parents=True, exist_ok=True)
            with open(seed_dir / "main.pkl", "wb") as f:
                pickle.dump(results, f)

            if seed == 0:
                all_results['trained_model'] = results

        del activations

    if args.random_model:
        print("\n" + "="*60)
        print("RANDOM MODEL")
        print("="*60)

        random_model = Lc0Model(base_dir / args.random_model_path, device=args.device)

        print("Capturing activations...")
        activations = ActivationCache.capture(
            model=random_model,
            boards=boards,
            names=[f"encoder{layer}/ln2" for layer in range(15)],
            n_samples=len(boards),
            overwrite=True,
            store_boards=True,
        )

        for seed in range(args.n_seeds):
            print(f"\nSeed {seed}")
            torch.manual_seed(seed)

            target_probes, source_probes = train_probes(activations, puzzles_df, n_train, hparams)
            results = eval_all_probes(target_probes, source_probes, puzzles_df, activations, n_train)

            seed_dir = results_dir / str(seed)
            seed_dir.mkdir(parents=True, exist_ok=True)
            with open(seed_dir / "random_model.pkl", "wb") as f:
                pickle.dump(results, f)

            if seed == 0:
                all_results['random_model'] = results

    # Plot if we have both results
    if 'trained_model' in all_results and 'random_model' in all_results:
        fig, ax = plt.subplots(figsize=(6, 4))

        layers = list(range(15))

        # Trained model - full move accuracy (target + source both correct)
        acc = np.array(all_results['trained_model']['accuracies'])
        ax.plot(layers, acc, 'o-', label='Probe on trained model', color='#00b894', linewidth=1.5, markersize=4)

        # Random model
        acc_rand = np.array(all_results['random_model']['accuracies'])
        ax.plot(layers, acc_rand, 's-', label='Probe on random model', color='#0984e3', linewidth=1.5, markersize=4)

        ax.set_xlabel('Layer', fontsize=11)
        ax.set_ylabel('Accuracy', fontsize=11)
        ax.set_title('Third move prediction', fontsize=12)
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 14)
        ax.grid(True, linestyle='--', alpha=0.5)

        plt.tight_layout()
        plt.savefig(results_dir / "probe_accuracy.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSaved plot to {results_dir / 'probe_accuracy.png'}")

        # Print summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        best_layer = np.argmax(all_results['trained_model']['target_accuracies'])
        best_acc = all_results['trained_model']['target_accuracies'][best_layer]
        print(f"Best target accuracy (trained): Layer {best_layer} = {best_acc:.3f}")
        print(f"Best full accuracy (trained): {all_results['trained_model']['accuracies'][best_layer]:.3f}")

        rand_best = np.max(all_results['random_model']['target_accuracies'])
        print(f"Best target accuracy (random): {rand_best:.3f}")

    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--n_seeds", default=5, type=int)
    parser.add_argument("--base_dir", default=".", type=str)
    parser.add_argument("--n_puzzles", default=0, type=int)
    parser.add_argument("--num_threads", default=1, type=int)
    parser.add_argument("--main", action="store_true", help="Run on trained model")
    parser.add_argument("--model_path", default="lc0-original.onnx", help="Relative to base_dir")
    parser.add_argument("--input_pkl", default="forgotten_puzzles_without_corruptions.pkl")
    parser.add_argument("--split_name", default="forgotten", help="Results subfolder under results/probing/")
    parser.add_argument("--pgn_csv", default="data/puzzle_histories.csv",
                        help="PuzzleId/PGN table from scripts/fetch_puzzle_pgns.py, relative to base_dir")
    parser.add_argument("--random_model", action="store_true", help="Run on random model")
    parser.add_argument("--random_model_path", default="lc0-random-history.onnx",
                        help="Random-init baseline: Jenner et al.'s lc0-random.onnx weights without the "
                             "no_history flag, so it reads the history planes like lc0-original.onnx")
    args = parser.parse_args()
    main(args)
