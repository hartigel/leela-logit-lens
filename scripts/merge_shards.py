"""
merge_shards.py

Combine the outputs of a run split with --shard_index/--num_shards.

  df:  DataFrame shards (make_corruptions.py). Shards are iloc[i::n]
       slices of one set, so concatenating and sorting by index restores the
       original row order.
  pt:  tensor shards (run_patching.py), each with its
       puzzle_ids.shard*.txt. Rows are put in the order of --order (the puzzle
       set the patching ran on) and a matching puzzle_ids.txt is written.

Input patterns are expanded here (not by the shell), so they may point at
files that only exist once earlier jobs have finished.

Usage:
    python scripts/merge_shards.py df --inputs 'forgotten_puzzles_with_corruptions.shard*.pkl' \
        --output forgotten_puzzles_with_corruptions.pkl
    python scripts/merge_shards.py pt --inputs 'results/act_patching/forgotten/residual_stream_results.shard*.pt' \
        --order forgotten_puzzles_with_corruptions.pkl --output results/act_patching/forgotten/residual_stream_results.pt
"""

import argparse
import glob
import pickle
import re
from pathlib import Path

import pandas as pd
import torch


def expand(patterns):
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise FileNotFoundError(f"no files match {patterns}")
    return files


def check_complete(files):
    """All shards 0..n-1 of one run present exactly once."""
    shards = [re.search(r"\.shard(\d+)of(\d+)\.", Path(f).name) for f in files]
    if not all(shards):
        raise ValueError(f"not all inputs are shard files: {files}")
    n = {int(m.group(2)) for m in shards}
    idx = sorted(int(m.group(1)) for m in shards)
    if len(n) != 1 or idx != list(range(n.pop())):
        raise ValueError(f"incomplete or duplicate shards: {files}")


def merge_df(args):
    files = expand(args.inputs)
    check_complete(files)
    merged = pd.concat([pd.read_pickle(f) for f in files]).sort_index()
    with open(args.output, "wb") as f:
        pickle.dump(merged, f)
    print(f"{len(files)} shards -> {len(merged)} rows -> {args.output}")


def merge_pt(args):
    files = expand(args.inputs)
    check_complete(files)
    tensors, ids = [], []
    for f in files:
        tag = re.search(r"(\.shard\d+of\d+)\.", Path(f).name).group(1)
        tensors.append(torch.load(f, map_location="cpu"))
        ids += (Path(f).parent / f"puzzle_ids{tag}.txt").read_text().split()
    stacked = torch.cat(tensors)
    order = list(pd.read_pickle(args.order)["PuzzleId"])
    position = {pid: i for i, pid in enumerate(ids)}
    missing = [pid for pid in order if pid not in position]
    if missing or len(ids) != len(order):
        raise ValueError(f"{len(missing)} puzzles of --order missing from the shards ({len(ids)} vs {len(order)})")
    merged = stacked[[position[pid] for pid in order]]
    torch.save(merged, args.output)
    (Path(args.output).parent / "puzzle_ids.txt").write_text("\n".join(order))
    print(f"{len(files)} shards -> {tuple(merged.shape)} -> {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge the outputs of a sharded run.")
    parser.add_argument("kind", choices=["df", "pt"])
    parser.add_argument("--inputs", nargs="+", required=True, help="glob patterns, quoted")
    parser.add_argument("--output", required=True)
    parser.add_argument("--order", help="pt only: puzzle set whose PuzzleId order the rows follow")
    args = parser.parse_args()
    merge_df(args) if args.kind == "df" else merge_pt(args)
