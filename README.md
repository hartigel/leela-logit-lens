# The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network

Elias Sandmann, Sebastian Lapuschkin, Wojciech Samek. NeurIPS 2026 (oral). [Project page](https://leela-logit-lens.github.io) · [OpenReview](https://openreview.net/forum?id=ULhusDnCQy) · [arXiv](https://arxiv.org/abs/2508.21380)

> **Note**: this repository contains only the code. The required models, datasets, and pre-computed results are hosted separately on the Figshare deposit linked in [Setup](#setup) below. With those files in place, every paper figure can be reproduced from the included notebooks without re-running the GPU-heavy experiments.

> The code for our earlier workshop paper *Iterative Inference in a Chess-Playing Neural Network* (NeurIPS 2025 Workshop on Mechanistic Interpretability) is on the branch [`iterative-inference`](https://github.com/hartigel/leela-logit-lens/tree/iterative-inference).

## Quickstart Demo 🚀

To get a feel for the core functionality, start with the demo notebook at `notebooks/demo.ipynb`. It walks through applying the logit lens to a single puzzle, produces the layer-wise policy-evolution figure, and prints the probability tables used in the appendix. It needs only three files from the [Figshare deposit](https://doi.org/10.6084/m9.figshare.29959928) and a system LaTeX (see [System dependencies](#system-dependencies)):

```bash
pip install -e . jupyter
# from the Figshare deposit: lc0-original.onnx and solved_puzzles_without_corruptions.pkl
# into the project root, puzzle_histories.csv into data/
jupyter notebook notebooks/demo.ipynb
```

## Paper figures and tables

| Paper | Notebook (in `notebooks/`) |
|---|---|
| Figure 1; Figures 16–21 and Tables 17–34 (forgotten case studies) | `forgotten_puzzle_figures.ipynb` |
| Figure 2; Figures 10–15 and Tables 5–16 (solved case studies) | `solved_puzzle_figures.ipynb` |
| Figure 3 | `puzzle_solve_rates_by_rating.ipynb` |
| Figure 4 | `puzzle_solve_rates.ipynb` |
| Figures 5a and 23a | `act_patching.ipynb` |
| Figures 5b, 22 and 23b | `head_ablation.ipynb` |
| Figures 5c and 23c | `probing.ipynb` |
| Figure 6 | `figure_combined_concept_preference_steering.ipynb` |
| Figure 7 | `search_experiments.ipynb` |
| Figure 8 | `policy_metrics.ipynb` |
| Figure 9 | `puzzle_solve_rates_multi_model.ipynb` |
| Figures 24–30 | `concept_preferences_all.ipynb` |
| Figures 31–37 | `concept_steering_all.ipynb` |
| Tables 1–3 | `tournament_results.ipynb` |
| Tables 35–37, 40 and 41, and the numbers in the text | `paper_numbers.ipynb` |

Table 4 and the Lichess rows of Table 1 come from the public Lichess profiles of our bots; the bot code is not part of this repository. Table 38 lists the concepts defined in `src/leela_logit_lens/tools/concept_spec.py`, Table 39 the search settings in `src/leela_logit_lens/tools/search.py`. [Reproducing Results](#reproducing-results) below says which experiment produces the data for each notebook.

## Setup

### System dependencies

A few prerequisites that aren't pip-installable:

- **System LaTeX** is needed by the figure-generating notebooks (matplotlib's `text.usetex=True` is enabled in our paper-style helpers). On Debian/Ubuntu:
  ```bash
  sudo apt install texlive-latex-base texlive-latex-extra texlive-fonts-extra texlive-science texlive-games texlive-pstricks cm-super dvipng dvisvgm
  ```
  For the matplotlib-only notebooks, you can avoid the LaTeX install by editing the notebook's `fh.set(...)` call to `fh.set(fast=True)` — this falls back to matplotlib's mathtext and works without LaTeX (figures look slightly less polished but are otherwise identical). However, the following notebooks render legends via `iceberg.Tex`, which compiles a real LaTeX document regardless of `fh.set` and therefore **always** requires a system LaTeX install: `forgotten_puzzle_figures.ipynb`, `solved_puzzle_figures.ipynb`, `demo.ipynb`, `act_patching.ipynb`, `figure_combined_concept_preference_steering.ipynb`.
- **Font: "Monaco"** is used for board-square text in the case-study and demo notebooks. On macOS it's a system font; elsewhere, replace `"Monaco"` with another monospace family in the affected notebooks (`forgotten_puzzle_figures.ipynb`, `solved_puzzle_figures.ipynb`, `demo.ipynb`) — e.g. `"DejaVu Sans Mono"` is available on most Linux distros.
- **Jupyter** isn't a required dep of this package (kept lean for the script-only path), but you'll need it to run the notebooks:
  ```bash
  pip install jupyter
  ```

### Python packages

Install the necessary Python packages:
```bash
pip install -e .
```

Then download the required data and model files.

> **📦 All-in-One Download**: For convenience, all necessary files (models, datasets, and pre-computed results) are bundled in a single Figshare deposit: [doi.org/10.6084/m9.figshare.29959928](https://doi.org/10.6084/m9.figshare.29959928). Downloading the deposit lets you skip directly to the plotting notebooks.

### Models

- **Leela Chess Zero (`lc0-original.onnx`)** — the network studied by [Jenner et al. (2024)](https://openreview.net/forum?id=8zg9sO4ttV), *Evidence of Learned Look-Ahead in a Chess-Playing Neural Network*. Provided in the Figshare deposit. Place it at the project root. We use `lc0-original.onnx` for all experiments, always with the real game history of each position.
- **`lc0-original.pb`** — the same network in lc0's own weights format, for the search experiments (lc0's CUDA backend). Provided in the Figshare deposit. The penultimate-layer network for the search experiments, `lc0-penultimate-policy.pb`, is built from `lc0-original.onnx` by `scripts/search_deployment.py` on its first run, and is also in the deposit.
- **Lc0 policy net `768x15x24h-t82-swa-7464000.pb.gz`** — the network [Ruoss et al. (2024)](https://openreview.net/forum?id=XlpipUGygX), *Amortized Planning with Large-Scale Transformers: A Case Study on Chess*, used as the Elo anchor in their tournaments; we use it as the anchor in ours. Provided in the Figshare deposit. After downloading, decompress to the project root: `gunzip 768x15x24h-t82-swa-7464000.pb.gz` (the tournament expects the unzipped `.pb` file).
- **(Optional) Five further Lc0 networks** (`lc0.onnx`, the fine-tune of the same network without game history by Jenner et al. (2024); `BT3-768x15x24h.onnx`, `t3-512x15x16h.onnx`, `t1-512x15x8h.onnx`, `t1-256x10.onnx`) — only needed for the solve rates across Lc0 networks (Figure 9); provided in the Figshare deposit.
- **(Optional) `lc0-random-history.onnx`** — randomly-initialized Lc0 (same architecture as `lc0-original.onnx`, untrained weights). Only needed if you want to *regenerate* the random-model probing baseline via `bash bash_scripts/run_probing.sh`; the pre-computed `random_model.pkl` results are already in `probing.tar.gz`. Provided in the Figshare deposit.
- **(Optional) `LD2.onnx`** — small "sparring" Lc0 checkpoint used by `bash_scripts/make_puzzle_sets.sh`, both to build the candidate pool from scratch and to validate the corruptions. Only needed if you want to *regenerate* the puzzle sets; the pre-computed sets and `unfiltered_puzzles.pkl` are already in the Figshare deposit.

### Datasets

- **Main puzzle set** (`data/puzzles.csv`) — 10k tactical Lichess puzzles, used for the paper's primary puzzle solve-rate experiments. Released by Ruoss et al. (2024). Available in the Figshare deposit.

- **ECO opening positions** (`data/eco_openings.pgn`) — 3,234 starting positions in total; the tournament uses a deterministic seed-controlled subset of these (controlled by `--num_openings`, default 200 for the paper). Same DeepMind release. Available in the Figshare deposit.

- **CCRL games** (used for policy distribution metrics, concept evaluation, and the steering vectors) — large enough that we recommend downloading directly from the Lc0 mirror:
```bash
mkdir -p data
wget https://storage.lczero.org/files/ccrl-pgn.tar.bz2 -P data/
cd data/ && tar -xjf ccrl-pgn.tar.bz2 && cd ..
```

- **Forgotten and solved puzzle sets** (our derived datasets) — built with the filtering of Jenner et al. (2024) and `lc0-original.onnx` on each puzzle's real game history. Solved puzzles: Jenner et al.'s criterion, the model puts more than 50% on every player move. Forgotten puzzles: the correct first move is top-1 at some intermediate logit-lens layer but not at the final layer, and the model puts more than 50% on every later player move. All files are in the Figshare deposit:
  - `forgotten_puzzles_without_corruptions.pkl` (8,648 puzzles) and `solved_puzzles_without_corruptions.pkl` (23,601 puzzles) — the two sets.
  - `forgotten_puzzles_with_corruptions.pkl` (7,460 puzzles) and `solved_puzzles_with_corruptions.pkl` (20,670 puzzles) — the same, with corruptions for activation patching.
  - `data/puzzle_histories.csv` — the game history (PGN) of every candidate puzzle, needed by `lc0-original.onnx`.

  > **Note**: To regenerate, you need the **unfiltered Lichess puzzle pickle** — `unfiltered_puzzles.pkl` at the project root. Two ways to get it:
  > - **Recommended**: download `unfiltered_puzzles.pkl` from our Figshare deposit (the Lichess puzzles already scored by the sparring model `LD2.onnx`, the pool of Jenner et al. (2024) — skips a slow GPU pass).
  > - **From scratch**: download the full Lichess puzzle database `lichess_db_puzzle.csv.zst` from https://database.lichess.org/#puzzles, decompress (`zstd -d lichess_db_puzzle.csv.zst`), place it at the project root, and the launcher will run `LD2.onnx` over the first million puzzles to produce the pickle (this takes substantial GPU time). Lichess keeps adding puzzles, so a current database gives a different pool.
  >
  > Then run `bash bash_scripts/make_puzzle_sets.sh`. It fetches the game histories of the candidate puzzles from the Lichess API (skipped if `data/puzzle_histories.csv` is present), builds both sets with `lc0-original.onnx`, and adds the corruptions.

- **Pre-computed experiment results** — every output our notebooks need is bundled in the Figshare deposit so you can skip re-running the experiments. Standalone files (`puzzle_results.csv`, `concept_deltas.pkl`, `concept_deltas_raw.pkl`, `tournament_temperature_{0,1}.pgn`) go straight into `results/`. Five directories are shipped as tarballs:

  ```bash
  tar --no-same-owner --no-same-permissions -xzf steering.tar.gz      -C results/
  tar --no-same-owner --no-same-permissions -xzf search.tar.gz        -C results/
  tar --no-same-owner --no-same-permissions -xzf act_patching.tar.gz  -C results/
  tar --no-same-owner --no-same-permissions -xzf head_ablation.tar.gz -C results/
  tar --no-same-owner --no-same-permissions -xzf probing.tar.gz       -C results/
  ```

  `steering.tar.gz` holds the whole steering sweep as one table, `sweep.pkl.gz` (all concepts and 50 random-direction baselines × 16 layers × 12 strengths, each setting as a row of per-puzzle results), together with the steering vectors. Each tarball corresponds to one bash launcher in `bash_scripts/` if you want to regenerate from scratch (see [Reproducing Results](#reproducing-results) below).

### Modified Stockfish 8

For the concept-evaluation experiments we use a modified Stockfish 8 that exposes per-concept evaluation terms via UCI. The modification is small (one `evaluate.cpp` change exposing the eval-term breakdown plus a `Makefile` patch adding an `apple-silicon` ARM64 build target). The full modified source is included as two git submodules, `stockfish-8-linux` (Linux) and `stockfish-8-mac` (macOS):

```bash
git submodule update --init stockfish-8-linux
cd stockfish-8-linux/src && make build ARCH=x86-64-modern                  # see make help for other targets
# or on macOS:
git submodule update --init stockfish-8-mac
cd stockfish-8-mac/src && make build ARCH=apple-silicon COMP=clang          # Apple Silicon
```

The binary lands at `stockfish-8-{linux,mac}/src/stockfish` — exactly where `bash_scripts/evaluate_concepts.sh` expects it (it picks the macOS build on a Mac). Stockfish 8 is only required to *regenerate* the concept deltas (`bash_scripts/evaluate_concepts.sh`) and for the move-type analysis of Appendix O in `paper_numbers.ipynb`; the figure notebooks read the pre-computed `concept_deltas.pkl` from Figshare, never Stockfish directly. The companion `concept_deltas_raw.pkl` is the input to `bash_scripts/run_steering.sh`. Skip this Stockfish setup entirely if you only want to reproduce the figures.

### Expected directory layout

```
.
├── data/
│   ├── puzzles.csv
│   ├── eco_openings.pgn
│   ├── puzzle_histories.csv
│   └── cclr/                           (extracted CCRL PGNs — directory name is `cclr/` because the upstream tarball uses that spelling)
├── notebooks/
│   └── ...                             (analysis + figure-generating notebooks)
├── results/
│   ├── puzzle_results.csv
│   ├── concept_deltas.pkl
│   ├── concept_deltas_raw.pkl
│   ├── tournament_temperature_0.pgn
│   ├── tournament_temperature_1.pgn
│   ├── steering/                       (extracted from steering.tar.gz)
│   ├── search/                         (extracted from search.tar.gz)
│   ├── act_patching/                   (extracted from act_patching.tar.gz)
│   ├── head_ablation/                  (extracted from head_ablation.tar.gz)
│   └── probing/                        (extracted from probing.tar.gz)
├── scripts/                            (Python drivers for each experiment)
├── bash_scripts/                       (shell launchers; one per experiment)
├── src/leela_logit_lens/               (library code)
├── stockfish-8-linux/, stockfish-8-mac/ (modified Stockfish 8, git submodules)
├── unfiltered_puzzles.pkl
├── forgotten_puzzles_without_corruptions.pkl
├── forgotten_puzzles_with_corruptions.pkl
├── solved_puzzles_without_corruptions.pkl
├── solved_puzzles_with_corruptions.pkl
├── lc0-original.onnx
├── lc0-original.pb                     (search experiments)
├── lc0-penultimate-policy.pb           (search experiments)
├── lc0.onnx, BT3-768x15x24h.onnx, t3-512x15x16h.onnx, t1-512x15x8h.onnx, t1-256x10.onnx   (Figure 9)
├── lc0-random-history.onnx             (optional, only for re-running probing's random-model baseline)
├── LD2.onnx                            (optional, only for re-running make_puzzle_sets.sh)
└── 768x15x24h-t82-swa-7464000.pb       (tournament policy anchor)
```

Model files and pickles live at the project root; `data/` holds external datasets (Lichess puzzles, ECO openings, CCRL games) and the game histories of the candidate puzzles.

---

## Reproducing Results

This section details the steps to reproduce the main results from the paper. Each experiment has a one-line bash launcher in `bash_scripts/`. **All launchers forward extra CLI arguments to the underlying Python script**, so e.g. `bash bash_scripts/evaluate_puzzles.sh --batch_size 8` changes the batch size.

### Figure 1 and the Forgotten Case Studies (`notebooks/forgotten_puzzle_figures.ipynb`)

Produces Figure 1, the forgotten puzzle ANklq, and for the six forgotten case studies of Appendices J and K the layer-wise figures (Figures 16–21), probability tables and move evaluations (Tables 17–34). The move evaluations use Stockfish 17.1 from your `PATH` (installed by `bash_scripts/install_stockfish.sh`, see Tournament Elo below). Game histories are read from `data/puzzle_histories.csv`.

### Figure 2 and the Solved Case Studies (`notebooks/solved_puzzle_figures.ipynb`)

Produces Figure 2, the solved puzzle 62FeU, and for the six solved case studies of Appendices H and I the layer-wise figures (Figures 10–15) and probability tables (Tables 5–16).

### Demo & Additional Case Studies (`notebooks/demo.ipynb`)

Generalizes the same single-puzzle pipeline to any puzzle in any of the included datasets. Change `puzzle_id` in the cell that picks the puzzle to switch.

### Puzzle Solving (`notebooks/puzzle_solve_rates.ipynb`, `notebooks/puzzle_solve_rates_by_rating.ipynb`)

```bash
bash bash_scripts/evaluate_puzzles.sh    # produces results/puzzle_results.csv
```

> **Shortcut**: download `puzzle_results.csv` from Figshare and place it in `results/` to skip the roughly 1-hour evaluation.

### Puzzle Solving Across Lc0 Networks (`notebooks/puzzle_solve_rates_multi_model.ipynb`)

Figure 9: the same solve rates for six Lc0 networks, computed directly in the notebook from the networks in the Figshare deposit.

### Tournament Elo (`notebooks/tournament_results.ipynb`)

The tournament setup (round-robin with Stockfish adjudication, ECO opening book, Lc0 policy-net anchor) follows Ruoss et al. (2024). The tournament needs three external binaries, none of which are Modified Stockfish 8 — that's only for concept evaluation:

- **Stockfish 17.1** (used to adjudicate games early) — built into `Stockfish/src/stockfish` by `install_stockfish.sh`. The case-study notebooks and `paper_numbers.ipynb` call the same Stockfish as `stockfish` from your `PATH`.
- **BayesElo** (used by the analysis notebook to compute Elo from PGN) — built into `BayesElo/bayeselo` by `install_bayeselo.sh`.
- **Lc0 binary + policy-net weights** — for the policy-net anchor in the Elo calibration. Ruoss et al. (2024) ran the same engine in their own tournaments and reported its absolute Elo, so anchoring against this engine puts our logit-lens-engine Elo numbers on a comparable scale. `install_lc0.sh` builds lc0 0.33 (commit `d8ce482`, the version also used for the search experiments) into `lc0-src/build/release/lc0`; the protobuf weight file (`768x15x24h-t82-swa-7464000.pb`) is in the Figshare deposit and goes at the project root.

```bash
bash bash_scripts/install_stockfish.sh                   # builds Stockfish 17.1
bash bash_scripts/install_bayeselo.sh                    # builds BayesElo
bash bash_scripts/install_lc0.sh                         # builds lc0 (also needed for the search experiments)
bash bash_scripts/run_tournament.sh                      # both tournaments: temperature 0 (greedy) and 1 (stochastic)
```
Output: `results/tournament_temperature_{0,1}.pgn`. The notebook computes Elo scores from these (Tables 1–3). With the paper settings (200 openings, 1 game per side for greedy / 5 for stochastic), the tournaments take about 1–3 days.

> **Shortcut**: download both `tournament_temperature_*.pgn` files from Figshare to skip the tournament entirely.

### Policy Convergence Metrics (`notebooks/policy_metrics.ipynb`)

Computes JS divergence, normalized entropy, Kendall-τ ranking correlation (full and top-5), top-prediction probability, and FFN-output norm across layers, on 10k CCRL positions (Figure 8). The notebook computes everything directly (about ten minutes on a GPU).

### Look-Ahead Experiments (`notebooks/act_patching.ipynb`, `notebooks/head_ablation.ipynb`, `notebooks/probing.ipynb`)

```bash
bash bash_scripts/run_look_ahead_pipeline.sh
```

Chains the following steps:
1. `make_puzzle_sets.sh` — build the forgotten and solved sets and add corruptions.
2. `run_patching.sh` — residual-stream activation patching.
3. `run_head_ablation.sh` — L12H12 on both sets, plus four other heads on the forgotten set.
4. `run_probing.sh` — bilinear probe for the third-move target square (5 seeds × trained-model and random-model baseline).

Applies the activation patching, attention ablation and probing analyses of Jenner et al. (2024) to our forgotten set (Figures 5 and 22) and, for comparison, to our solved set (Figure 23).

> **Shortcut**: download the three tarballs (`act_patching.tar.gz`, `head_ablation.tar.gz`, `probing.tar.gz`) from Figshare and extract into `results/`.

### Concept Evaluation (`notebooks/concept_preferences_all.ipynb`, also used by `notebooks/figure_combined_concept_preference_steering.ipynb`)

```bash
bash bash_scripts/evaluate_concepts.sh    # 10k CCRL positions; CPU-bound (Stockfish dominates wall-clock; the GPU pass is fast)
```
Outputs: `results/concept_deltas.pkl` (layer-wise weighted concept deltas) and `results/concept_deltas_raw.pkl` (per-move per-concept deltas, used as input by the steering pipeline).

> **Shortcut**: download both files from Figshare. Requires the modified Stockfish 8 to regenerate (see [Modified Stockfish 8](#modified-stockfish-8)).

### Concept Steering (`notebooks/concept_steering_all.ipynb`, `notebooks/figure_combined_concept_preference_steering.ipynb`)

```bash
bash bash_scripts/run_steering.sh    # all concepts + 50 random baselines × 16 layers × 12 strengths
```
Output: `results/steering/sweep.pkl.gz`, the whole sweep as one table; the held-out evaluation runs in the notebooks. Wall-clock is about two GPU-days; the launcher supports splitting across N parallel workers via `--worker_id`/`--num_workers`, followed by one run without these flags to write the combined table.

> **Shortcut**: download `steering.tar.gz` from Figshare and extract into `results/`.

### Search Experiments (`notebooks/search_experiments.ipynb`)

```bash
bash bash_scripts/install_lc0.sh    # lc0 0.33 with the CUDA and ONNX backends (if not built for the tournament)
bash bash_scripts/run_search.sh     # training target and search in deployment
```
Output: `results/search/{training_target,deployment,prior_check}.pkl`, for Figure 7 and Tables 40 and 41. The final-layer network runs from `lc0-original.pb` on lc0's CUDA backend, the penultimate-layer network from `lc0-penultimate-policy.pb` on its ONNX backend. The prior check only verifies that the engine uses the policy we analyze. The search experiments take about half a day.

lc0's ONNX backend uses onnxruntime 1.22, which is built for CUDA 12. Build lc0 with a CUDA 12 toolkit that your driver supports (`nvidia-smi` shows the highest CUDA version it supports); if the toolkit is not in `/usr/local/cuda`, pass its directory, e.g. `bash bash_scripts/install_lc0.sh -Dcudnn_libdirs=/path/to/cuda/lib64/ -Dcudnn_include=/path/to/cuda/include/`. At run time, cuDNN 9 for CUDA 12 must be on `LD_LIBRARY_PATH` (e.g. from `pip install nvidia-cudnn-cu12` in a separate environment). `run_search.sh` runs 8 lc0 processes on one GPU; if lc0 runs out of GPU memory, use fewer, e.g. `bash bash_scripts/run_search.sh --workers 4`.

> **Shortcut**: download `search.tar.gz` from Figshare and extract into `results/`.

### Numbers in the Text (`notebooks/paper_numbers.ipynb`)

Recomputes the numbers stated in the paper from the datasets and results above, shows where each one stands in the paper, and compares it with the paper's value. Most cells finish in seconds; the few that run the model or Stockfish on a whole puzzle set can be skipped.

---

## Licensing notes

- **Lichess puzzles** (`unfiltered_puzzles.pkl`, the puzzle sets derived from it, and the PGNs in `data/puzzle_histories.csv` fetched from Lichess) — CC0.
- **CCRL games** (`data/cclr/`) — publicly available without a stated license; redistributed by the Leela Chess Zero project at [storage.lczero.org](https://storage.lczero.org/files/ccrl-pgn.tar.bz2).
- **Puzzle set, ECO opening positions and tournament code** (`data/puzzles.csv`, `data/eco_openings.pgn`, `src/searchless_chess/`) — released by Ruoss et al. (2024) as part of their "Amortized Planning" code release under the Apache 2.0 license; the ECO positions were originally compiled by Matanović (1978).
- **The upstream `leela-interp` pipeline of Jenner et al. (2024) that our puzzle-set scripts extend** — GPLv3.
- **Stockfish 8** (and our modifications in `stockfish-8-{linux,mac}/`) and **Stockfish 17.1** — GPLv3.
- **Leela Chess Zero ONNX models and the Lc0 protobuf weights** — GPLv3.

This repository is released under the GPLv3 (see `LICENSE`). The Figshare deposit is released under CC BY 4.0; the third-party files in it keep the licenses above.

The pickle files in the Figshare deposit contain numpy arrays and DataFrames serialized with Python's `pickle` module — by convention, only load pickles you trust; these were produced by the included scripts.

## Citation

```bibtex
@inproceedings{sandmann2026algorithm,
  title     = {The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network},
  author    = {Sandmann, Elias and Lapuschkin, Sebastian and Samek, Wojciech},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=ULhusDnCQy},
}
```
