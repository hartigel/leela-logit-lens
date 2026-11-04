"""
policy_metrics.py

Per-layer policy metrics (Figure 8, Appendix E), computed in
notebooks/policy_metrics.ipynb on CCRL positions:

  js_divergence     JS divergence (base 2) between layer K and the final policy
  entropy           policy entropy over legal moves, normalised by log2(#legal)
  tau_all           Kendall tau-b between layer K and final policy (all legal moves)
  tau_top5          Kendall tau-b restricted to moves in the top 5 of any layer
  top_prediction    probability layer K assigns to the final policy's top move
  ffn_output_norms  L2 norm of each block's FFN output, per square (rows = positions x 64)

Rows are positions (with at least 2 legal moves; 3 for tau_all), columns are
lens indices K = 0..15 (0 = input embedding, 15 = full model), except for the
FFN norms, which have one column per block. A tau that is undefined (constant
ranking) is stored as NaN.
"""

import numpy as np
import scipy.stats as st
import torch
from scipy.spatial.distance import jensenshannon

from leela_interp import ActivationCache, Lc0sight
from leela_logit_lens import LeelaLogitLens


def legal_policies(r, model):
    """Per-layer lens policies restricted to the legal moves, as numpy arrays."""
    legal_indices, _ = model.legal_moves(r["board"])
    legal_indices = torch.tensor(legal_indices, device=model.device, dtype=torch.long)
    return [r["layers"][li]["policy"][legal_indices].cpu().numpy() for li in sorted(r["layers"])]


def js_divergence(policies):
    final = policies[-1] / policies[-1].sum()
    # When a layer's distribution almost equals the final layer's (e.g. with two legal moves),
    # float32 rounding can leave a tiny negative value under scipy's square root, which then
    # returns NaN; the plots skip NaN (nanmedian, nanpercentile)
    with np.errstate(invalid="ignore"):
        return [jensenshannon(p / p.sum(), final, base=2) for p in policies]


def entropy(policies):
    max_entropy = np.log2(len(policies[0]))
    return [-np.sum((p / p.sum()) * np.log2(p / p.sum() + 1e-12)) / max_entropy for p in policies]


def kendall_tau(policies, moves=None):
    final = policies[-1] if moves is None else policies[-1][moves]
    return [st.kendalltau(p if moves is None else p[moves], final, variant="b").correlation for p in policies]


def top5_moves(policies):
    """Indices of the moves in the top 5 at any layer."""
    return sorted({int(i) for p in policies for i in np.argsort(-p)[:5]})


def top_prediction(policies):
    top = int(np.argmax(policies[-1]))
    return [float(p[top]) for p in policies]


def ffn_output_norms(boards, model, batch_size):
    """L2 norm of each block's FFN output on every square (leela-interp calls it mlp_output)."""
    names = [f"mlp_output.{i}" for i in range(model.N_LAYERS)]
    cache = ActivationCache.capture(
        boards=boards, names=names, n_samples=len(boards), model=model,
        batch_size=batch_size, path=None, store_boards=False, pbar="tqdm", overwrite=True,
    )
    columns = []
    for name in names:
        act = cache[name]
        act = act.cpu().numpy() if hasattr(act, "cpu") else np.asarray(act)
        columns.append(np.linalg.norm(act, axis=-1).flatten())
    return np.stack(columns, axis=1)


def policy_metrics(boards, model_path, device=None, batch_size=64):
    """All metrics above for `boards`, as a dict of arrays."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = Lc0sight(model_path, device=device)
    lens = LeelaLogitLens(model)

    metrics = {k: [] for k in ["js_divergence", "entropy", "tau_all", "tau_top5", "top_prediction"]}
    for start in range(0, len(boards), batch_size):
        results = lens.multi_layer_lens(
            boards=boards[start:start + batch_size],
            output="policy", return_probs=True, return_policy_as_dict=True,
        )
        for r in results:
            policies = legal_policies(r, model)
            if len(policies[0]) < 2:
                continue
            metrics["js_divergence"].append(js_divergence(policies))
            metrics["entropy"].append(entropy(policies))
            metrics["top_prediction"].append(top_prediction(policies))
            if len(policies[0]) >= 3:
                metrics["tau_all"].append(kendall_tau(policies))
            moves = top5_moves(policies)
            if len(moves) >= 2:
                metrics["tau_top5"].append(kendall_tau(policies, moves))

    data = {k: np.array(v, dtype=float) for k, v in metrics.items()}
    data["ffn_output_norms"] = ffn_output_norms(boards, model, batch_size=16)
    return data
