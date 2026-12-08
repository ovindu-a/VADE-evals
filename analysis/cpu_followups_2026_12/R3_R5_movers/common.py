"""Shared helpers for R3 / R5 (CPU only, numpy only; matplotlib optional)."""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # VADE-evals repo root
VADE = Path(os.environ.get("VADE_ROOT", ROOT.parent / "VADE"))
B = 2000                                     # bootstrap resamples
N_PERM = 100_000                             # permutation draws
SEED = 0


def read_jsonl(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def rankdata(x):
    """Average ranks (1-based), ties get the mean rank -- matches scipy.stats.rankdata."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def spearman_perm(a, b, n_perm=N_PERM, seed=SEED, strata=None):
    """Two-sided permutation p for Spearman rho (permute b; within `strata` if given).
    p = (#|rho_perm| >= |rho_obs| + 1) / (n_perm + 1)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    rho = spearman(a, b)
    ra = rankdata(a); ra = ra - ra.mean()
    rb = rankdata(b)
    den = np.sqrt((ra ** 2).sum() * ((rb - rb.mean()) ** 2).sum())
    idx = np.tile(np.arange(len(b)), (n_perm, 1))
    if strata is None:
        idx = rng.permuted(idx, axis=1)
    else:
        strata = np.asarray(strata)
        for s in np.unique(strata):
            cols = np.where(strata == s)[0]
            idx[:, cols] = cols[rng.permuted(np.tile(np.arange(len(cols)), (n_perm, 1)), axis=1)]
    rbp = rb[idx] - rb.mean()
    rhos = (rbp * ra).sum(1) / den
    p = (np.sum(np.abs(rhos) >= abs(rho) - 1e-12) + 1) / (n_perm + 1)
    return rho, float(p)


def pct_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def update_results(section, obj):
    """Read-modify-write results.json so R3 and R5 can be run in any order."""
    path = HERE / "results.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur[section] = obj
    path.write_text(json.dumps(cur, indent=2, sort_keys=True, default=float) + "\n")


def have_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot  # noqa: F401
        return True
    except Exception:
        return False
