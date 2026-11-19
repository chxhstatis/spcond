"""Along-progression test: does the A–B niche change along a disease axis, beyond composition and technical gradients?

Statistic: split cells into `n_segments` equal-count segments of the axis s (ranked to [0, 1]); in each segment compute
log(mean fraction of B among the neighbours of A cells / B fraction of that segment) — the composition normalisation;
the statistic is the least-squares slope of these values on segment index.
Null (block permutation, 'N4'): permute cell labels only within 150 µm blocks, which keeps how many A and B each block holds (and
therefore the composition gradient and the large-scale structure) and removes the arrangement inside blocks.
Two-sided p-value centred at the null median. Benchmark: false-positive rate ≤0.10 on 14/14 tissue regions.
This is a test of "whether" the niche changes monotonically along the axis. For "how" it changes between adjacent
grades (including non-monotone change), see spcond.dynamics; the two are complementary.
"""
import numpy as np
import pandas as pd
from .niche import collapse_labels

N_SEGMENTS = 5


def rank01(s):
    return pd.Series(np.asarray(s, float)).rank().to_numpy() / len(s)


def evolution_slope(ctx, lab, s_rank, n_segments=N_SEGMENTS):
    bins = np.minimum((s_rank * n_segments).astype(int), n_segments - 1)
    B = (lab == 2).astype(np.float32)
    nbB = ctx.NB @ B
    y = []
    for b in range(n_segments):
        inb = bins == b
        A = (lab == 1) & inb & (ctx.deg > 0)
        piB = B[inb].mean()
        if A.sum() < 5 or piB == 0:
            return np.nan
        y.append(np.log((nbB[A] / ctx.deg[A]).mean() / piB + 1e-9))
    x = np.arange(n_segments) - (n_segments - 1) / 2
    return float(np.dot(x, y) / np.dot(x, x))


def block_permute(ctx, lab, rng):
    out = lab.copy()
    for g in ctx.blocks:
        if len(g) > 1:
            out[g] = lab[rng.permutation(g)]
    return out


def p_two_sided(obs, null):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not len(null) or not np.isfinite(obs):
        return np.nan
    c = np.median(null)
    return min(1.0, (np.sum(np.abs(null - c) >= abs(obs - c)) + 1) / (len(null) + 1))


def evolution_test(ctx, labels, axis, a=1, b=2, n_null=199, rng=None, n_segments=N_SEGMENTS, collapse=True,
                   rank_axis=True, return_null=False):
    """Two-sided test of a composition-normalised trend of the A–B niche along `axis` (e.g. a pathology-grade map).

    axis : per-cell position along the disease axis (any monotone scale; it is ranked unless rank_axis=False).
    """
    rng = np.random.default_rng() if rng is None else rng
    lab = collapse_labels(labels, a, b) if collapse else np.asarray(labels, np.int8)
    s = rank01(axis) if rank_axis else np.asarray(axis, float)
    obs = evolution_slope(ctx, lab, s, n_segments)
    nl = np.array([evolution_slope(ctx, block_permute(ctx, lab, rng), s, n_segments) for _ in range(n_null)], float)
    out = dict(statistic=obs, p=p_two_sided(obs, nl), n_A=int((lab == 1).sum()), n_B=int((lab == 2).sum()), null_model="N4")
    if return_null:
        out["null"] = nl
    return out
