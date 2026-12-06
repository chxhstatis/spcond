"""Along-progression test: does the A–B niche change along a disease axis, beyond composition and technical gradients?

Statistic: split the ranked axis into `n_segments` bins. Within a bin, smooth the mean B-neighbour
fraction of its A anchors and its overall B fraction with a half-success and half-failure
at the respective sample sizes; regress their log ratio on bin index.
Null (block permutation, 'N4'): permute cell labels only within 150 µm blocks, which keeps how many A and B each block holds (and
therefore the composition gradient and the large-scale structure) and removes the arrangement inside blocks.
Two-sided finite Monte Carlo p-value centred at the median of the observed and permuted slopes.
This is a test of "whether" the niche changes monotonically along the axis. For "how" it changes between adjacent
grades (including non-monotone change), see spcond.dynamics; the two are complementary.
"""
import numpy as np
import pandas as pd
from .niche import collapse_labels

N_SEGMENTS = 5


def rank01(s):
    return pd.Series(np.asarray(s, float)).rank().to_numpy() / len(s)


def _bin_totals(ctx, lab, bins, n_bins):
    B = (lab == 2).astype(np.float32)
    A = (lab == 1) & (ctx.deg > 0)
    frac = (ctx.NB @ B)[A] / ctx.deg[A]
    return np.stack((np.bincount(bins[A], weights=frac, minlength=n_bins),
                     np.bincount(bins[A], minlength=n_bins),
                     np.bincount(bins, weights=B, minlength=n_bins),
                     np.bincount(bins, minlength=n_bins)))


def _slope(totals):
    neighbour_sum, n_anchor, n_b, n_cell = totals
    if (n_anchor < 5).any() or (n_b == 0).any():
        return np.nan
    y = np.log((neighbour_sum + .5) / (n_anchor + 1)) - np.log((n_b + .5) / (n_cell + 1))
    x = np.arange(len(y)) - (len(y) - 1) / 2
    return float(np.dot(x, y) / np.dot(x, x))


def evolution_slope(ctx, lab, s_rank, n_segments=N_SEGMENTS):
    bins = _bins(s_rank, n_segments, ctx.n)
    return _slope(_bin_totals(ctx, lab, bins, n_segments))


def _bins(s, segments, n):
    s = np.asarray(s, float)
    if (segments < 2 or s.shape != (n,) or not np.isfinite(s).all()
            or np.any((s < 0) | (s > 1))):
        raise ValueError("need >=2 segments and a finite [0,1] axis score for each cell")
    return np.minimum((s * segments).astype(int), segments - 1)


def _bootstrap_ci(values):
    good = np.asarray(values, float)
    good = good[np.isfinite(good)]
    return (tuple(np.quantile(good, [.025, .975])) if len(good) >= 2 else (np.nan, np.nan)), len(good)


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
    c = np.median(np.append(null, obs))
    return min(1.0, (np.sum(np.abs(null - c) >= abs(obs - c)) + 1) / (len(null) + 1))


def evolution_test(ctx, labels, axis, a=1, b=2, n_null=199, rng=None, n_segments=N_SEGMENTS, collapse=True,
                   rank_axis=True, return_null=False, *, n_boot=200):
    """Two-sided test of a composition-normalised trend of the A–B niche along `axis` (e.g. a pathology-grade map).

    axis : per-cell position along the disease axis (any monotone scale; it is ranked unless rank_axis=False).
    effect_ci : approximate 95% spatial-block percentile CI for the observed slope. Resamples
        entire blocks of cell contributions conditional on the measured axis and neighbour graph.
        One block (or fewer than two evaluable resamples) does not give a CI.
    """
    if n_null < 1 or n_boot < 0:
        raise ValueError("need at least one null draw and a nonnegative bootstrap count")
    rng = np.random.default_rng(0 if rng is None else rng)
    lab = collapse_labels(labels, a, b) if collapse else np.asarray(labels, np.int8)
    s = rank01(axis) if rank_axis else np.asarray(axis, float)
    bins = _bins(s, n_segments, ctx.n)
    obs = _slope(_bin_totals(ctx, lab, bins, n_segments))
    nl = np.array([_slope(_bin_totals(ctx, block_permute(ctx, lab, rng), bins, n_segments))
                   for _ in range(n_null)])
    samples = []
    if n_boot and np.isfinite(obs) and len(ctx.blocks) >= 2:
        _, tile = np.unique(ctx.block_id, return_inverse=True)
        nb = len(ctx.blocks)
        totals = _bin_totals(ctx, lab, tile*n_segments + bins, nb*n_segments).reshape(4, nb, n_segments)
        for _ in range(n_boot):
            w = np.bincount(rng.integers(nb, size=nb), minlength=nb)
            samples.append(_slope(w @ totals))
    p = p_two_sided(obs, nl)
    ci, valid = _bootstrap_ci(samples)
    out = dict(statistic=obs, effect=obs, effect_ci=ci, p=p, p_two_sided=p, n_A=int((lab == 1).sum()),
               n_B=int((lab == 2).sum()), null_model="N4", p_method="two-sided Monte Carlo, pooled median",
               n_null=n_null, n_null_valid=int(np.isfinite(nl).sum()), n_boot=n_boot, n_boot_valid=valid,
               ci_method="spatial-block percentile; fixed axis and graph")
    if return_null:
        out["null"] = nl
    return out
