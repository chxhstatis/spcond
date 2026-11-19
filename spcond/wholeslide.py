"""Whole-section analysis: split into windows of ≤8000 cells, test each window independently, combine.

Windows: recursive median bisection along the longer side of the current bounding box until every window has ≤cap cells.
Each window is analysed as an independent dataset (all graphs, covariates, technical field and nulls are window-local).
Combination: Cauchy combination (ACAT; Liu & Xie, JASA 2020, PMID 33012899) is the default — valid under dependence
between windows; Bonferroni is the conservative alternative; Stouffer is provided only to show that adding the evidence
of correlated windows re-inflates false positives (4/14 regions controlled in the benchmark), and should not be used.
Benchmarked up to 64,000 cells (8 windows): niche 13/14 and 7/8 regions, evolution 14/14 and 8/8; evolution power falls to
about 27% of a single whole-region test.
"""
import numpy as np
from scipy.stats import norm
from .context import SpatialContext, MAX_CELLS_VALIDATED
from .niche import niche_test, collapse_labels
from .evolution import evolution_test, rank01


def split_windows(xy, idx=None, cap=MAX_CELLS_VALIDATED):
    xy = np.asarray(xy, float)
    idx = np.arange(len(xy)) if idx is None else np.asarray(idx)
    if len(idx) <= cap:
        return [idx]
    P = xy[idx]
    ax = int(np.argmax(P.max(0) - P.min(0)))
    order = idx[np.argsort(P[:, ax], kind="stable")]
    h = len(order) // 2
    return split_windows(xy, order[:h], cap) + split_windows(xy, order[h:], cap)


def combine_pvalues(ps, method="acat", n_null=199):
    """Combine window p-values. p are clipped to [1/(n_null+1), 1 − 0.5/(n_null+1)] before ACAT / Stouffer."""
    ps = np.asarray([p for p in ps if np.isfinite(p)], float)
    if not len(ps):
        return np.nan
    if method == "bonferroni":
        return float(min(1.0, len(ps) * ps.min()))
    pc = np.clip(ps, 1.0 / (n_null + 1), 1 - 0.5 / (n_null + 1))
    if method == "acat":
        return float(0.5 - np.arctan(np.mean(np.tan((0.5 - pc) * np.pi))) / np.pi)
    if method == "stouffer":
        return float(norm.sf(norm.isf(pc).sum() / np.sqrt(len(pc))))
    raise ValueError(method)


def _windows(xy, cap):
    return split_windows(xy, None, cap)


def wholeslide_niche(xy, depth, neg_counts, labels, a=1, b=2, cap=MAX_CELLS_VALIDATED, n_null=199, rng=None,
                     method="acat", collapse=True):
    """Niche test on a region of any size: windows of ≤cap cells, N3c in each, combined by `method`."""
    rng = np.random.default_rng() if rng is None else rng
    xy = np.asarray(xy, float); depth = np.asarray(depth, float); neg = np.asarray(neg_counts, float)
    lab = collapse_labels(labels, a, b) if collapse else np.asarray(labels, np.int8)
    per = []
    for w in _windows(xy, cap):
        ctx = SpatialContext(xy[w], depth[w])
        th = ctx.technical_field(neg[w])
        r = niche_test(ctx, lab[w], technical=th, n_null=n_null, rng=rng, collapse=False)
        per.append(dict(n=len(w), statistic=r["statistic"], p=r["p"]))
    return dict(p=combine_pvalues([q["p"] for q in per], method, n_null), method=method, windows=per)


def wholeslide_evolution(xy, depth, labels, axis, a=1, b=2, cap=MAX_CELLS_VALIDATED, n_null=199, rng=None,
                         method="acat", collapse=True):
    """Along-progression test on a region of any size. The axis is re-ranked inside each window (as validated)."""
    rng = np.random.default_rng() if rng is None else rng
    xy = np.asarray(xy, float); depth = np.asarray(depth, float); axis = np.asarray(axis, float)
    lab = collapse_labels(labels, a, b) if collapse else np.asarray(labels, np.int8)
    per = []
    for w in _windows(xy, cap):
        ctx = SpatialContext(xy[w], depth[w])
        r = evolution_test(ctx, lab[w], rank01(axis[w]), n_null=n_null, rng=rng, collapse=False, rank_axis=False)
        per.append(dict(n=len(w), statistic=r["statistic"], p=r["p"]))
    return dict(p=combine_pvalues([q["p"] for q in per], method, n_null), method=method, windows=per)
