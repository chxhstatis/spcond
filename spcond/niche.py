"""Niche test: is type A surrounded by type B more than expected, beyond technical artefacts and large-scale composition?

Statistic (ratio): mean over A cells with ≥1 neighbour of (fraction of B among neighbours within r_stat), divided by the
overall B fraction. Null (conditional null, 'N3c'): fit a multinomial logistic model of cell type on depth, technical field,
their square and interaction, and the A / B fractions within 150 µm; redraw every cell's type independently from its fitted
probabilities. The null keeps abundance, large-scale composition and technical intensity, and removes local arrangement.
Benchmark: false-positive rate ≤0.10 on 14/14 tissue regions when the coupling of gene-defined labels to the technical
field is c ≤ 0.5, with the power of free permutation.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from .context import zs


def collapse_labels(labels, a, b):
    """Map arbitrary labels to 0 = other, 1 = A, 2 = B."""
    lab = np.asarray(labels)
    out = np.zeros(len(lab), np.int8)
    out[lab == a] = 1
    out[lab == b] = 2
    return out


def _niche(ctx, lab):
    A = lab == 1
    B = (lab == 2).astype(np.float32)
    ok = A & (ctx.deg > 0)
    return float(((ctx.NB @ B)[ok] / ctx.deg[ok]).mean()) if ok.sum() >= 10 else np.nan


def niche_ratio(ctx, lab):
    pb = float((lab == 2).mean())
    v = _niche(ctx, lab)
    return v / pb if (pb > 0 and np.isfinite(v)) else np.nan


def _draw_cond(P, cls, rng):
    u = rng.random(len(P))[:, None]
    idx = (np.cumsum(P, 1) < u).sum(1)
    return cls[np.minimum(idx, len(cls) - 1)].astype(np.int8)


def conditional_null(ctx, lab, that, rng):
    """Return a function drawing one N3c null labelling, or None if the model cannot be fitted.
    `that=None` gives the free label permutation (N0), kept only for comparison."""
    if that is None:
        return lambda: rng.permutation(lab)
    fa = np.asarray(ctx.NBreg @ (lab == 1).astype(np.float32)).ravel() / ctx.degreg
    fb = np.asarray(ctx.NBreg @ (lab == 2).astype(np.float32)).ravel() / ctx.degreg
    X = np.column_stack([ctx.lDc, that, that**2, ctx.lDc * that, zs(fa), zs(fb)])
    try:
        m = LogisticRegression(max_iter=300, C=10.0).fit(X, lab)
        P, cls = m.predict_proba(X), m.classes_
    except Exception:
        return None
    return lambda: _draw_cond(P, cls, rng)


def p_upper(obs, null):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not len(null) or not np.isfinite(obs):
        return np.nan
    return (np.sum(null >= obs) + 1) / (len(null) + 1)


def niche_test(ctx, labels, a=1, b=2, technical=None, n_null=199, rng=None, collapse=True, return_null=False):
    """One-sided test that A cells have more B neighbours than expected.

    Parameters
    ----------
    ctx : SpatialContext of a region with ≤8000 cells (larger regions: wholeslide_niche).
    labels : per-cell labels; A and B are given by `a`, `b` (set collapse=False if labels are already 0/1/2).
    technical : technical field T̂ (ctx.technical_field(neg_counts)); None runs the free permutation (not recommended).
    Returns dict(statistic, p, n_A, n_B, null=...).
    """
    rng = np.random.default_rng() if rng is None else rng
    lab = collapse_labels(labels, a, b) if collapse else np.asarray(labels, np.int8)
    obs = niche_ratio(ctx, lab)
    gen = conditional_null(ctx, lab, technical, rng)
    nl = np.array([niche_ratio(ctx, gen()) for _ in range(n_null)], float) if gen is not None else np.array([])
    out = dict(statistic=obs, p=p_upper(obs, nl) if len(nl) else np.nan,
               n_A=int((lab == 1).sum()), n_B=int((lab == 2).sum()), null_model="N3c" if technical is not None else "N0 (free)")
    if return_null:
        out["null"] = nl
    return out
