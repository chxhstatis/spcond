"""Applicability check on real data: probe-defined pseudo-types.

Pseudo-types are defined from non-gene features only, so no biological niche can exist between them. The non-gene
features are split at random into thirds; the top 10 % of cells by the depth-normalised count of the first third are
pseudo-type A, those of the second third are pseudo-type B (cells in both are assigned at random), and the technical
field is built from the remaining third. If the conditional null still calls a niche between A and B in more than 10 %
of the splits, the non-gene features of that region do not behave as one technical field, and niche results there
should be read as descriptions rather than as calibrated tests.
"""
import numpy as np
from scipy import sparse
from .niche import niche_ratio, conditional_null, p_upper


def pseudotype_control(ctx, neg_matrix, n_splits=40, n_null=199, top=0.10, M=20, rng=None, alpha=0.05, bound=0.10):
    """Rejection rate of the niche test between probe-defined pseudo-types.

    Parameters
    ----------
    ctx : SpatialContext of a region with <=8000 cells.
    neg_matrix : (n, n_features) counts of the non-gene features, one column per feature (>=6 features).
    Returns dict(rate_conditional, rate_free, passed, table); `passed` is rate_conditional <= bound.
    """
    rng = np.random.default_rng() if rng is None else rng
    ng = sparse.csc_matrix(neg_matrix); n, nfeat = ng.shape
    if n != ctx.n:
        raise ValueError("neg_matrix rows differ from the number of cells")
    if nfeat < 6:
        raise ValueError("need >=6 non-gene features to split into thirds")
    D = ctx.D

    def top_cells(c):
        sc = np.log1p(1e4 * c / np.maximum(D, 1)) + rng.random(n) * 1e-9
        sel = np.zeros(n, bool); sel[np.argsort(-sc)[:int(top * n)]] = True
        return sel

    rows = []
    for k in range(n_splits):
        thirds = np.array_split(rng.permutation(nfeat), 3)
        c1, c2, c3 = (np.asarray(ng[:, t].sum(1)).ravel().astype(float) for t in thirds)
        a, b = top_cells(c1), top_cells(c2)
        lab = np.zeros(n, np.int8); lab[a] = 1; lab[b] = 2
        both = a & b
        if both.any():
            lab[both] = np.where(rng.random(int(both.sum())) < 0.5, 1, 2).astype(np.int8)
        obs = niche_ratio(ctx, lab)
        for nm, th in (("free", None), ("conditional", ctx.technical_field(c3, M))):
            gen = conditional_null(ctx, lab, th, rng)
            nl = np.array([niche_ratio(ctx, gen()) for _ in range(n_null)], float) if gen is not None else np.array([])
            rows.append(dict(split=k, null=nm, statistic=obs, p=p_upper(obs, nl) if len(nl) else np.nan))
    rate = {nm: float(np.mean([r["p"] < alpha for r in rows if r["null"] == nm])) for nm in ("free", "conditional")}
    return dict(rate_conditional=rate["conditional"], rate_free=rate["free"], passed=bool(rate["conditional"] <= bound),
                n_splits=n_splits, table=rows)
