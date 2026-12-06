"""Whole-section analysis: split into windows of ≤8000 cells, test each window independently, combine.

Windows: recursive median bisection along the longer side of the current bounding box until every window has ≤cap cells.
Graphs, covariates and null draws are window-local; nearby windows need not be statistically independent.
Equal-weight clipped ACAT is an approximate omnibus combination, not a test of a common signed effect.
Bonferroni is a conservative alternative; unadjusted Stouffer assumes independent windows.
"""
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm
from .context import SpatialContext, MAX_CELLS_VALIDATED
from .niche import niche_test, collapse_labels, _generator, _seeds, _percentile95, _positive_int
from .evolution import evolution_test


def split_windows(xy, idx=None, cap=MAX_CELLS_VALIDATED):
    _positive_int("cap", cap)
    xy = np.asarray(xy, float)
    idx = np.arange(len(xy)) if idx is None else np.asarray(idx)
    if len(idx) <= cap:
        return [idx]
    P = xy[idx]
    ax = int(np.argmax(P.max(0) - P.min(0)))
    order = idx[np.argsort(P[:, ax], kind="stable")]
    h = len(order) // 2
    return split_windows(xy, order[:h], cap) + split_windows(xy, order[h:], cap)


def combine_pvalues(ps, method="acat", n_null=199, symmetric_clip=True):
    """Combine finite window p-values; symmetric clipping at 1/(n_null+1) by default.

    symmetric_clip=False restores the historical upper endpoint 1 − 0.5/(n_null+1).
    Bonferroni never clips. Missing windows are not counted as evidence.
    """
    _positive_int("n_null", n_null)
    if method not in ("acat", "bonferroni", "stouffer"):
        raise ValueError(f"unknown combination: {method!r}")
    ps = np.asarray([p for p in ps if np.isfinite(p)], float)
    if np.any((ps < 0) | (ps > 1)):
        raise ValueError("finite p-values must lie in [0, 1]")
    if not len(ps):
        return np.nan
    if method == "bonferroni":
        return float(min(1.0, len(ps) * ps.min()))
    lo = 1.0 / (n_null + 1)
    pc = np.clip(ps, lo, 1.0 - (lo if symmetric_clip else 0.5 * lo))
    if method == "acat":
        return float(0.5 - np.arctan(np.mean(np.tan((0.5 - pc) * np.pi))) / np.pi)
    return float(norm.sf(norm.isf(pc).sum() / np.sqrt(len(pc))))


def _window_results(xy, cap, rng, n_jobs, analyze):
    windows = split_windows(xy, cap=cap)
    seeds = _seeds(_generator(rng), len(windows))
    if n_jobs == 1:
        return [analyze(w, s) for w, s in zip(windows, seeds)]
    # Process isolation also keeps window-local fit warning capture independent.
    return Parallel(n_jobs=n_jobs, prefer="processes")(delayed(analyze)(w, s) for w, s in zip(windows, seeds))


def _vector(values, n, name):
    values = np.asarray(values)
    if values.shape != (n,):
        raise ValueError(f"{name} must have one value per cell")
    return values


def wholeslide_niche(xy, depth, neg_counts, labels, a=1, b=2, cap=MAX_CELLS_VALIDATED, n_null=199, rng=None,
                     method="acat", collapse=True, *, symmetric_clip=True, null_mode="N3c", cov_geometry="annulus",
                     min_a=20, min_b=20, min_non_isolated_a=20, epithelial=None, muscle_nerve=None,
                     n_jobs=1, mc_n_jobs=1, n_boot=199):
    """Window-local tests with deterministic window (n_jobs) and MC (mc_n_jobs) parallelism.

    p combines two-sided tests, not evidence for a common direction. n_windows counts all
    attempted windows; n_tested_windows and n_effect_windows give the denominators for
    p and the signed summary respectively. direction_consistent is true only if every
    estimable effect is strictly positive or every one is strictly negative.
    The median-effect interval is a within-slide, window-stratified spatial block
    percentile interval: it conditions on the selected windows, graphs and fitted null
    medians, ignoring residual dependence across boundaries. It is not a population CI.
    """
    xy = np.asarray(xy, float)
    depth = _vector(depth, len(xy), "depth")
    lab = _vector(collapse_labels(labels, a, b) if collapse else labels, len(xy), "labels")
    neg = None if neg_counts is None else _vector(neg_counts, len(xy), "neg_counts")
    epi = None if epithelial is None else _vector(epithelial, len(xy), "epithelial")
    mus = None if muscle_nerve is None else _vector(muscle_nerve, len(xy), "muscle_nerve")

    def analyze(w, seed):
        ctx = SpatialContext(xy[w], depth[w])
        field = ctx.technical_field(neg[w]) if null_mode == "N3c" and neg is not None else None
        return dict(n=len(w), **niche_test(ctx, lab[w], technical=field, n_null=n_null, rng=seed, collapse=False,
                                          null_mode=null_mode, cov_geometry=cov_geometry,
                                          min_a=min_a, min_b=min_b, min_non_isolated_a=min_non_isolated_a,
                                          epithelial=None if epi is None else epi[w],
                                          muscle_nerve=None if mus is None else mus[w], n_jobs=mc_n_jobs,
                                          n_boot=n_boot, return_bootstrap=True))

    per = _window_results(xy, cap, rng, n_jobs, analyze)
    effects = np.array([q["effect"] for q in per])
    estimable = ~np.isnan(effects)
    boots = [q.pop("bootstrap_effects") for q in per]
    effects = effects[estimable]
    with np.errstate(invalid="ignore"):
        median = float(np.median(effects)) if effects.size else np.nan
        # A replicate missing any contributing window cannot estimate this same median.
        median_draws = np.median(np.stack([b for b, keep in zip(boots, estimable) if keep]), axis=0
                                 ) if effects.size and n_boot else np.empty(0)
    n_pos, n_eff = int(np.count_nonzero(effects > 0)), len(effects)
    def combine(key):
        return combine_pvalues((q[key] for q in per), method, n_null, symmetric_clip)
    p = combine("p_two_sided")
    return dict(p=p, p_two_sided=p, p_enrichment=combine("p_enrichment"), p_depletion=combine("p_depletion"),
                method=method, symmetric_clip=symmetric_clip, windows=per, n_windows=len(per),
                n_tested_windows=int(sum(np.isfinite(q["p"]) for q in per)), n_effect_windows=n_eff,
                median_window_effect=median, median_window_effect_ci95=_percentile95(median_draws),
                median_window_effect_ci_method="window-stratified block percentile; fixed window graphs and null medians",
                n_pos_windows=n_pos, n_negative_windows=int(np.count_nonzero(effects < 0)),
                n_zero_windows=int(np.count_nonzero(effects == 0)), n_boot_valid=int(np.count_nonzero(~np.isnan(median_draws))),
                direction_consistent=bool(n_pos == n_eff or np.all(effects < 0)) if n_eff else None)


def wholeslide_evolution(xy, depth, labels, axis, a=1, b=2, cap=MAX_CELLS_VALIDATED, n_null=199, rng=None,
                         method="acat", collapse=True, *, symmetric_clip=True, n_jobs=1):
    """Combine two-sided progression tests with the axis ranked inside each window."""
    xy = np.asarray(xy, float)
    depth = _vector(depth, len(xy), "depth")
    axis = _vector(axis, len(xy), "axis")
    lab = _vector(collapse_labels(labels, a, b) if collapse else labels, len(xy), "labels")

    def analyze(w, seed):
        ctx = SpatialContext(xy[w], depth[w])
        return dict(n=len(w), **evolution_test(ctx, lab[w], axis[w], n_null=n_null,
                                               rng=np.random.default_rng(seed), collapse=False))

    per = _window_results(xy, cap, rng, n_jobs, analyze)
    p = combine_pvalues((q["p"] for q in per), method, n_null, symmetric_clip)
    return dict(p=p, p_two_sided=p, method=method, symmetric_clip=symmetric_clip, windows=per, n_windows=len(per))
