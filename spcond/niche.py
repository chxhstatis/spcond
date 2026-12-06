"""Finite Monte Carlo tests of local A–B association, conditional on a window's cell geometry."""
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from .context import zs


def collapse_labels(labels, a, b):
    """Map arbitrary labels to 0 = other, 1 = A, 2 = B."""
    lab = np.asarray(labels)
    if lab.ndim != 1 or a == b:
        raise ValueError("provide a vector of labels and two distinct focal types")
    out = np.zeros(len(lab), np.int8)
    out[lab == a] = 1
    out[lab == b] = 2
    return out


def _labels(ctx, labels):
    lab = np.asarray(labels)
    if lab.shape != (ctx.n,) or not np.isin(lab, [0, 1, 2]).all():
        raise ValueError("collapsed labels must be one value in {0,1,2} per cell")
    return lab.astype(np.int8, copy=False)


def _ratio(ctx, lab, min_a, min_b, min_non_isolated_a):
    a, b = lab == 1, lab == 2
    ok = a & (ctx.deg > 0)
    if a.sum() < min_a or b.sum() < min_b or ok.sum() < min_non_isolated_a:
        return np.nan
    fractions = (ctx.NB @ b.astype(np.float32))[ok] / ctx.deg[ok]
    return float(fractions.mean(dtype=float) / b.mean())


def niche_ratio(ctx, lab, *, min_a=20, min_b=20, min_non_isolated_a=20):
    """Observed Q: mean non-isolated A-anchor B fraction / region-wide B fraction."""
    for name, val in (("min_a", min_a), ("min_b", min_b), ("min_non_isolated_a", min_non_isolated_a)):
        _positive_int(name, val)
    return _ratio(ctx, _labels(ctx, lab), min_a, min_b, min_non_isolated_a)


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _generator(rng):
    return np.random.default_rng(0 if rng is None else rng)


def _seeds(rng, size):
    return rng.integers(0, np.iinfo(np.int64).max, size=size)


def _mode(null_mode, that, cov_geometry):
    if null_mode not in ("N3c", "N3_comp", "N0", "N_comp2", "N_comp3"):
        raise ValueError(f"unknown null_mode: {null_mode!r}")
    if cov_geometry not in ("disk", "annulus"):
        raise ValueError("cov_geometry must be 'annulus' or 'disk'")
    return "N3_comp" if null_mode == "N3c" and that is None else null_mode


def _geometry(mode, cov_geometry):
    if mode == "N0":
        return "none"
    return "disk" if mode in ("N_comp2", "N_comp3") else cov_geometry


def _mask(ctx, values, name):
    mask = np.asarray(values)
    if mask.shape != (ctx.n,) or not np.isin(mask, [0, 1]).all():
        raise ValueError(f"{name} must be a per-cell boolean mask from broad anatomical typing")
    return mask.astype(np.float32, copy=False)


def _strata(ctx, mode, epithelial, muscle_nerve):
    # Historical oral surrogates use the full composition disk, not A/B labels
    # or an annulus. A fraction exactly at the cutoff is in the high stratum.
    epi = _mask(ctx, epithelial, "epithelial")
    outer = ctx.NBreg_full
    epithelial_zone = outer @ epi >= 0.5 * ctx.degreg
    strata = epithelial_zone.astype(np.int8)
    if mode == "N_comp3":
        mus = _mask(ctx, muscle_nerve, "muscle_nerve")
        if np.any((epi != 0) & (mus != 0)):
            raise ValueError("epithelial and muscle_nerve cell masks must be disjoint")
        strata[(~epithelial_zone) & (outer @ mus >= 0.25 * ctx.degreg)] = 2
    return strata


def _design(ctx, lab, that, mode, cov_geometry):
    graph, deg = ((ctx.NBann, ctx.degann) if cov_geometry == "annulus"
                  else (ctx.NBreg_full, ctx.degreg))
    columns = [ctx.lDc]
    if mode == "N3c":
        that = np.asarray(that, float)
        if that.shape != (ctx.n,) or not np.isfinite(that).all():
            raise ValueError("technical must be a finite field with one value per cell")
        columns.extend((that, that**2, ctx.lDc * that))
    for label in (1, 2):
        columns.append((graph @ (lab == label).astype(np.float32)) / deg)
    return np.column_stack([zs(col) for col in columns])


class _NullDraw:
    """Fitted once; draw with a private Generator to avoid sharing random state between jobs."""

    def __init__(self, lab, mode, rng, strata=None, model=None, X=None, fit_status="not_applicable"):
        self.lab, self.null_mode, self.rng = lab, mode, rng
        self.fit_status = fit_status
        self.strata = strata
        self.groups = [] if strata is None else [np.flatnonzero(strata == s) for s in np.unique(strata)]
        self.classes = None if model is None else model.classes_
        self.probabilities = None if model is None else model.predict_proba(X)
        self.cdf = None if model is None else np.cumsum(self.probabilities[:, :-1], axis=1)

    def __call__(self, rng=None):
        rng = self.rng if rng is None else rng
        if self.cdf is not None:
            return self.classes[(rng.random(len(self.lab))[:, None] >= self.cdf).sum(axis=1)]
        if self.strata is None:
            return rng.permutation(self.lab)
        out = self.lab.copy()
        for group in self.groups:
            out[group] = rng.permutation(self.lab[group])
        return out


def conditional_null(ctx, lab, that, rng, *, null_mode="N3c", cov_geometry="annulus",
                     epithelial=None, muscle_nerve=None):
    """Construct a null generator on observed 0/1/2 labels; None for a single-class model fit.

    N3c fits standardized log depth, T, T², depth × T and regional A/B fractions.
    Missing T selects N3_comp (depth + composition). Fitted models preserve abundance
    in expectation, not exactly. N0 permutes labels globally. N_comp2/3 permute within
    epithelial/stromal or epithelial/lamina/deep anatomical strata (see `niche_test`).
    The generator exposes ``probabilities`` and ``classes`` for fitted models and
    ``fit_status`` for convergence auditing.
    """
    lab = _labels(ctx, lab)
    mode = _mode(null_mode, that, cov_geometry)
    rng = _generator(rng)
    if mode == "N0":
        return _NullDraw(lab, mode, rng)
    if mode in ("N_comp2", "N_comp3"):
        return _NullDraw(lab, mode, rng, strata=_strata(ctx, mode, epithelial, muscle_nerve))
    if np.unique(lab).size < 2:
        return None
    X = _design(ctx, lab, that, mode, cov_geometry)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = LogisticRegression(max_iter=300, C=10.0).fit(X, lab)
    converged = True
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            converged = False
        else:
            warnings.warn(warning.message, warning.category, stacklevel=2)
    return _NullDraw(lab, mode, rng, model=model, X=X,
                     fit_status="converged" if converged else "convergence_warning")


def p_upper(obs, null):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not len(null) or not np.isfinite(obs):
        return np.nan
    return (np.sum(null >= obs) + 1) / (len(null) + 1)


def _mc_stat(ctx, model, limits, seed):
    return _ratio(ctx, model(np.random.default_rng(seed)), *limits)


def _log_effect(q, center):
    # Do not add an arbitrary epsilon to zero observed contacts.
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(q) - np.log(center)


def _block_effects(ctx, lab, center, n_boot, rng):
    """Resample observed spatial block totals; geometry and fitted null reference are fixed."""
    draws = np.full(n_boot, np.nan)
    if n_boot == 0 or len(ctx.blocks) < 2 or not center > 0:
        return draws
    group = np.unique(ctx.block_id, return_inverse=True)[1]
    anchor = (lab == 1) & (ctx.deg > 0)
    b = lab == 2
    frac = (ctx.NB @ b.astype(np.float32))[anchor] / ctx.deg[anchor]
    ng = len(ctx.blocks)
    totals = np.column_stack((np.bincount(group), np.bincount(group[b], minlength=ng),
                              np.bincount(group[anchor], minlength=ng),
                              np.bincount(group[anchor], frac, minlength=ng)))
    for start in range(0, n_boot, 64):
        size = min(64, n_boot - start)
        indices = rng.integers(ng, size=(size, ng))
        n, nb, na, f = totals[indices].sum(axis=1).T
        valid = (nb > 0) & (na > 0)
        draws[start:start + size][valid] = _log_effect(f[valid] / na[valid] * n[valid] / nb[valid], center)
    return draws


def _percentile95(draws):
    # An empirical order statistic admits -inf for zero contacts; interpolation
    # between two infinite endpoints would spuriously produce NaN.
    draws = np.sort(draws[~np.isnan(draws)])
    if len(draws) < 2:
        return (np.nan, np.nan)
    idx = np.maximum(0, np.ceil(np.array([0.025, 0.975]) * len(draws)).astype(int) - 1)
    return tuple(map(float, draws[idx]))


def niche_test(ctx, labels, a=1, b=2, technical=None, n_null=199, rng=None, collapse=True, return_null=False,
               *, null_mode="N3c", cov_geometry="annulus", min_a=20, min_b=20, min_non_isolated_a=20,
               epithelial=None, muscle_nerve=None, n_jobs=1, n_boot=199, return_bootstrap=False):
    """Test association using two inclusive, add-one Monte Carlo tails (twice the smaller, capped at 1).

    ``p`` and ``p_two_sided`` are two-sided; ``p_enrichment`` / ``p_depletion`` are directional
    diagnostics. These sampled nulls are not exact enumeration. Thresholds apply to observed
    and simulated maps; n_null_valid gives the denominator before the add-one correction.
    ``effect`` = log(Q) − log(median Q*). Its approximate 95% percentile CI resamples spatial
    blocks inside this window with geometry and fitted null median fixed; it is neither
    a patient-level interval nor a null predictive interval. n_boot=0 omits estimation of the CI.

    With no technical field, N3c uses N3_comp, never unrestricted permutation. N0 must be
    requested explicitly. N_comp2/3 take independent broad-type boolean masks ``epithelial``
    and (N_comp3 only) ``muscle_nerve``. fEPI ≥ .5 in the full l_reg disk defines epithelium;
    N_comp3 further distinguishes non-epithelial zones with fMUSNRV ≥ .25. For fitted models
    cov_geometry='annulus' uses (r_stat,l_reg]; 'disk' uses (0,l_reg].
    """
    limits = (min_a, min_b, min_non_isolated_a)
    for name, value in zip(("n_null", "min_a", "min_b", "min_non_isolated_a"), (n_null, *limits)):
        _positive_int(name, value)
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 0 or n_boot == 1:
        raise ValueError("n_boot must be zero or an integer >= 2")
    if not isinstance(n_jobs, (int, np.integer)) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    lab = _labels(ctx, collapse_labels(labels, a, b) if collapse else labels)
    mode = _mode(null_mode, technical, cov_geometry)
    rng = _generator(rng)
    obs = _ratio(ctx, lab, *limits)
    valid = nl = np.empty(0)
    fit_status, status = "not_fitted", "insufficient_support"
    if np.isfinite(obs):
        model = conditional_null(ctx, lab, technical, rng, null_mode=mode, cov_geometry=cov_geometry,
                                 epithelial=epithelial, muscle_nerve=muscle_nerve)
        fit_status = model.fit_status
        if fit_status == "convergence_warning":
            status = "nonconverged"
        else:
            seeds = _seeds(rng, n_null)
            if n_jobs == 1:
                nl = np.fromiter((_mc_stat(ctx, model, limits, s) for s in seeds), float, count=n_null)
            else:
                nl = np.array(Parallel(n_jobs=n_jobs, prefer="threads")(
                    delayed(_mc_stat)(ctx, model, limits, s) for s in seeds))
            valid = nl[np.isfinite(nl)]
            status = "ok" if len(valid) == n_null else "partial_null" if len(valid) else "no_valid_null"
    upper = lower = p = center = effect = np.nan
    if valid.size:
        upper = float((np.count_nonzero(valid >= obs) + 1) / (len(valid) + 1))
        lower = float((np.count_nonzero(valid <= obs) + 1) / (len(valid) + 1))
        p = min(1., 2 * min(upper, lower))
        center = float(np.median(valid))
        effect = float(_log_effect(obs, center))
    boot = _block_effects(ctx, lab, center, n_boot, rng)
    out = dict(statistic=obs, p=p, p_two_sided=p, p_enrichment=upper, p_depletion=lower,
               p_method="finite Monte Carlo, doubled smaller inclusive add-one tail",
               effect=effect, effect_measure="log(Q) - log(median Q*)", null_median=center,
               effect_ci95=_percentile95(boot), effect_ci_method="spatial block percentile; fixed graph and null median",
               n_boot_valid=int(np.count_nonzero(~np.isnan(boot))), n_boot=n_boot,
               n_A=int((lab == 1).sum()), n_B=int((lab == 2).sum()),
               n_non_isolated_A=int(np.count_nonzero((lab == 1) & (ctx.deg > 0))),
               null_model=mode, null_mode=mode, requested_null_mode=null_mode,
               fallback_reason="no_technical_field" if mode != null_mode else None,
               cov_geometry=_geometry(mode, cov_geometry), status=status, fit_status=fit_status,
               n_null=n_null, n_null_valid=len(valid))
    if return_null:
        out["null"] = nl
    if return_bootstrap:
        out["bootstrap_effects"] = boot
    return out
