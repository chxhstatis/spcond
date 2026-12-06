"""Figure 7 observed local-stratum contrast; effects are in percentage points (pp).

These descriptive contrasts do not remove unmeasured confounding. Do not pass
independent cores as a single footprint or use shifted grids as replicates.
"""

from math import gcd
from functools import reduce
from numbers import Integral

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.spatial import cKDTree


_SHIFTS = (("primary", (0, 0)), ("shift_x", (0.5, 0)),
           ("shift_y", (0, 0.5)), ("shift_xy", (0.5, 0.5)))


def local_contrast(xy, depth, p_mask, i_mask, target_mask, *, tile_size=150.,
                   min_per_group=3, origin=None):
    """Contrast P minus I in one full footprint, including neighbors across tiles.

    ``xy`` is n-by-2 in µm; the three disjoint boolean masks and positive
    transcript depths refer to *all* cells. Only assigned P/I anchors with
    other cells in both the ≤30 µm disk and the (30, 150] µm annulus qualify.
    Strata cross a square grid (origin defaults to the footprint minimum)
    with depth and annular target fraction above their respective medians
    across eligible anchors in this footprint. Median ties stay together.

    Returns a DataFrame with one row for each of four grids. Within supported
    strata, mean per-anchor disk target fractions share overlap weights
    w_s = nP*nI/(nP+nI). ``paired_anchors`` is the sum of min(nP,nI) over
    supported strata (potential pairs). ``variance_pp2`` is the plug-in sum
    of (w_s/sum(w))²*(sP²/nP+sI²/nI), using unbiased within-group sample
    variances in pp². This is a working independent-anchor variance, not a
    spatially robust SE. It is undefined if a supported group is a singleton.
    No overlap or no annotated target anywhere in the core gives NaN, not
    zero. Zero local fractions with targets annotated elsewhere are retained.
    """
    xy = np.asarray(xy, dtype=float)
    depth = np.asarray(depth, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("xy must be a nonempty finite (n, 2) array in µm")
    if depth.shape != (len(xy),) or not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("depth must contain one positive finite value per cell")
    p, i, target = map(np.asarray, (p_mask, i_mask, target_mask))
    if any(m.dtype != bool or m.shape != depth.shape for m in (p, i, target)):
        raise ValueError("p_mask, i_mask, target_mask must be aligned boolean vectors")
    if np.any((p & i) | ((p | i) & target)):
        raise ValueError("anchor groups and target must be disjoint")
    if not np.isfinite(tile_size) or tile_size <= 0:
        raise ValueError("tile_size must be positive and finite")
    if not isinstance(min_per_group, Integral) or min_per_group < 1:
        raise ValueError("min_per_group must be a positive integer")
    origin = xy.min(axis=0) if origin is None else np.asarray(origin, dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("origin must contain two finite coordinates")

    anchors = np.flatnonzero(p | i)
    points = xy[anchors]
    tree = cKDTree(xy)
    # Remove only the anchor itself, not distinct cells with coincident centroids.
    inner = tree.query_ball_point(points, 30., return_length=True) - 1
    ann = tree.query_ball_point(points, 150., return_length=True) - 1 - inner
    ok = (inner > 0) & (ann > 0)
    anchors, points = anchors[ok], points[ok]
    group = p[anchors]
    target_tree = cKDTree(xy[target])
    b = target_tree.query_ball_point(points, 30., return_length=True)
    y = 100. * b / inner[ok]
    ann_frac = (target_tree.query_ball_point(points, 150., return_length=True) - b) / ann[ok]
    depth_median = np.median(depth[anchors]) if anchors.size else np.nan
    ann_median = np.median(ann_frac) if anchors.size else np.nan
    strata = np.empty((len(anchors), 4), dtype=np.int64)
    strata[:, 2] = depth[anchors] > depth_median
    strata[:, 3] = ann_frac > ann_median
    rel = (points - origin) / tile_size
    base = dict(perivascular_total=int(group.sum()), inflammatory_total=int((~group).sum()),
                n_assigned=int(ok.size), n_target=int(target.sum()),
                depth_median=depth_median, annulus_median=ann_median,
                unstratified_delta_pp=(y[group].mean() - y[~group].mean()
                                       if group.any() and (~group).any() else np.nan))
    rows = []
    for name, shift in _SHIFTS:
        strata[:, :2] = np.floor(rel - shift)
        keys, ids = np.unique(strata, axis=0, return_inverse=True)
        ids, ng = ids.ravel(), len(keys)
        counts, means, ss = [], [], []
        for mask in (group, ~group):
            j, values = ids[mask], y[mask]
            count = np.bincount(j, minlength=ng)
            # Center on an actual observed value first. A naive sum/n can give
            # identical nonbinary fractions a spurious, tiny positive variance.
            ref = np.full(ng, np.inf)
            np.minimum.at(ref, j, values)
            d = values - ref[j]
            center = np.divide(np.bincount(j, weights=d, minlength=ng), count,
                               out=np.zeros(ng), where=count > 0)
            counts.append(count)
            means.append(ref + center)
            ss.append(np.bincount(j, weights=(d - center[j])**2, minlength=ng))
        keep = (counts[0] >= min_per_group) & (counts[1] >= min_per_group)
        np_, ni = (c[keep] for c in counts)
        w = np_ * (ni / (np_ + ni))
        total = float(w.sum())
        status = ("no_annotated_target" if not base["n_target"] else
                  "estimable" if total else "no_shared_strata")
        row = dict(base, analysis=name, status=status,
                   n_strata=ng, shared_strata=int(keep.sum()), overlap_weight=total,
                   paired_anchors=int(np.minimum(np_, ni).sum()),
                   perivascular_retained=int(np_.sum()), inflammatory_retained=int(ni.sum()),
                   perivascular_pct=np.nan, inflammatory_pct=np.nan, delta_pp=np.nan,
                   variance_pp2=np.nan)
        if status == "estimable":
            w /= total
            mp, mi = (m[keep] for m in means)
            row.update(perivascular_pct=w @ mp, inflammatory_pct=w @ mi, delta_pp=w @ (mp-mi))
            if (np_ > 1).all() and (ni > 1).all():
                v = ss[0][keep] / np_ / (np_-1) + ss[1][keep] / ni / (ni-1)
                row["variance_pp2"] = (w*w) @ v
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_patients(cores, *, analysis="primary", patient_col="patient", core_col="core"):
    """Equal-weight evaluable cores within each patient, never across grid shifts.

    Takes core rows from ``local_contrast`` with added patient/core IDs, or a
    table with these IDs and ``delta_pp`` (one dataset, already restricted to
    one analysis if ``analysis`` is absent). Keeps patients without overlap.
    Within-patient variance is sum(v_core)/k² for k evaluable independent
    cores, or NaN if any such variance is missing. It is not inferred from
    anchor counts. Optional stratum/retained-anchor support is summed.
    """
    df = pd.DataFrame(cores)
    if "analysis" in df:
        df = df.loc[df["analysis"] == analysis]
    if df.empty:
        raise ValueError("no core rows for requested analysis")
    ids = df[[patient_col, core_col]]
    if ids.isna().any().any() or ids.duplicated().any():
        raise ValueError("expected one row per patient/core with nonmissing identifiers")
    rows = []
    for patient, g in df.groupby(patient_col, sort=False, observed=True):
        y = g["delta_pp"].to_numpy(dtype=float)
        if np.isinf(y).any():
            raise ValueError("delta_pp must be finite or missing")
        valid = g.loc[~np.isnan(y)]
        k = len(valid)
        v = valid["variance_pp2"].to_numpy(dtype=float) if "variance_pp2" in valid else None
        if v is not None and (np.any(v < 0) or np.isinf(v).any()):
            raise ValueError("variance_pp2 must be nonnegative or missing")
        row = dict(patient=patient, available_cores=len(g), evaluable_cores=k,
                   status="estimable" if k else "no_evaluable_core",
                   delta_pp=valid["delta_pp"].mean(),
                   variance_pp2=v.sum()/k**2 if k and v is not None else np.nan)
        for col in ("perivascular_pct", "inflammatory_pct"):
            if col in valid:
                row[col] = valid[col].mean(skipna=False)
        for col in ("shared_strata", "perivascular_retained", "inflammatory_retained",
                    "paired_anchors", "overlap_weight"):
            if col in valid:
                row[col] = valid[col].sum(skipna=False)
        rows.append(row)
    return pd.DataFrame(rows)


def _median_interval(x, confidence):
    # Tightest symmetric order-statistic interval with at least nominal coverage.
    n = len(x)
    k = np.arange(1, n//2 + 1)
    coverage = 1 - 2*stats.binom.cdf(k-1, n, 0.5)
    valid = np.flatnonzero(coverage >= confidence)
    if not len(valid):
        return -np.inf, np.inf, 1.
    j = valid[-1]
    ordered = np.sort(x)
    return ordered[k[j]-1], ordered[-k[j]], coverage[j]


def _signed_rank(x):
    # Conditional on nonzero absolute differences: doubled midranks are integers.
    ranks = (2 * stats.rankdata(np.abs(x))).astype(int)
    small = min(ranks[x > 0].sum(), ranks[x < 0].sum())
    counts = np.zeros(small+1, dtype=np.int64 if len(x) < 63 else object)
    counts[0] = 1
    for r in ranks[ranks <= small]:
        counts[r:] += counts[:-r]
    return float(small/2), min(1., 2*int(counts.sum()) / (1 << len(x)))


def _integer_effects(x):
    # Count boundary ties exactly for the supplied IEEE floats, at any scale.
    ratios = [v.as_integer_ratio() for v in x]
    denom = max((b for _, b in ratios), default=1)
    vals = [a*(denom//b) for a, b in ratios]
    common = reduce(gcd, vals, 0) or 1
    vals = [v//common for v in vals]
    dtype = np.int64 if sum(map(abs, vals)) <= np.iinfo(np.int64).max else object
    return np.asarray(vals, dtype=dtype)


def _subset_sums(weights):
    sums = np.empty(1 << len(weights), dtype=weights.dtype)
    sums[0] = 0
    end = 1
    for w in weights:
        np.add(sums[:end], w, out=sums[end:2*end])
        end *= 2
    return sums


def _sign_flip(x, exact_max_n, n_draws, seed):
    z = _integer_effects(x)
    n = len(z)
    cutoff = min(int(z[z>0].sum()), -int(z[z<0].sum()))
    w = np.abs(z)
    if n <= exact_max_n:
        # Two bounded tables (2048 + 4096 entries for 23 patients). For larger
        # exact requests, stream remaining subsets in Gray-code order.
        left, right = min(n//2, 14), min((n+1)//2, 14)
        a = _subset_sums(w[:left])
        b = _subset_sums(w[left:left+right])
        b.sort()
        extra = w[left+right:]
        partial = 0
        lower = int(np.searchsorted(b, cutoff-a, side="right").sum())
        for k in range(1, 1 << len(extra)):
            toggle = k & -k
            step = int(extra[toggle.bit_length()-1])
            partial += step if (k ^ (k >> 1)) & toggle else -step
            if partial <= cutoff:
                lower += int(np.searchsorted(b, cutoff-partial-a, side="right").sum())
        return dict(method="exact_sign_flip", p=min(1., 2*lower/(1 << n)),
                    n_configurations=1 << n)
    rng = np.random.default_rng(seed)
    upper = int(w.sum()) - cutoff
    hits = 0
    for start in range(0, n_draws, 1024):
        batch = min(1024, n_draws-start)
        s = rng.integers(0, 2, size=(batch, n), dtype=np.int8) @ w
        hits += int(np.count_nonzero((s <= cutoff) | (s >= upper)))
    return dict(method="monte_carlo_sign_flip", p=(hits+1)/(n_draws+1),
                n_draws=n_draws, n_extreme=hits, seed=seed)


def _random_effects(x, v, method, confidence):
    ok = np.isfinite(v) & (v > 0)
    n = int(ok.sum())
    result = dict(method=method, n=n, n_missing_variance=int(np.isnan(v).sum()),
                  n_zero_variance=int((v == 0).sum()), effect=np.nan, ci_low=np.nan,
                  ci_high=np.nan, p=np.nan, tau2=np.nan, ci_method="normal_Wald")
    if n < 2:
        return dict(result, status="insufficient_positive_variances")
    x, v = x[ok], v[ok]
    w = 1/v
    fixed = np.average(x, weights=w)
    if method == "DL":
        q = w @ ((x-fixed)**2)
        # Sum of off-diagonal products avoids cancellation when one weight dominates.
        denom = 2 * (np.cumsum(w)[:-1] @ w[1:]) / w.sum()
        tau2 = max(0., (q - (n-1)) / denom)
    else:
        def deviance(tau2):
            vi = v + tau2
            wi = 1/vi
            return np.log(vi).sum() + np.log(wi.sum()) + wi @ ((x-np.average(x, weights=wi))**2)

        # Restricted error contrasts have covariance eigenvalues >= tau²;
        # beyond ||x - mean(x)||² the restricted deviance is increasing.
        bound = float(np.sum((x-x.mean())**2))
        tau2 = 0.
        if bound:
            fit = optimize.minimize_scalar(lambda t: deviance(t*bound), bounds=(0., 1.),
                                           method="bounded", options={"xatol": 1e-12})
            if fit.fun < deviance(0.):
                tau2 = fit.x * bound
    w = 1/(v + tau2)
    mu, se = np.average(x, weights=w), 1/np.sqrt(w.sum())
    half = stats.norm.ppf((1+confidence)/2) * se
    return dict(result, status="estimable", effect=mu, ci_low=mu-half, ci_high=mu+half,
                p=2*stats.norm.sf(abs(mu)/se), tau2=tau2, se=se)


def summarize_patients(patients, *, confidence=.95, exact_max_n=30, n_draws=99999, seed=0):
    """Two-sided inference on one independent ``delta_pp`` per patient.

    Takes a DataFrame with unique ``patient`` and ``delta_pp`` and optionally
    ``variance_pp2``. Missing effects are counted but not imputed. Sign and
    signed-rank p-values condition on nonzeros; ranks use tied midranks. The
    mean sign-flip is exact through ``exact_max_n`` nonzero effects; otherwise
    it reports a seeded plus-one Monte Carlo p-value. Sign-flip and signed-rank
    require sign symmetry under the null. The signed-rank test reports a
    Hodges–Lehmann pseudomedian with the distribution-free location interval
    under symmetry; the sign-flip reports the mean with its Student-t interval.
    These companion CIs are labeled by method, not presented as inversions of
    either randomization test. DL/REML give normal-Wald intervals
    for the inverse-variance random-effects mean, conditional on estimated tau²;
    no replacement variances are supplied for zero or missing estimates.
    """
    if not (0 < confidence < 1):
        raise ValueError("confidence must be between 0 and 1")
    if not isinstance(exact_max_n, Integral) or not 0 <= exact_max_n <= 40:
        raise ValueError("exact_max_n must be an integer in [0, 40]")
    if not isinstance(n_draws, Integral) or n_draws < 1 or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("n_draws must be positive and seed a nonnegative integer")
    df = pd.DataFrame(patients)
    if df["patient"].isna().any() or df["patient"].duplicated().any():
        raise ValueError("one row per patient with a nonmissing identifier is required")
    y = df["delta_pp"].to_numpy(dtype=float)
    if np.isinf(y).any():
        raise ValueError("delta_pp must be finite or missing")
    ok = np.isfinite(y)
    x = y[ok]
    v = df.loc[ok, "variance_pp2"].to_numpy(dtype=float) if "variance_pp2" in df else np.full(len(x), np.nan)
    if np.isinf(v).any() or (v < 0).any():
        raise ValueError("variance_pp2 must be nonnegative or missing")
    n = len(x)
    nz = x[x != 0]
    pos = int((nz > 0).sum())
    lo, hi, coverage = _median_interval(x, confidence) if n else (np.nan, np.nan, np.nan)
    ci = dict(ci_low=lo, ci_high=hi, ci_method="median_order_statistic", ci_design_coverage=coverage)
    mean = x.mean() if n else np.nan
    median = np.median(x) if n else np.nan
    sign = dict(ci, method="exact_sign", effect=median, n_nonzero=len(nz),
                p=stats.binomtest(pos, len(nz)).pvalue if len(nz) else (1. if n else np.nan))
    stat, p_rank = _signed_rank(nz)
    # Median of Walsh averages, including diagonal/self pairs.
    walsh = np.concatenate([(x[j]+x[j:])/2 for j in range(n)]) if n else []
    rank = dict(ci, method="exact_signed_rank", effect=np.median(walsh) if n else np.nan,
                statistic=stat, p=p_rank if n else np.nan, n_nonzero=len(nz))
    flip = dict(effect=mean, **_sign_flip(nz, exact_max_n, n_draws, seed))
    if not n:
        flip["p"] = np.nan
    t = dict(method="one_sample_t", ci_method="student_t", df=n-1 if n else np.nan,
             effect=mean, ci_low=np.nan, ci_high=np.nan, p=np.nan)
    if n >= 2:
        se = x.std(ddof=1)/np.sqrt(n)
        half = stats.t.ppf((1+confidence)/2, n-1) * se
        t.update(ci_low=mean-half, ci_high=mean+half,
                 p=2*stats.t.sf(abs(mean)/se, n-1) if se else (0. if mean else np.nan))
    flip.update(ci_low=t["ci_low"], ci_high=t["ci_high"], ci_method="student_t")
    return dict(n_available=len(y), n_patients=n, n_positive=pos, n_negative=len(nz)-pos,
                n_zero=n-len(nz), confidence=confidence, alternative="two-sided", sign=sign,
                signed_rank=rank, sign_flip=flip, t=t, DL=_random_effects(x, v, "DL", confidence),
                REML=_random_effects(x, v, "REML", confidence))
