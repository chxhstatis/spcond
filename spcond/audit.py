"""A fixed-window audit of a slide, not a certificate of biological validity."""
import numpy as np
from scipy import sparse
from scipy.special import expit
from joblib import Parallel, delayed

from .context import MAX_CELLS_VALIDATED, SpatialContext
from .controls import _rate_ci, pseudotype_control
from .io import central_window
from .measure_c import measure_c
from .niche import niche_test


def _quick_calibration(ctx, counts, n_rep, n_null, rng, alpha, bound, n_jobs):
    """S2′-style null on measured depths/geometry; not the full multi-scenario benchmark."""
    report = dict(scenario="S2prime_quick", c=0.5, n_requested=n_rep, n_null=n_null,
                  inference="finite two-sided fitted-null Monte Carlo; replicate-level Wilson 95% CI",
                  tau_method="closest median of five Moran I draws per strength on corrected pooled field")
    neighbors = ctx.idxK[:, :min(21, ctx.n)]  # SpatialContext places self first, including at duplicate coordinates.
    if neighbors.shape[1] < 2 or not counts.sum():
        return dict(report, status="not_evaluable", reason="no neighbors or retained counts")
    truth = np.log((counts[neighbors].sum(1) + 0.5) / ctx.D[neighbors].sum(1))
    if truth.std() <= 1e-12:
        return dict(report, status="not_evaluable", reason="constant pooled calibration field")
    truth = (truth - truth.mean()) / truth.std()

    def moran(f):
        x = np.log1p(1e4*f/ctx.D)
        x -= x.mean()
        ss = x @ x
        return float(x @ x[neighbors[:, 1:]].mean(1)/ss) if ss else np.nan

    observed = moran(counts)
    if not np.isfinite(observed):
        return dict(report, status="not_evaluable", reason="observed control Moran I undefined")
    # Hold total expected counts fixed at observed support, not the exponential
    # approximation exp(-tau²/2), which presumes a Gaussian truth independent of depth.
    def means(tau):
        weights = ctx.D * np.exp(tau*(truth - truth.max()))
        return counts.sum() * weights / weights.sum()

    candidates = (0.2, 0.4, 0.6, 0.8, 1., 1.3, 1.6, 2.)
    predicted = []
    for tau in candidates:
        mu = means(tau)
        draws = np.array([moran(rng.poisson(mu)) for _ in range(5)])
        finite = draws[np.isfinite(draws)]
        predicted.append(float(np.median(finite)) if len(finite) else np.nan)
    if not np.any(np.isfinite(predicted)):
        return dict(report, status="not_evaluable", reason="simulated Moran I undefined")
    k = int(np.nanargmin(np.abs(np.asarray(predicted)-observed)))
    tau = candidates[k]
    mu = means(tau)
    keep_prob = expit(0.4 + ctx.lDc + 0.5*tau*truth)
    n_b = int(0.1*ctx.n)
    n_a = int(0.1*(ctx.n-n_b))

    def run(seed):
        local = np.random.default_rng(seed)
        counts_sim = local.poisson(mu)
        if not counts_sim.sum():
            return np.nan, 0
        both = local.choice(ctx.n, n_b+n_a, replace=False)
        labels = np.zeros(ctx.n, np.int8)
        labels[both[:n_b]] = 2
        labels[both[n_b:]] = 1
        labels[both[local.random(len(both)) >= keep_prob[both]]] = 0
        test = niche_test(ctx, labels, technical=ctx.technical_field(counts_sim), collapse=False,
                          null_mode="N3c", n_null=n_null, n_boot=0, rng=local)
        return float(test["p"]), test["n_null_valid"]

    seeds = rng.integers(2**63, size=n_rep, dtype=np.uint64)
    values = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(run)(s) for s in seeds)
    ps = np.array([v[0] for v in values]); valid = np.isfinite(ps)
    n = int(valid.sum()); hits = int(np.sum(ps < alpha)); rate = hits/n if n else np.nan
    ci = _rate_ci(hits, n)
    resolved = sum(np.isfinite(p) and 2/(b+1) < alpha for p, b in values)
    if n != n_rep or resolved != n_rep:
        status = "not_evaluable"
    elif rate > bound:
        status = "alarm"
    elif ci[1] > bound:
        status = "inconclusive_precision"
    else:
        status = "no_alarm"
    return dict(report, status=status, n_valid=n, n_resolved=int(resolved), hits=hits, rate=rate, ci95=ci,
                p_values=ps.tolist(), tau_F=tau, observed_moran=observed, matched_moran=predicted[k])


def audit_slide(slide, *, n_splits=40, n_null=199, calibration=False, n_calibration=40, seed=0,
                n_jobs=1, measure_kwargs=None, max_cells=MAX_CELLS_VALIDATED, coupling_cells=40000,
                min_counts_per_cell=0.1, min_support=0.9, alpha=0.05, bound=0.10):
    """Audit a reader result, using the central ≤8k window and ≤40k coupling window.

    Required: ``xy`` (µm), ``depth``. Per-feature ``neg_matrix`` and ``genes``
    are necessary for split-probe and coupling checks; totals cannot replace
    them. ``rule_rx`` provides provenance, not proof of inertness. Density is
    the mean retained count per window cell; its threshold is an explicit
    screening policy, not a universal validation boundary.

    Gates report false for failed/unevaluable required checks; calibration is
    None when not requested. ``screen_passed_not_calibrated`` is distinct from
    ``quick_calibration_no_alarm``: neither certifies other regions, scenarios,
    types or effect sizes. Interval uncertainty pertains to this fixed substrate.
    """
    if (not 1 <= max_cells <= MAX_CELLS_VALIDATED or coupling_cells < 1 or min_counts_per_cell < 0
            or not np.isfinite(min_counts_per_cell) or not 0 < min_support <= 1 or not 0 < alpha < 1
            or not 0 <= bound <= 1 or min(n_splits, n_null, n_calibration) < 1):
        raise ValueError("invalid window size, replicate count or audit threshold")
    xy = np.asarray(slide["xy"], float); depth = np.asarray(slide["depth"], float)
    if xy.shape != (len(depth), 2) or depth.ndim != 1 or not np.isfinite(xy).all() or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("expected filtered, finite aligned xy and positive depth")
    raw = slide.get("rule_rx", {})
    rule = {k: v for k, v in raw.items() if k not in {"feature_names", "category", "gene_mask", "control_mask",
                                                       "add_on", "panel_matched", "probe_bearing", "gene_coverage"}}
    rule.setdefault("metadata_verified", False)
    rule.setdefault("source", "not_supplied")
    ix = central_window(xy, max_cells)
    cx = central_window(xy, coupling_cells)
    n = len(ix)
    rng_p, rng_c, rng_q = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    neg = slide.get("neg_matrix"); genes = slide.get("genes")
    if any(m is not None and (m.ndim != 2 or m.shape[0] != len(depth)) for m in (neg, genes)):
        raise ValueError("feature matrices must align with xy")
    rule["control_columns_aligned"] = bool(neg is not None and "control_mask" in raw
                                            and np.count_nonzero(raw["control_mask"]) == neg.shape[1])
    controls = sparse.csr_matrix(neg)[ix] if neg is not None else None
    if controls is not None:
        if not np.isfinite(controls.data).all() or np.any(controls.data < 0):
            raise ValueError("expected finite nonnegative control counts")
        counts = np.asarray(controls.sum(1)).ravel()
    else:
        totals = slide.get("neg")
        if totals is not None and np.shape(totals) != (len(depth),):
            raise ValueError("neg totals must align with xy")
        counts = np.asarray(totals)[ix] if totals is not None else np.zeros(n)
        if not np.isfinite(counts).all() or np.any(counts < 0):
            raise ValueError("expected finite nonnegative control totals")
    nf = controls.shape[1] if controls is not None else None
    mean = float(counts.mean()) if n else np.nan
    density = dict(counts_per_cell=mean, total_counts=float(counts.sum()), n_positive=int(np.count_nonzero(counts)),
                   fraction_positive=float(np.mean(counts > 0)) if n else np.nan, n_features=nf,
                   threshold=min_counts_per_cell, n_cells=n)
    ctx = SpatialContext(xy[ix], depth[ix]) if n >= 2 else None
    geometry = ctx.check(warn=False) if ctx is not None else ["fewer than two cells"]
    p = dict(status="not_evaluable", reason="need ≥10 cells and ≥6 control features", n_splits=n_splits,
             supported_splits=0, support_passed=False, passed=False)
    if n >= 10 and nf is not None and nf >= 6:
        p = pseudotype_control(ctx, controls, n_splits=n_splits, n_null=n_null, min_support=min_support,
                               alpha=alpha, bound=bound, rng=rng_p, n_jobs=n_jobs)
        evaluable = p["n_resolved_conditional"] == p["n_valid_conditional"] >= p["required_splits"]
        p["status"] = "no_alarm" if p["passed"] else "alarm" if evaluable else "not_evaluable"
    coupling = dict(status="not_evaluable", reason="need positive controls, ≥2 control features and ≥20 detected genes")
    if genes is not None and nf is not None and nf >= 2 and len(cx) >= 2 and genes.shape[1] >= 20:
        cg = sparse.csr_matrix(genes)[cx]; cn = sparse.csr_matrix(neg)[cx]
        if not np.array_equal(np.asarray(cg.sum(1)).ravel(), depth[cx]):
            raise ValueError("depth must equal the sum of the gene-count columns")
        opts = {"n_jobs": n_jobs, "verbose": False, **(measure_kwargs or {})}
        if opts.get("residualize_pcs") is not None:
            pcs = np.asarray(opts["residualize_pcs"])
            if len(pcs) != len(depth):
                raise ValueError("residualize_pcs must align with the entire input slide")
            opts["residualize_pcs"] = pcs[cx]
        if (len(cx) >= opts.get("k_clusters", 12) and cn.sum() > 0
                and np.count_nonzero(np.asarray((cg > 0).sum(0)).ravel() >= .05*len(cx)) >= 20):
            coupling = measure_c(xy[cx], cg, cn, rng=rng_c, **opts)
            coupling["status"] = "unidentifiable" if coupling["unidentifiable"] else "estimated"
    quick = dict(status="not_requested", c=0.5)
    if calibration:
        quick = (_quick_calibration(ctx, counts, n_calibration, n_null, rng_q, alpha, bound, n_jobs)
                 if ctx is not None else dict(status="not_evaluable", reason="insufficient cells", c=0.5))
    gates = dict(metadata=bool(rule["metadata_verified"] and rule["control_columns_aligned"]), geometry=not bool(geometry),
                 density=bool(counts.sum() > 0 and mean >= min_counts_per_cell),
                 support=bool(p["support_passed"]), pseudotype=bool(p["passed"]),
                 coupling=bool(coupling.get("validated_for_niche_test", False)),
                 calibration=quick["status"] == "no_alarm" if calibration else None)
    failed = [k for k, v in gates.items() if v is False]
    if not counts.sum():
        status = "no_controls" if n else "no_cells"
    elif failed:
        status = "descriptive_only"
    else:
        status = "quick_calibration_no_alarm" if calibration else "screen_passed_not_calibrated"
    return dict(status=status, gates=gates, failed_gates=failed, rule_rx=rule, density=density, geometry=geometry,
                pseudotype=p, coupling=coupling, calibration=quick, seed=seed, n_input_cells=len(depth),
                n_window_cells=n, n_coupling_cells=len(cx), window="central coordinate-median square",
                thresholds=dict(alpha=alpha, rejection_bound=bound, min_support=min_support,
                                min_counts_per_cell=min_counts_per_cell))
