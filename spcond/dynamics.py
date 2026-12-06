"""Adjacent-grade transport of composition-adjusted A-cell neighbourhood distributions.

Centres and expected counts are fitted once; inference is conditional on that fit. The
primary test compares observed W with both tails of the sampled null about the pooled
median. The historical upper-tail diagnostic is separate. State-level max-|z| tests
are gated on the primary test; inferred flows describe neighbourhood states, not cells
moving or progressing through tissue. Revised defaults require dataset-specific calibration.
"""
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from .niche import collapse_labels, _design
from .context import zs
from .evolution import p_two_sided, _bootstrap_ci

N_GRADES = 3        # validated number of grades
N_STATES = 8        # k-means states
EPS_SK = 0.05       # Sinkhorn regularisation = EPS_SK × median distance between state centres
N_ITER_SK = 4000     # upper bound; stop once both marginals are within tolerance
SK_TOL = 1e-5
MIN_A = 20          # minimum A cells per grade
N_NULL = 199


# ---------------------------------------------------------------- grade maps
def block_majority_grade(ctx, grade, n_grades=N_GRADES):
    """Assign every 150 µm block the majority grade of its cells (as used for the simulated annotation maps of the benchmark).
    Returns (per-block grade, per-cell grade)."""
    grade = np.asarray(grade, int)
    _, binv = np.unique(ctx.block_id, return_inverse=True)
    nblk = binv.max() + 1
    bs = np.array([np.bincount(grade[binv == b], minlength=n_grades).argmax() for b in range(nblk)])
    return bs, bs[binv]


# ---------------------------------------------------------------- states
def neighbourhood_states(ctx, lab, technical, *, cov_geometry="annulus"):
    """Adjusted (and raw) neighbourhood states of A cells with ≥1 neighbour.
    Returns ia (indices of those A cells), adj (n_A × 3), raw (n_A × 3 neighbour fractions), Exp (n × 3 expected counts)."""
    X = _design(ctx, lab, technical, "N3_comp" if technical is None else "N3c", cov_geometry)
    return _states(ctx, lab, X)


def _states(ctx, lab, X):
    oh = np.eye(3, dtype=np.float32)[lab]
    Obs = np.asarray(ctx.NB @ oh)
    m = LogisticRegression(max_iter=300, C=10.0).fit(X, lab)
    P = np.zeros((ctx.n, 3)); P[:, m.classes_] = m.predict_proba(X)
    Exp = np.asarray(ctx.NB @ P)
    ia = np.where((lab == 1) & (ctx.deg > 0))[0]
    adj = np.log((Obs[ia] + 0.5) / (Exp[ia] + 0.5))
    raw = Obs[ia] / ctx.deg[ia][:, None]
    return ia, adj, raw, Exp


def quantize_states(Z, rng=0, n_states=N_STATES):
    """Deterministic-for-seed k-means; returns labels, centres and their distances."""
    rng = np.random.default_rng(0 if rng is None else rng)
    km = KMeans(n_clusters=n_states, n_init=20, random_state=int(rng.integers(1 << 30))).fit(Z)
    C = np.sqrt(((km.cluster_centers_[:, None, :] - km.cluster_centers_[None, :, :])**2).sum(-1))
    return km.labels_, km.cluster_centers_, C


# ---------------------------------------------------------------- transport
def _refine_entropic_plan(a, b, logK, log_v, tol, maxiter):
    """Warm-start trust-region Newton on the same entropic dual (not unregularised OT)."""
    rows, cols = a > 0, b > 0
    ar, bc = a[rows], b[cols]
    # Eliminate the row multipliers analytically. A row softmax times ar then
    # satisfies that marginal at every step. Remove the constant column gauge.
    warm = logK[np.ix_(rows, cols)] + log_v[cols]
    warm -= logsumexp(warm, axis=1, keepdims=True)
    free = np.arange(len(bc)) != np.argmax(bc)

    def conditional(x):
        logits = warm.copy()
        logits[:, free] += x
        norm = logsumexp(logits, axis=1)
        return norm, np.exp(logits - norm[:, None])

    def dual(x):
        norm, P = conditional(x)
        return ar @ norm - bc[free] @ x, (ar @ P - bc)[free]

    def hessian(x):
        _, P = conditional(x)
        H = -(P.T * ar) @ P
        # Laplacian form avoids subtracting nearly equal diagonal terms when
        # rows put almost all mass on one state (the ill-conditioned case).
        np.fill_diagonal(H, 0.)
        np.fill_diagonal(H, -H.sum(1))
        return H[np.ix_(free, free)]

    delta = np.zeros(free.sum())
    nit = 0
    if delta.size:
        fit = minimize(dual, delta, jac=True, hess=hessian, method="trust-exact",
                       options=dict(gtol=tol / (2*len(bc)), maxiter=maxiter))
        delta, nit = fit.x, fit.nit
    plan = np.zeros_like(logK)
    plan[np.ix_(rows, cols)] = ar[:, None] * conditional(delta)[1]
    residual = max(np.max(np.abs(plan.sum(1) - a)), np.max(np.abs(plan.sum(0) - b)))
    return plan, residual, nit


def sinkhorn(a, b, C, eps_frac=EPS_SK, n_iter=N_ITER_SK, *, tol=SK_TOL, return_diagnostics=False):
    """Balanced entropic OT; stop on the maximum absolute row/column marginal error.

    Stalled scalings use the remainder of the n_iter budget for log-dual Newton
    refinement at identical regularisation. Returns (cost, plan); failure raises
    RuntimeError. With return_diagnostics=True a third dict reports marginal errors
    before/after refinement and failed costs/plans are NaN.
    """
    a, b, C = (np.asarray(z, float) for z in (a, b, C))
    if (a.ndim != 2 or b.shape != a.shape or C.shape != (a.shape[1], a.shape[1])
            or not all(np.isfinite(z).all() and (z >= 0).all() for z in (a, b, C))
            or not all(np.allclose(z.sum(1), 1, atol=1e-7, rtol=0) for z in (a, b))):
        raise ValueError("need finite probability rows in a, b and a matching nonnegative cost matrix")
    if eps_frac <= 0 or not np.isfinite(eps_frac) or n_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("eps_frac, n_iter and tol must be positive")
    distances = C[C > 0]
    iterations = 0
    refined = np.zeros(len(a), bool)
    before = np.zeros(len(a))
    max_newton = min(80, n_iter // 4)
    max_scaling = n_iter - max_newton
    used_newton = 0
    if not len(distances):
        pi = a[:, :, None] * b[:, None, :]
        residual = np.maximum(np.abs(pi.sum(2) - a).max(1), np.abs(pi.sum(1) - b).max(1))
    else:
        logK = -C / (eps_frac * np.median(distances))
        active = np.arange(len(a))
        pi = np.empty((len(a), *C.shape))
        residual = np.empty(len(a))
        # Near-disconnected kernels underflow in ordinary scaling; zero histogram bins
        # have log mass -inf and stay exactly zero in either implementation.
        logarithmic = logK.min() < -500
        if logarithmic:
            with np.errstate(divide="ignore"):
                la, lb = np.log(a), np.log(b)
            lv = np.zeros_like(b)
        else:
            K, v = np.exp(logK), np.ones_like(b)
        for iterations in range(1, max_scaling + 1):
            check = iterations % 10 == 0 or iterations == max_scaling
            if logarithmic:
                lu = la - logsumexp(lv[:, None, :] + logK, axis=2)
                lv = lb - logsumexp(lu[:, :, None] + logK, axis=1)
                if check:
                    plan = np.exp(lu[:, :, None] + logK + lv[:, None, :])
            else:
                u = a / (v @ K.T)
                v = b / (u @ K)
                if check:
                    plan = u[:, :, None] * K * v[:, None, :]
            if check:
                error = np.maximum(np.abs(plan.sum(2) - a).max(1), np.abs(plan.sum(1) - b).max(1))
                done = error <= tol
                if iterations == max_scaling:
                    if max_newton:
                        for j in np.flatnonzero(~done):
                            dst = active[j]
                            refined[dst], before[dst] = True, error[j]
                            if logarithmic:
                                log_v = lv[j]
                            else:
                                with np.errstate(divide="ignore"):
                                    log_v = np.log(v[j])
                            candidate, err, nit = _refine_entropic_plan(a[j], b[j], logK, log_v, tol, max_newton)
                            if err < error[j]:
                                plan[j], error[j] = candidate, err
                            used_newton = max(used_newton, nit)
                    done[:] = True
                if done.any():
                    dest = active[done]
                    pi[dest] = plan[done]
                    residual[dest] = error[done]
                    if done.all():
                        break
                    # Freeze each converged plan rather than changing it until the *batch*
                    # converges. Identical histograms get the same stopping rule in every batch.
                    keep = ~done
                    active, a, b = active[keep], a[keep], b[keep]
                    if logarithmic:
                        la, lb, lv = la[keep], lb[keep], lv[keep]
                    else:
                        v = v[keep]
    ok = np.isfinite(residual) & (residual <= tol)
    if not ok.all():
        if not return_diagnostics:
            raise RuntimeError(f"Sinkhorn marginal residual exceeds {tol:g} after {iterations+used_newton} iterations")
        pi[~ok] = np.nan
    costs = (pi * C).sum((1, 2))
    return ((costs, pi, dict(residual=residual, converged=ok, iterations=iterations+used_newton, tolerance=tol,
                             refined=refined, pre_refinement_residual=before))
            if return_diagnostics else (costs, pi))


def grade_histograms(S, cl, n_grades=N_GRADES, n_states=N_STATES):
    """S: (batch, n_A) grade of each A cell per draw. Returns state distributions (G, batch, M) and counts (G, batch)."""
    Cl = np.eye(n_states)[cl]; H, N = [], []
    for g in range(n_grades):
        cnt = (S == g).astype(float) @ Cl; nn = cnt.sum(1)
        H.append(cnt / np.maximum(nn, 1)[:, None]); N.append(nn)
    return np.array(H), np.array(N)


def transport_from_histograms(H, N, C, keep_pi=False, min_a=MIN_A, *, return_diagnostics=False):
    """Sum adjacent-grade costs; undersupported or unconverged draws cannot produce a statistic."""
    G, B, M = H.shape
    use = (N >= min_a).all(0)
    W = np.where(use, 0., np.nan)
    PI = []
    worst = np.full(B, np.nan)
    worst[use] = 0
    n_refined, max_before = 0, 0.
    for g in range(G - 1):
        if keep_pi:
            plans = np.full((B, M, M), np.nan)
        if use.any():
            w, pi, diag = sinkhorn(H[g, use], H[g + 1, use], C, return_diagnostics=True)
            W[use] += w
            worst[use] = np.maximum(worst[use], diag["residual"])
            n_refined += int(diag["refined"].sum())
            max_before = max(max_before, float(diag["pre_refinement_residual"].max()))
            if keep_pi:
                plans[use] = pi
        if keep_pi:
            PI.append(plans)
    diag = dict(n_failed=int((use & ~np.isfinite(W)).sum()), n_unsupported=int((~use).sum()),
                tolerance=SK_TOL, max_residual=float(np.max(worst[use])) if use.any() else np.nan,
                n_refined_pairs=n_refined, max_pre_refinement_residual=max_before)
    return (W, PI, diag) if return_diagnostics else (W, PI)


def transport_statistic(S, cl, C, n_grades=N_GRADES, n_states=N_STATES, keep_pi=False, min_a=MIN_A):
    H, N = grade_histograms(S, cl, n_grades, n_states)
    return transport_from_histograms(H, N, C, keep_pi, min_a)


# ---------------------------------------------------------------- null model
def fit_interaction_invariant(ctx, lab, technical, *, cov_geometry="annulus"):
    """P(A | non-B), non-B mask under grade-shared association with local B density."""
    X = _design(ctx, lab, technical, "N3_comp" if technical is None else "N3c", cov_geometry)
    eta, nonB = _interaction_logits(ctx, lab, X)
    pA = np.zeros(ctx.n)
    if (lab == 1).any():
        pA[nonB] = expit(eta[nonB]) if (lab == 0).any() else 1.
    return pA, nonB


def _interaction_logits(ctx, lab, X):
    nonB = lab != 2
    eta = np.zeros(ctx.n)
    if (lab == 0).any() and (lab == 1).any():
        nb = np.asarray(ctx.NB @ (lab == 2).astype(np.float32)).ravel()
        design = np.column_stack((X, zs(nb), zs(np.log1p(nb))))[nonB]
        fit = LogisticRegression(max_iter=300, C=10.).fit(design, lab[nonB] == 1)
        eta[nonB] = fit.decision_function(design)
    return eta, nonB


def _calibrated_probs(eta, k):
    """Bernoulli probabilities whose sum is k; does NOT condition on the realized count."""
    if k == 0 or k == len(eta):
        return np.full(len(eta), float(k > 0))
    target = np.log(k / (len(eta) - k))
    lo, hi = target - eta.max() - 1., target - eta.min() + 1.
    delta = brentq(lambda x: expit(eta + x).sum() - k, lo, hi)
    return expit(eta + delta)


def _grade_drawer(lab, eta, nonB, grade, n_grades, sampler):
    base = lab.copy()
    base[nonB] = 0
    groups = []
    for g in range(n_grades):
        idx = np.flatnonzero(nonB & (grade == g))
        k = int((lab[idx] == 1).sum())
        score = eta[idx] if sampler == "fixed_count" else _calibrated_probs(eta[idx], k)
        groups.append((idx, k, score))

    def draw(rng):
        ld = base.copy()
        for idx, k, score in groups:
            if not k:
                continue
            if k == len(idx):
                chosen = idx
            elif sampler == "fixed_count":
                # Gumbel top-k: sequential sampling proportional to odds (not conditional logistic).
                chosen = idx[np.argpartition(score + rng.gumbel(size=len(idx)), -k)[-k:]]
            else:
                chosen = idx[rng.random(len(idx)) < score]
            ld[chosen] = 1
        return ld
    return draw


def draw_fixed_count(lab, pA, nonB, grade, rng, n_grades=N_GRADES):
    """Historical fixed-count sequential odds sampler, not an exact conditional-logistic draw."""
    p = np.clip(pA, np.finfo(float).tiny, 1 - np.finfo(float).eps)
    draw = _grade_drawer(lab, np.log(p) - np.log1p(-p), nonB, grade, n_grades, "fixed_count")
    return draw(rng)


def null_histograms(ctx, ld, Exp, cen, grade, n_grades=N_GRADES, n_states=N_STATES, *, include_homotypic=True):
    """States of a null labelling (with the observed expected counts), assigned to the observed centres; per-grade
    state distribution (G, M) and A counts (G,)."""
    Obs = np.asarray(ctx.NB @ np.eye(3, dtype=np.float32)[ld])
    ia = np.where((ld == 1) & (ctx.deg > 0))[0]
    Z = np.log((Obs[ia] + 0.5) / (Exp[ia] + 0.5))
    if not include_homotypic:
        Z = Z[:, [0, 2]]
    cl = ((Z[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1); st = grade[ia]
    H = np.zeros((n_grades, n_states)); N = np.zeros(n_grades)
    for g in range(n_grades):
        c = np.bincount(cl[st == g], minlength=n_states); N[g] = c.sum(); H[g] = c / max(c.sum(), 1)
    return H, N


def p_upper(obs, null):
    null = np.asarray(null, float); null = null[np.isfinite(null)]
    if not len(null) or not np.isfinite(obs): return np.nan
    return (np.sum(null >= obs) + 1) / (len(null) + 1)


# ---------------------------------------------------------------- layers 2 and 3
def state_changes(W_obs, W_null, H_null, PI_obs, cl, cen, st_obs, alpha=0.05, n_grades=N_GRADES, n_states=N_STATES):
    """Layer 2 (state-level changes, gated by the global test) and layer 3 (descriptive transitions, no p-value).
    Returns a structured dict."""
    M = n_states
    Ho, _ = grade_histograms(st_obs[None], cl, n_grades, n_states); Ho = Ho[:, 0, :]
    dO, dN = [], []
    for g in range(n_grades - 1):
        dO.append(Ho[g + 1] - Ho[g]); dN.append(H_null[g + 1] - H_null[g])
    dO = np.concatenate(dO); dN = np.concatenate(dN, 1)
    mu = np.mean(dN, 0); sd = np.std(dN, 0); sd = np.maximum(sd, np.median(sd))
    # With zero null variance, identical observations have z=0; a genuine difference is extreme.
    zO = np.divide(dO - mu, sd, out=np.zeros_like(mu), where=sd > 0)
    fixed_diff = (sd == 0) & (dO != mu)
    zO[fixed_diff] = np.copysign(np.inf, dO[fixed_diff] - mu[fixed_diff])
    zN = np.divide(dN - mu, sd, out=np.zeros_like(dN), where=sd > 0)
    mx = np.max(np.abs(zN), 1); padj = np.array([(np.sum(mx >= abs(z)) + 1) / (len(mx) + 1) for z in zO])
    glob_sig = bool(p_two_sided(W_obs, W_null) < alpha)
    sig_raw = np.where(padj < alpha)[0]; sig_idx = sig_raw if glob_sig else np.array([], int)
    cB = cen[:, -1]; up = [k for k in sig_idx if zO[k] > 0]; dn = [k for k in sig_idx if zO[k] < 0]
    dir_g = [float(sum(dO[k] * cB[k % M] for k in sig_idx if k // M == g)) if any(k // M == g for k in sig_idx) else np.nan
             for g in range(n_grades - 1)]
    dirB = float(np.nansum(dir_g)) if len(sig_idx) else np.nan
    transitions = []
    for g in range(n_grades - 1):
        ks = [k for k in sig_idx if k // M == g]
        if not ks: continue
        upg = [k % M for k in ks if zO[k] > 0]; dng = [k % M for k in ks if zO[k] < 0]
        pi = PI_obs[g][0]
        fl = sorted(((pi[a, b], a, b) for a in (dng or range(M)) for b in (upg or range(M)) if a != b), reverse=True)[:3]
        transitions.append(dict(pair=(g, g + 1),
                                increasing=[dict(state=int(a), B=float(cB[a]), change=float(dO[g * M + a])) for a in upg],
                                decreasing=[dict(state=int(a), B=float(cB[a]), change=float(dO[g * M + a])) for a in dng],
                                top_flows=[dict(source=int(a), target=int(b), source_B=float(cB[a]), target_B=float(cB[b]),
                                                mass=float(m)) for m, a, b in fl]))
    significant = set(sig_idx)
    table = [dict(pair=(k // M, k // M + 1), state=int(k % M), centre=cen[k % M].tolist(), change=float(dO[k]),
                  z=float(zO[k]), p_fwer=float(padj[k]), significant=k in significant)
             for k in range(len(dO))]
    return dict(n_significant_ungated=int(len(sig_raw)), n_significant=int(len(sig_idx)), n_increasing=len(up),
                n_decreasing=len(dn), direction_B=dirB, direction_B_by_pair=dir_g, transitions=transitions, table=table)


def describe(changes):
    """One-line description of layer 3 (for logs)."""
    out = []
    for t in changes["transitions"]:
        g = t["pair"][0]
        s = (f"{g+1}->{g+2} up:" + ",".join(f"B{x['B']:+.2f}({x['change']:+.3f})" for x in t["increasing"]) +
             " down:" + ",".join(f"B{x['B']:+.2f}({x['change']:+.3f})" for x in t["decreasing"]))
        s += " flows:" + ",".join(f"B{f['source_B']:+.2f}->B{f['target_B']:+.2f}[{f['mass']:.3f}]" for f in t["top_flows"])
        out.append(s)
    return " | ".join(out)


def _bootstrap_histograms(ctx, ia, grade, cl, n_grades, n_states, n_boot, rng):
    """Bootstrap grade/state contributions by spatial block, holding the fitted states fixed."""
    _, tile = np.unique(ctx.block_id, return_inverse=True)
    nb = int(tile.max() + 1)
    idx = (tile[ia]*n_grades + grade[ia])*n_states + cl
    counts = np.bincount(idx, minlength=nb*n_grades*n_states).reshape(nb, -1)
    draws = np.empty((n_boot, n_grades*n_states))
    for i in range(n_boot):
        w = np.bincount(rng.integers(nb, size=nb), minlength=nb)
        draws[i] = w @ counts
    h = draws.reshape(n_boot, n_grades, n_states).transpose(1, 0, 2)
    n = h.sum(-1)
    h /= np.maximum(n[:, :, None], 1)
    return h, n


# ---------------------------------------------------------------- high-level API
def dynamics_test(ctx, labels, grade, a=1, b=2, technical=None, n_null=N_NULL, rng=None, collapse=True,
                  n_grades=N_GRADES, alpha=0.05, return_null=False, *, include_homotypic=True,
                  reverse=False, sampler="fixed_count", cov_geometry="annulus", n_boot=200):
    """How does the A–B niche change between adjacent grades?

    Parameters
    ----------
    ctx : SpatialContext of a region with ≤8000 cells.
    labels : per-cell labels; A and B given by `a`, `b` (collapse=False if already 0/1/2).
    grade : per-cell grade 0 … n_grades−1 (e.g. from a pathology annotation; `block_majority_grade` reproduces the
        150 µm block map used in validation). Validated for 3 grades.
    technical : T_hat or None for a depth-and-composition adjustment without probes.
    include_homotypic : if False drop the explicit anchor-type state coordinate in observed
        AND null neighbourhoods. This is an ablation, not removal of all compositional dependence.
    reverse : swap anchor and target labels throughout; grades remain in their supplied order.
    sampler : "fixed_count" is sequential odds-weighted sampling; "calibrated_bernoulli"
        shifts the logits in each grade to reproduce its count in expectation, not exactly.
    cov_geometry : "annulus" excludes the outcome disk; "disk" is a sensitivity comparison.
    n_boot : block resamples for approximate marginal 95% effect intervals for W and state
        frequency differences, conditional on observed neighbourhoods, fitted model and centres.
    p and p_two_sided are the primary Monte Carlo test. p_upper_legacy is a separate
    upper-tail diagnostic. Neither is an exact conditional-logistic p-value.
    """
    if sampler not in ("fixed_count", "calibrated_bernoulli"):
        raise ValueError("unknown grade sampler")
    if cov_geometry not in ("annulus", "disk"):
        raise ValueError("cov_geometry must be 'annulus' or 'disk'")
    if n_grades < 2 or n_null < 1 or n_boot < 0 or not 0 < alpha < 1:
        raise ValueError("invalid grade, null draw, bootstrap count or alpha")
    rng = np.random.default_rng(0 if rng is None else rng)
    lab = collapse_labels(labels, a, b) if collapse else np.asarray(labels)
    if lab.shape != (ctx.n,) or not np.isin(lab, [0, 1, 2]).all() or (collapse and a == b):
        raise ValueError("need distinct A/B labels and a cell-aligned 0/1/2 encoding")
    lab = lab.astype(np.int8, copy=False)
    if reverse:
        lab = np.array([0, 2, 1], np.int8)[lab]
    grade = np.asarray(grade)
    if grade.shape != (ctx.n,) or not np.isin(grade, np.arange(n_grades)).all():
        raise ValueError(f"grade must be integers in 0 … {n_grades - 1}, one per cell")
    grade = grade.astype(int, copy=False)
    nA_g = np.bincount(grade[(lab == 1) & (ctx.deg > 0)], minlength=n_grades)
    mode = "N3_comp" if technical is None else "N3c"
    out = dict(statistic=np.nan, effect=np.nan, effect_ci=(np.nan, np.nan), p=np.nan, p_two_sided=np.nan,
               p_upper_legacy=np.nan, n_A_by_grade=nA_g.tolist(), centres=None, changes=None,
               direction="B_to_A" if reverse else "A_to_B", include_homotypic=include_homotypic,
               state_dimensions=["other", "anchor", "target"] if include_homotypic else ["other", "target"],
               null_model=f"interaction-invariant, {sampler}", sampler=sampler, cov_geometry=cov_geometry,
               adjustment=mode, n_null=n_null, n_null_valid=0, n_boot=n_boot, n_boot_valid=0, sinkhorn={},
               p_method="two-sided Monte Carlo, pooled median", ci_method="spatial-block percentile; fixed states")
    if np.any(nA_g < MIN_A) or not (lab == 2).any():
        out["note"] = f"missing target or fewer than {MIN_A} non-isolated anchors in a grade"
        return out
    X = _design(ctx, lab, technical, mode, cov_geometry)
    ia, adj, raw, Exp = _states(ctx, lab, X)
    if not include_homotypic:
        adj = adj[:, [0, 2]]
        raw = raw[:, [0, 2]]
    st_obs = grade[ia]
    cl, cen, C = quantize_states(adj, rng)
    Ho, No = grade_histograms(st_obs[None], cl, n_grades)
    Wo, PIo, obs_diag = transport_from_histograms(Ho, No, C, keep_pi=True, return_diagnostics=True)
    out.update(statistic=Wo[0], effect=Wo[0], centres=cen)
    out["sinkhorn"]["observed"] = obs_diag
    if not np.isfinite(Wo[0]):
        out["note"] = "observed Sinkhorn plan failed its marginal residual check"
        return out
    eta, nonB = _interaction_logits(ctx, lab, X)
    draw = _grade_drawer(lab, eta, nonB, grade, n_grades, sampler)
    Hn = np.empty((n_grades, n_null, N_STATES)); Nn = np.empty((n_grades, n_null))
    for i in range(n_null):
        Hn[:, i], Nn[:, i] = null_histograms(ctx, draw(rng), Exp, cen, grade, n_grades,
                                              include_homotypic=include_homotypic)
    Wn, _, null_diag = transport_from_histograms(Hn, Nn, C, return_diagnostics=True)
    out["sinkhorn"]["null"] = null_diag
    valid = np.isfinite(Wn)
    out["n_null_valid"] = int(valid.sum())
    if valid.any() and not null_diag["n_failed"]:
        out["p"] = out["p_two_sided"] = p_two_sided(Wo[0], Wn)
        out["p_upper_legacy"] = p_upper(Wo[0], Wn)
        out["changes"] = state_changes(Wo[0], Wn[valid], Hn[:, valid], PIo, cl, cen, st_obs, alpha, n_grades)
        out["description"] = describe(out["changes"])
    else:
        out["note"] = "unsupported null sample or failed numerical convergence; p-value withheld"
    change_ci = np.full((2, n_grades-1, N_STATES), np.nan)
    if n_boot and len(ctx.blocks) > 1:
        Hb, Nb = _bootstrap_histograms(ctx, ia, grade, cl, n_grades, N_STATES, n_boot, rng)
        Wb, _, boot_diag = transport_from_histograms(Hb, Nb, C, return_diagnostics=True)
        out["sinkhorn"]["bootstrap"] = boot_diag
        ci, out["n_boot_valid"] = _bootstrap_ci(Wb)
        if not boot_diag["n_failed"]:
            out["effect_ci"] = ci
        supported = (Nb >= MIN_A).all(0)
        if supported.sum() >= 2:
            change_ci = np.quantile(np.diff(Hb[:, supported], axis=0), [.025, .975], axis=1)
    if out["changes"] is not None:
        for row in out["changes"]["table"]:
            row["change_ci"] = tuple(change_ci[:, row["pair"][0], row["state"]])
    if return_null:
        out["null"] = Wn
        out["_internals"] = dict(ia=ia, adj=adj, raw=raw, Exp=Exp, cl=cl, C=C, H_null=Hn, N_null=Nn)
    return out
