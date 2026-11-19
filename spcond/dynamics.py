"""Niche dynamics across ordered grades: how does the neighbourhood of A cells (with respect to B) change from one grade
to the next, beyond composition and technical gradients?

1. **Adjusted neighbourhood state** of every A cell (3-vector): log((observed + 0.5) / (expected + 0.5)) counts of
   other / A / B cells within 30 µm, where the expected counts sum the per-neighbour type probabilities of a multinomial
   logistic model on depth, technical field T̂, T̂², depth×T̂ and the A / B fractions within 150 µm (the N3c covariates).
2. **Quantisation**: k-means of all A-cell states into 8 states (n_init = 4); state distance = centre distance.
3. **Grade distributions**: per grade the frequency of each state; ≥20 A cells per grade, otherwise missing.
4. **Transport statistic**: entropic Sinkhorn between adjacent grades (regularisation 0.05 × median state distance,
   400 iterations); W = sum of the adjacent-pair transport costs.
5. **Null (interaction-invariant, fixed counts)**: H0 = the rule by which A depends on nearby B is the same in every grade.
   A logistic model of "is A" among non-B cells, with coefficients shared by all grades (N3c covariates + linear and log
   terms of the number of B within 30 µm), gives each non-B cell an A probability p. Each null draw keeps B, and within
   every grade draws exactly the observed number of A cells without replacement, weighted by the odds p / (1 − p)
   (Efraimidis–Spirakis). States are computed with the observed expected counts and assigned to the observed centres.
   199 draws; p = (1 + #{null ≥ observed}) / 200.
6. **Three layers of output**:
   - global: is there any change between adjacent grades (step 5);
   - states: frequency change of each state between each adjacent pair, standardised by the null (sd floored at the median
     sd), family-wise controlled by the maximum |z|; **reported only when the global test is significant**;
   - description (no p-value): for pairs with significant states, the three largest flows of the observed transport plan
     from decreasing to increasing states; direction = Σ (frequency change × B coordinate of the state centre) over
     significant states, positive = A cells sit in B-richer neighbourhoods.

Benchmark (semi-synthetic; 13 development regions and 10 unused MERFISH sections): false-positive rate
≤0.10 under constant niche, composition changing with grade, and a grade-correlated technical gradient, for band-shaped
and patch-shaped grade maps (10/10 on the new sections); direction correct; non-monotone change detected (median 0.83,
the monotone evolution test 0.02). Monotone changes: lower median power than `evolution_test` (0.61 / 0.52 vs 0.80 / 0.81),
so use both. Split-type change (half closer, half farther) is not detectable (0.05). Benchmarked for 3 grades,
regions of ≤8000 cells, 30 µm / 150 µm radii.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from .niche import collapse_labels

N_GRADES = 3        # validated number of grades
N_STATES = 8        # k-means states
EPS_SK = 0.05       # Sinkhorn regularisation = EPS_SK × median distance between state centres
N_ITER_SK = 400
MIN_A = 20          # minimum A cells per grade
N_NULL = 199


def _zs(v):
    """z-score that keeps the input dtype."""
    return (v - np.mean(v)) / (np.std(v) + 1e-12)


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
def neighbourhood_states(ctx, lab, technical):
    """Adjusted (and raw) neighbourhood states of A cells with ≥1 neighbour.
    Returns ia (indices of those A cells), adj (n_A × 3), raw (n_A × 3 neighbour fractions), Exp (n × 3 expected counts)."""
    oh = np.eye(3, dtype=np.float32)[lab]
    Obs = np.asarray(ctx.NB @ oh)
    fa = np.asarray(ctx.NBreg @ (lab == 1).astype(np.float32)).ravel() / ctx.degreg
    fb = np.asarray(ctx.NBreg @ (lab == 2).astype(np.float32)).ravel() / ctx.degreg
    Th = technical
    X = np.column_stack([ctx.lDc, Th, Th**2, ctx.lDc * Th, _zs(fa), _zs(fb)])
    m = LogisticRegression(max_iter=300, C=10.0).fit(X, lab)
    P = np.zeros((ctx.n, 3)); P[:, m.classes_] = m.predict_proba(X)
    Exp = np.asarray(ctx.NB @ P)
    ia = np.where((lab == 1) & (ctx.deg > 0))[0]
    adj = np.log((Obs[ia] + 0.5) / (Exp[ia] + 0.5))
    raw = Obs[ia] / ctx.deg[ia][:, None]
    return ia, adj, raw, Exp


def quantize_states(Z, rng, n_states=N_STATES):
    """k-means into `n_states` states; returns labels, centres, centre-distance matrix."""
    km = KMeans(n_clusters=n_states, n_init=4, random_state=int(rng.integers(1 << 30))).fit(Z)
    C = np.sqrt(((km.cluster_centers_[:, None, :] - km.cluster_centers_[None, :, :])**2).sum(-1))
    return km.labels_, km.cluster_centers_, C


# ---------------------------------------------------------------- transport
def sinkhorn(a, b, C, eps_frac=EPS_SK, n_iter=N_ITER_SK):
    """Batched entropic optimal transport. a, b: (batch, M) distributions. Returns (transport costs, plans)."""
    eps = eps_frac * np.median(C[C > 0]); K = np.exp(-C / eps)
    u = np.ones_like(a); v = np.ones_like(b)
    for _ in range(n_iter):
        u = a / (v @ K.T + 1e-300); v = b / (u @ K + 1e-300)
    pi = u[:, :, None] * K[None] * v[:, None, :]
    return (pi * C[None]).sum((1, 2)), pi


def grade_histograms(S, cl, n_grades=N_GRADES, n_states=N_STATES):
    """S: (batch, n_A) grade of each A cell per draw. Returns state distributions (G, batch, M) and counts (G, batch)."""
    Cl = np.eye(n_states)[cl]; H, N = [], []
    for g in range(n_grades):
        cnt = (S == g).astype(float) @ Cl; nn = cnt.sum(1)
        H.append(cnt / np.maximum(nn, 1)[:, None]); N.append(nn)
    return np.array(H), np.array(N)


def transport_from_histograms(H, N, C, keep_pi=False, min_a=MIN_A):
    """H: (G, batch, M); N: (G, batch). W = sum of adjacent-grade transport costs; NaN if a grade has < min_a A cells."""
    W = np.zeros(H.shape[1]); PI = []
    for g in range(H.shape[0] - 1):
        w, pi = sinkhorn(H[g], H[g + 1], C); W += w
        if keep_pi: PI.append(pi)
    W[(N < min_a).any(0)] = np.nan
    return W, PI


def transport_statistic(S, cl, C, n_grades=N_GRADES, n_states=N_STATES, keep_pi=False, min_a=MIN_A):
    H, N = grade_histograms(S, cl, n_grades, n_states)
    return transport_from_histograms(H, N, C, keep_pi, min_a)


# ---------------------------------------------------------------- null model
def fit_interaction_invariant(ctx, lab, technical):
    """Logistic model of 'is A' among non-B cells, coefficients shared by all grades.
    Covariates: N3c covariates + linear and log terms of the number of B within 30 µm. Returns (p_A, non-B mask)."""
    Th = technical
    nb = np.asarray(ctx.NB @ (lab == 2).astype(np.float32)).ravel()
    fa = np.asarray(ctx.NBreg @ (lab == 1).astype(np.float32)).ravel() / ctx.degreg
    fb = np.asarray(ctx.NBreg @ (lab == 2).astype(np.float32)).ravel() / ctx.degreg
    X = np.column_stack([ctx.lDc, Th, Th**2, ctx.lDc * Th, _zs(fa), _zs(fb), _zs(nb), _zs(np.log1p(nb))])
    nonB = lab != 2
    m = LogisticRegression(max_iter=300, C=10.0).fit(X[nonB], (lab[nonB] == 1).astype(int))
    pA = np.zeros(ctx.n); pA[nonB] = m.predict_proba(X[nonB])[:, 1]
    return pA, nonB


def _gumbel_pick(w, idx, k, rng):
    """k items of idx without replacement, weighted by w (Efraimidis–Spirakis; same law as sequential weighted draws)."""
    if k <= 0: return idx[:0]
    key = -np.log(rng.random(len(idx))) / np.maximum(w[idx], 1e-300)
    return idx[np.argpartition(key, k - 1)[:k]] if k < len(idx) else idx


def draw_fixed_count(lab, pA, nonB, grade, rng, n_grades=N_GRADES):
    """One null labelling: B kept; in every grade exactly the observed number of A cells, drawn among non-B cells of that
    grade without replacement with weights p / (1 − p)."""
    ld = lab.copy(); ld[ld == 1] = 0
    odds = pA / np.maximum(1 - pA, 1e-12)
    for g in range(n_grades):
        idx = np.where(nonB & (grade == g))[0]; k = int(((lab == 1) & (grade == g)).sum())
        ld[_gumbel_pick(odds, idx, k, rng)] = 1
    return ld


def null_histograms(ctx, ld, Exp, cen, grade, n_grades=N_GRADES, n_states=N_STATES):
    """States of a null labelling (with the observed expected counts), assigned to the observed centres; per-grade
    state distribution (G, M) and A counts (G,)."""
    Obs = np.asarray(ctx.NB @ np.eye(3, dtype=np.float32)[ld])
    ia = np.where((ld == 1) & (ctx.deg > 0))[0]
    Z = np.log((Obs[ia] + 0.5) / (Exp[ia] + 0.5))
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
    mu = np.nanmean(dN, 0); sd = np.nanstd(dN, 0); sd = np.maximum(sd, np.nanmedian(sd))
    zO = (dO - mu) / sd; zN = (dN - mu) / sd
    mx = np.nanmax(np.abs(zN), 1); padj = np.array([(np.sum(mx >= abs(z)) + 1) / (len(mx) + 1) for z in zO])
    glob_sig = bool(p_upper(W_obs, W_null) < alpha)
    sig_raw = np.where(padj < alpha)[0]; sig_idx = sig_raw if glob_sig else np.array([], int)
    cB = cen[:, 2]; up = [k for k in sig_idx if zO[k] > 0]; dn = [k for k in sig_idx if zO[k] < 0]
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
    table = [dict(pair=(k // M, k // M + 1), state=int(k % M), centre=cen[k % M].tolist(), change=float(dO[k]),
                  z=float(zO[k]), p_fwer=float(padj[k]), significant=bool(k in set(sig_idx.tolist())))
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


# ---------------------------------------------------------------- high-level API
def dynamics_test(ctx, labels, grade, a=1, b=2, technical=None, n_null=N_NULL, rng=None, collapse=True,
                  n_grades=N_GRADES, alpha=0.05, return_null=False):
    """How does the A–B niche change between adjacent grades?

    Parameters
    ----------
    ctx : SpatialContext of a region with ≤8000 cells.
    labels : per-cell labels; A and B given by `a`, `b` (collapse=False if already 0/1/2).
    grade : per-cell grade 0 … n_grades−1 (e.g. from a pathology annotation; `block_majority_grade` reproduces the
        150 µm block map used in validation). Validated for 3 grades.
    technical : technical field T̂ (ctx.technical_field(neg_counts)); required.
    Returns dict with the global test (statistic, p), per-grade A counts, state centres, and the layer-2/3 results
    (`changes`; only significant states are reported, and only when the global p < alpha).
    """
    if technical is None:
        raise ValueError("dynamics_test needs the technical field (ctx.technical_field(neg_counts))")
    rng = np.random.default_rng() if rng is None else rng
    lab = collapse_labels(labels, a, b) if collapse else np.asarray(labels, np.int8)
    grade = np.asarray(grade, int)
    if grade.min() < 0 or grade.max() >= n_grades:
        raise ValueError(f"grade must be integers in 0 … {n_grades - 1}")
    ia, adj, raw, Exp = neighbourhood_states(ctx, lab, technical)
    st_obs = grade[ia]; nA_g = np.bincount(st_obs, minlength=n_grades)
    cl, cen, C = quantize_states(adj, rng)
    Wo, PIo = transport_statistic(st_obs[None], cl, C, n_grades, N_STATES, keep_pi=True)
    out = dict(statistic=float(Wo[0]), p=np.nan, n_A_by_grade=nA_g.tolist(), centres=cen, null_model="interaction-invariant, fixed counts",
               changes=None)
    if not np.isfinite(Wo[0]):
        out["note"] = f"a grade has fewer than {MIN_A} A cells with neighbours"
        return out
    pA, nonB = fit_interaction_invariant(ctx, lab, technical)
    HN = [null_histograms(ctx, draw_fixed_count(lab, pA, nonB, grade, rng, n_grades), Exp, cen, grade, n_grades)
          for _ in range(n_null)]
    Hn = np.stack([h for h, _ in HN], 1); Nn = np.stack([m for _, m in HN], 1)
    Wn, _ = transport_from_histograms(Hn, Nn, C)
    out["p"] = p_upper(Wo[0], Wn)
    out["changes"] = state_changes(Wo[0], Wn, Hn, PIo, cl, cen, st_obs, alpha, n_grades)
    out["description"] = describe(out["changes"])
    if return_null:
        out["null"] = Wn
        out["_internals"] = dict(ia=ia, adj=adj, raw=raw, Exp=Exp, cl=cl, C=C, H_null=Hn, N_null=Nn)
    return out
