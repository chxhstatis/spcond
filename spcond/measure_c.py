"""Measure c: how strongly gene counts are modulated by the technical field, relative to non-gene probes.

c = 0 means genes are unaffected by the field that modulates the non-gene probes; c = 1 means as strongly as the probes.
The tier is a coupling diagnostic, not by itself a calibration guarantee for a new dataset.

Estimator:
- cell clusters from one fixed pipeline (normalise to 1e4, log1p, TruncatedSVD 30, KMeans k=12, random_state=0);
- "inert" genes: detection ≥5 % and the lowest 10 % (≥10 genes) cross-cluster CV of cluster mean rates; their counts are
  summed into one inert pseudo-gene. The highest-CV genes form a marker pseudo-gene (consistency check);
- non-gene probes are split at random into two halves (10 splits × 2 directions = 20 pairs); T̂ from one half
  (20 nearest neighbours, excluding the cell), and both the pseudo-gene and the other probe half are regressed on the same T̂
  (Poisson log-linear, IRLS; offsets log(depth − y) and log(depth); covariates: cluster fixed effects, lDc, lDc²);
- c = mean(β_gene) / mean(β_probe), a relative coupling estimand under the common-attenuation assumption;
- approximate 95 % Fieller set using the joint spatial-block bootstrap covariance of both mean slopes;
  U = max(|lower|, |upper|) only if the denominator is demonstrably positive and the set bounded;
- tier I: U ≤ 0.5 (calibrated range), II: ≤1, III: ≤2, IV: >2. If the marker pseudo-gene falls in a higher tier than
  the inert one, the region is flagged "boundary undetermined".
A recovery check of the estimator (simulate a known c on the region's own cells and re-estimate it) is part of the
analysis scripts of the paper and is not included in this function.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import t
from joblib import Parallel, delayed
from .context import zs


def _knn_ex(tree, pts, K):
    K = min(K, len(pts) - 1)
    kn = tree.query(pts, K + 1)[1]
    isself = kn == np.arange(len(pts))[:, None]
    return np.take_along_axis(kn, np.argsort(isself, 1, kind="stable"), 1)[:, :K]


def _that_ex(F, K, D):
    return zs(np.log((F[K].sum(1) + 0.5) / D[K].sum(1)))


def _pois_beta(X, y, off, w):
    total = float(w @ y)
    if total <= 0 or np.ptp(X[:, -1]) == 0:
        return np.nan
    b = np.zeros(X.shape[1])
    b[0] = np.log(total / (w @ np.exp(off)))
    for _ in range(60):
        eta = np.clip(X @ b + off, -30, 30); mu = np.maximum(np.exp(eta), 1e-12); W = w * mu
        z = X @ b + (y - mu) / mu
        XtW = X.T * W; A = XtW @ X; A[np.diag_indices_from(A)] += 1e-8
        bn = np.linalg.solve(A, XtW @ z)
        if not np.all(np.isfinite(bn)):
            return np.nan
        if np.max(np.abs(bn - b)) < 1e-7:
            return float(bn[-1])
        b = bn
    return np.nan  # a non-converged fit is not evidence for a finite ratio


def _betas(w, Xbase, pairs, outs, logD):
    res = np.full((len(outs) + 1, len(pairs)), np.nan)
    for j, (Th, Fo) in enumerate(pairs):
        X = np.column_stack([Xbase, Th])
        for i, (y, off) in enumerate(outs):
            res[i, j] = _pois_beta(X, y, off, w)
        res[-1, j] = _pois_beta(X, Fo, logD, w)
    return res


def _fieller(g, p, cov, critical):
    """Invert (g-r*p)^2 <= q*Var(g-r*p); preserve disjoint and unbounded sets."""
    if not np.isfinite([g, p, critical]).all() or not np.isfinite(cov).all():
        return "unavailable", ()
    q = critical ** 2
    a, h, c = p*p - q*cov[1, 1], g*p - q*cov[0, 1], g*g - q*cov[0, 0]
    if a == 0:
        if h == 0:
            return ("all_real", ((-np.inf, np.inf),)) if c <= 0 else ("empty", ())
        end = c / (2*h)
        return "half_line", ((end, np.inf),) if h > 0 else ((-np.inf, end),)
    disc = h*h - a*c
    if disc < 0 and -disc <= 16*np.finfo(float).eps*(h*h + abs(a*c)):
        disc = 0.
    if disc < 0:
        return ("all_real", ((-np.inf, np.inf),)) if a < 0 else ("empty", ())
    root = h + np.copysign(np.sqrt(disc), h)
    lo, hi = sorted((root/a, c/root)) if root else (h/a, h/a)
    if a > 0:
        return "bounded", ((lo, hi),)
    if lo == hi:
        return "all_real", ((-np.inf, np.inf),)
    return "disjoint", ((-np.inf, lo), (hi, np.inf))


def _residual_basis(pcs, n):
    s = np.asarray(pcs, float)
    if s.ndim == 1:
        s = s[:, None]
    if s.ndim != 2 or s.shape[0] != n or s.shape[1] == 0 or not np.isfinite(s).all():
        raise ValueError("residualize_pcs must contain finite, cell-aligned gene PC scores")
    u, d, _ = np.linalg.svd(s - s.mean(0), full_matrices=False)
    return u[:, d > d[0] * max(s.shape) * np.finfo(float).eps]


def tier_of(U):
    if not np.isfinite(U):
        return "undetermined"
    return "I" if U <= 0.5 else "II" if U <= 1 else "III" if U <= 2 else "IV"


def measure_c(xy, genes, negs, n_split=10, k_clusters=12, block=200.0, n_boot=200, rng=None, verbose=True,
              *, residualize_pcs=None, n_jobs=1):
    """Estimate c on one region (the protocol used a central window of up to 40,000 cells).

    genes : (n, n_genes) counts of gene features; negs : (n, n_nongene) counts of non-gene features (≥2 features).
    residualize_pcs : optional (n,) or (n,p) prespecified biological PC scores. Project each
        training-half field off the scores and intercept before fitting; held-out probes are untouched.
    n_jobs : joblib parallel jobs for paired block resamples. Seeds are independent of scheduling.
    ci is the bounded Fieller interval when the denominator is positively identified; otherwise
    ci and U are NaN, tier is undetermined and fieller retains the full confidence set. Ratios
    outside the identified regime are descriptive only. n_boot=0 returns point estimates only.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(20261101 if rng is None else rng)
    xy = np.asarray(xy, float); Mg = sparse.csr_matrix(genes); Mng = sparse.csr_matrix(negs)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError("xy must contain at least two finite (x,y) coordinates")
    if Mg.shape[0] != len(xy) or Mng.shape[0] != len(xy):
        raise ValueError("count matrices must be cell-aligned with xy")
    if any(np.any(m.data < 0) or not np.isfinite(m.data).all() for m in (Mg, Mng)):
        raise ValueError("feature counts must be finite and nonnegative")
    if not np.isfinite(block) or block <= 0 or n_split < 1 or n_boot < 0 or not 1 <= k_clusters <= len(xy):
        raise ValueError("invalid block size, split, bootstrap or cluster count")
    n = len(xy); RI = np.arange(n)
    D = np.asarray(Mg.sum(1)).ravel().astype(float)
    if np.any(D <= 0) or Mg.shape[1] < 20:
        raise ValueError("need positive gene depth and at least 20 candidate gene features")
    logD = np.log(D); lDc = logD - logD.mean()
    tree = cKDTree(xy); K20 = _knn_ex(tree, xy, 20)
    Xn = sparse.csr_matrix(sparse.diags(1e4 / D) @ Mg); Xn.data = np.log1p(Xn.data)
    Z = TruncatedSVD(min(30, *Mg.shape), random_state=0).fit_transform(Xn)
    cl = KMeans(k_clusters, n_init=20, random_state=0).fit_predict(Z)
    _, cl = np.unique(cl, return_inverse=True)
    k_clusters = cl.max() + 1
    freq = np.bincount(cl) / n
    det = np.asarray((Mg > 0).mean(0)).ravel(); cand = np.where(det >= 0.05)[0]
    OH = sparse.csr_matrix((np.ones(n), (RI, cl)), shape=(n, k_clusters))
    mk = (OH.T @ Mg[:, cand]).toarray() / np.asarray(OH.T @ D).ravel()[:, None]
    mbar = freq @ mk; cv = np.sqrt(freq @ (mk - mbar) ** 2) / mbar
    nsel = max(10, int(np.ceil(0.10 * len(cand))))
    if len(cand) < 2 * nsel:
        raise ValueError("too few candidate genes (detection ≥5 %)")
    order = cand[np.argsort(cv, kind="stable")]; inert, marker = order[:nsel], order[-nsel:]
    yI = np.asarray(Mg[:, inert].sum(1)).ravel().astype(float); offI = np.log(np.maximum(D - yI, 1))
    yM = np.asarray(Mg[:, marker].sum(1)).ravel().astype(float); offM = np.log(np.maximum(D - yM, 1))
    nf = Mng.shape[1]
    if nf < 2:
        raise ValueError("need ≥2 non-gene features to split")
    Pc = Mng.tocsc()
    SPL = [np.array_split(rng.permutation(nf), 2) for _ in range(n_split)]
    basis = None if residualize_pcs is None else _residual_basis(residualize_pcs, n)
    pairs = []
    for s in SPL:
        Fa, Fb = (np.asarray(Pc[:, h].sum(1)).ravel().astype(float) for h in s)
        for field_counts, outcome in ((Fa, Fb), (Fb, Fa)):
            field = _that_ex(field_counts, K20, D)
            if basis is not None:
                residual = field - field.mean() - basis @ (basis.T @ field)
                field = zs(residual) if np.linalg.norm(residual) > np.finfo(float).eps * n else np.zeros(n)
            pairs.append((field, outcome))
    Xb = np.column_stack([np.ones(n), *(cl == k for k in range(1, k_clusters)), lDc, lDc ** 2])
    outs = [(yI, offI), (yM, offM)]
    pt = _betas(np.ones(n), Xb, pairs, outs, logD).mean(1)
    tiles = np.floor(xy / block).astype(np.int64)
    _, binv = np.unique(tiles, axis=0, return_inverse=True)
    nb = int(binv.max() + 1)

    def bootstrap(seed):
        draws = np.random.default_rng(seed).integers(nb, size=nb)
        weights = np.bincount(draws, minlength=nb)[binv].astype(float)
        return _betas(weights, Xb, pairs, outs, logD).mean(1)

    seeds = rng.integers(2**63, size=n_boot if nb > 1 else 0, dtype=np.uint64)
    samples = Parallel(n_jobs=n_jobs, prefer="threads", verbose=5 if verbose else 0)(
        delayed(bootstrap)(seed) for seed in seeds)
    boot = np.asarray(samples).reshape(-1, 3)
    probe = pt[-1]
    bp = boot[np.isfinite(boot[:, -1]), -1]
    critical = t.ppf(.975, nb - 1) if nb > 1 else np.nan
    half = critical * bp.std(ddof=1) if len(bp) >= 2 else np.nan
    plo, phi = probe - half, probe + half
    weak = not np.isfinite(plo) or plo <= 0
    out = dict(beta_probe=float(probe), beta_probe_lo=plo, beta_probe_hi=phi,
               beta_probe_ci=(plo, phi), beta_probe_identified=not weak)
    for i, k in enumerate(("inert", "marker")):
        paired = boot[:, [i, 2]]
        paired = paired[np.isfinite(paired).all(1)]
        cov = np.cov(paired.T) if len(paired) >= 2 else np.full((2, 2), np.nan)
        kind, intervals = _fieller(pt[i], probe, cov, critical)
        identified = not weak and kind == "bounded"
        ci = intervals[0] if identified else (np.nan, np.nan)
        U = max(map(abs, ci))
        out[k] = dict(c=pt[i] / probe if probe != 0 else np.nan, ci=ci, U=U, tier=tier_of(U),
                      unidentifiable=not identified, n_boot_valid=len(paired),
                      fieller=dict(kind=kind, intervals=intervals, slope_covariance=cov.tolist()))
    out["unidentifiable"] = out["inert"]["unidentifiable"]
    out["status"] = ("point_only" if not n_boot else "unidentifiable" if out["unidentifiable"] else "identified")
    rank = {"I": 1, "II": 2, "III": 3, "IV": 4, "undetermined": 9}
    out["boundary_undetermined"] = (out["inert"]["unidentifiable"] or out["marker"]["unidentifiable"]
                                    or rank[out["marker"]["tier"]] > rank[out["inert"]["tier"]])
    out["validated_for_niche_test"] = out["inert"]["tier"] == "I" and not out["boundary_undetermined"]
    out["diagnostics"] = dict(n_cells=n, n_genes=Mg.shape[1], n_nongene=nf, n_candidates=len(cand), n_inert=nsel,
                              beta_probe=probe, beta_probe_ci=(plo, phi), beta_inert=pt[0], beta_marker=pt[1],
                              n_blocks=nb, n_boot=n_boot, n_boot_probe_valid=len(bp), n_split=n_split,
                              residual_pc_rank=0 if basis is None else basis.shape[1],
                              ci_method="paired spatial-block bootstrap covariance; Fieller, t(blocks-1)")
    return out
