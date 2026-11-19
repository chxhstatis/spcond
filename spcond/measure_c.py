"""Measure c: how strongly gene counts are modulated by the technical field, relative to non-gene probes.

c = 0 means genes are unaffected by the field that modulates the non-gene probes; c = 1 means as strongly as the probes.
The niche test is calibrated for c ≤ 0.5, so c should be measured before the test is used.

Estimator:
- cell clusters from one fixed pipeline (normalise to 1e4, log1p, TruncatedSVD 30, KMeans k=12, random_state=0);
- "inert" genes: detection ≥5 % and the lowest 10 % (≥10 genes) cross-cluster CV of cluster mean rates; their counts are
  summed into one inert pseudo-gene. The highest-CV genes form a marker pseudo-gene (consistency check);
- non-gene probes are split at random into two halves (10 splits × 2 directions = 20 pairs); T̂ from one half
  (20 nearest neighbours, excluding the cell), and both the pseudo-gene and the other probe half are regressed on the same T̂
  (Poisson log-linear, IRLS; offsets log(depth − y) and log(depth); covariates: cluster fixed effects, lDc, lDc²);
- c = mean(β_gene) / mean(β_probe): the attenuation from using a noisy T̂ is the same on both sides and cancels;
- 95 % interval: 200 µm spatial-block bootstrap (B = 200); U = max(|lower|, |upper|);
- tier I: U ≤ 0.5 (calibrated range), II: ≤1, III: ≤2, IV: >2. If the marker pseudo-gene falls in a higher tier than
  the inert one, the region is flagged "boundary undetermined".
A recovery check of the estimator (simulate a known c on the region's own cells and re-estimate it) is part of the
analysis scripts of the paper and is not included in this function.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .context import zs


def _knn_ex(tree, pts, K):
    kn = tree.query(pts, K + 2)[1]
    isself = kn == np.arange(len(pts))[:, None]
    return np.take_along_axis(kn, np.argsort(isself, 1, kind="stable"), 1)[:, :K]


def _that_ex(F, K, D):
    return zs(np.log((F[K].sum(1) + 0.5) / D[K].sum(1)))


def _pois_beta(X, y, off, w):
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(float((w * y).sum()), 1e-9) / float((w * np.exp(off)).sum()))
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
    return float(b[-1])


def _betas(w, Xbase, pairs, outs, logD):
    res = np.full((len(outs) + 1, len(pairs)), np.nan)
    for j, (Th, Fo) in enumerate(pairs):
        X = np.column_stack([Xbase, Th])
        for i, (y, off) in enumerate(outs):
            res[i, j] = _pois_beta(X, y, off, w)
        res[-1, j] = _pois_beta(X, Fo, logD, w)
    return res


def _ratio(bg, bp):
    return float(np.nanmean(bg) / np.nanmean(bp))


def tier_of(U):
    if not np.isfinite(U):
        return "undetermined"
    return "I" if U <= 0.5 else "II" if U <= 1 else "III" if U <= 2 else "IV"


def measure_c(xy, genes, negs, n_split=10, k_clusters=12, block=200.0, n_boot=200, rng=None, verbose=True):
    """Estimate c on one region (the protocol used a central window of up to 40,000 cells).

    genes : (n, n_genes) counts of gene features; negs : (n, n_nongene) counts of non-gene features (≥2 features).
    Returns dict with c (inert), its interval, U and tier; the same for the marker pseudo-gene; and diagnostics.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(20261101) if rng is None else rng
    xy = np.asarray(xy, float); Mg = sparse.csr_matrix(genes); Mng = sparse.csr_matrix(negs)
    n = len(xy); RI = np.arange(n)
    D = np.asarray(Mg.sum(1)).ravel().astype(float)
    logD = np.log(D); lDc = logD - logD.mean()
    tree = cKDTree(xy); K20 = _knn_ex(tree, xy, 20)
    Xn = sparse.csr_matrix(sparse.diags(1e4 / D) @ Mg); Xn.data = np.log1p(Xn.data)
    Z = TruncatedSVD(30, random_state=0).fit_transform(Xn)
    cl = KMeans(k_clusters, n_init=4, random_state=0).fit_predict(Z)
    freq = np.bincount(cl, minlength=k_clusters) / n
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
    FAB = [tuple(np.asarray(Pc[:, h].sum(1)).ravel().astype(float) for h in s) for s in SPL]
    pairs = []
    for Fa, Fb in FAB:
        pairs += [(_that_ex(Fa, K20, D), Fb), (_that_ex(Fb, K20, D), Fa)]
    FE = np.column_stack([(cl == k).astype(float) for k in range(1, k_clusters)])
    Xb = np.column_stack([np.ones(n), FE, lDc, lDc ** 2])
    outs = [(yI, offI), (yM, offM)]
    pt = _betas(np.ones(n), Xb, pairs, outs, logD)
    est = {"inert": _ratio(pt[0], pt[-1]), "marker": _ratio(pt[1], pt[-1])}
    bb = np.floor(xy[:, 0] / block).astype(np.int64) * 1_000_003 + np.floor(xy[:, 1] / block).astype(np.int64)
    binv = np.unique(bb, return_inverse=True)[1]; nb = binv.max() + 1
    boots = {"inert": [], "marker": []}
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(nb, size=nb), minlength=nb)[binv].astype(float)
        r = _betas(cnt, Xb, pairs, outs, logD)
        boots["inert"].append(_ratio(r[0], r[-1])); boots["marker"].append(_ratio(r[1], r[-1]))
        if verbose and (b + 1) % 50 == 0:
            print(f"[spcond.measure_c] bootstrap {b+1}/{n_boot}")
    out = {}
    for k in ("inert", "marker"):
        x = np.asarray(boots[k], float); x = x[np.isfinite(x)]
        lo, hi = (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)
        U = max(abs(lo), abs(hi)) if np.isfinite(lo) else np.nan
        out[k] = dict(c=est[k], ci=(lo, hi), U=U, tier=tier_of(U), n_boot_valid=len(x))
    rank = {"I": 1, "II": 2, "III": 3, "IV": 4, "undetermined": 9}
    out["boundary_undetermined"] = rank[out["marker"]["tier"]] > rank[out["inert"]["tier"]]
    out["validated_for_niche_test"] = out["inert"]["tier"] == "I" and not out["boundary_undetermined"]
    out["diagnostics"] = dict(n_cells=n, n_genes=Mg.shape[1], n_nongene=nf, n_candidates=len(cand), n_inert=nsel,
                              beta_probe=float(np.nanmean(pt[-1])), beta_inert=float(np.nanmean(pt[0])), n_blocks=int(nb))
    return out
