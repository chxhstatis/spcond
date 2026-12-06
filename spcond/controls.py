"""Split-probe negative-control diagnostics on a fixed region.

The support diagnostic is measured *before* resolving A/B overlaps: each
label must fill its quota with positive counts, and the held-out field third
must have counts. Biological inertness is not assumed or demonstrated.
"""
import numpy as np
from scipy import sparse
from joblib import Parallel, delayed
from scipy.stats import norm
from .niche import niche_test


def _rate_ci(hits, n):
    """Wilson 95% interval for the rejection probability over randomized draws."""
    if not n:
        return (np.nan, np.nan)
    z = norm.isf(0.025)
    p = hits / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    margin = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return (max(0., center-margin), min(1., center+margin))


def _quota_labels(counts, depth, quota, rng):
    # Only randomize *exact ties at the boundary*, never distinct scores.
    scores = counts / depth
    cutoff = np.partition(scores, -quota)[-quota]
    selected = scores > cutoff
    tied = np.flatnonzero(scores == cutoff)
    need = quota - int(selected.sum())
    selected[tied if need == len(tied) else rng.choice(tied, need, replace=False)] = True
    return selected


def pseudotype_control(ctx, neg_matrix, n_splits=40, n_null=199, top=0.10, M=20, rng=None,
                       alpha=0.05, bound=0.10, *, min_support=0.9, zero_fill=False, n_jobs=1):
    """Run two-sided finite-MC niche tests on disjoint A/B/field feature thirds.

    ``supported_splits/n_splits`` is the count-support metric (default pass:
    ≥36/40). With ``zero_fill=False`` (default), a quota requiring zero-count
    cells is not tested. Opt-in random zero filling produces *labeled* replay
    rows only; these do not enter the supported rejection rate. Missing,
    unfittable and resolution-limited tests cannot count as a passed split.
    Wilson intervals describe split-randomization uncertainty on this slide,
    not variation between biological samples.
    """
    rng = np.random.default_rng(0 if rng is None else rng)
    ng = sparse.csc_matrix(neg_matrix)
    n, nfeat = ng.shape
    if n != ctx.n:
        raise ValueError("neg_matrix rows differ from the number of cells")
    if nfeat < 6:
        raise ValueError("need >=6 non-gene features to split into thirds")
    if np.any(~np.isfinite(ng.data)) or np.any(ng.data < 0):
        raise ValueError("neg_matrix must contain finite nonnegative counts")
    if not (0 < top < 0.5 and int(top*n) >= 1 and n_splits >= 1 and n_null >= 1
            and 0 < alpha < 1 and 0 <= bound <= 1 and 0 < min_support <= 1):
        raise ValueError("invalid split quota, trial counts or gate thresholds")
    quota = int(top*n)

    def run(k, seed):
        local = np.random.default_rng(seed)
        thirds = np.array_split(local.permutation(nfeat), 3)
        a, b, f = (np.asarray(ng[:, t].sum(1)).ravel() for t in thirds)
        n_a, n_b, field_total = np.count_nonzero(a), np.count_nonzero(b), float(f.sum())
        needs_zeros = min(n_a, n_b) < quota
        supported = not needs_zeros and field_total > 0
        fill = bool(needs_zeros and zero_fill)
        base = dict(split=k, quota=quota, positive_A=int(n_a), positive_B=int(n_b),
                    field_counts=field_total, supported=supported, zero_fill_required=bool(needs_zeros),
                    zero_tie_broken=fill)
        test = not needs_zeros or fill
        if test:
            sel_a = _quota_labels(a, ctx.D, quota, local)
            sel_b = _quota_labels(b, ctx.D, quota, local)
            lab = np.zeros(n, np.int8)
            lab[sel_a] = 1
            lab[sel_b] = 2
            overlap = sel_a & sel_b
            lab[overlap] = local.integers(1, 3, size=int(overlap.sum()))
        rows = []
        for nm, mode in (("free", "N0"), ("conditional", "N3c")):
            if not test or (mode == "N3c" and not field_total):
                result = dict(status="zero_quota" if not test else "empty_field", p=np.nan,
                              statistic=np.nan, n_null_valid=0, effect=np.nan, effect_ci95=(np.nan, np.nan))
            else:
                field = ctx.technical_field(f, M) if mode == "N3c" else None
                result = niche_test(ctx, lab, technical=field, collapse=False, null_mode=mode,
                                    n_null=n_null, rng=local)
            rows.append(dict(base, **result, null=nm))
        return rows

    seeds = rng.integers(2**63, size=n_splits, dtype=np.uint64)
    batches = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(run)(k, s) for k, s in enumerate(seeds))
    rows = [row for batch in batches for row in batch]
    supported = sum(batch[0]["supported"] for batch in batches)
    needed = int(np.ceil(min_support*n_splits))
    out = dict(n_splits=n_splits, supported_splits=int(supported), support_fraction=supported/n_splits,
               required_splits=needed, support_passed=bool(supported >= needed),
               zero_tie_broken=any(r["zero_tie_broken"] for r in rows), table=rows,
               n_zero_fill_required=sum(batch[0]["zero_fill_required"] for batch in batches),
               inference="two-sided finite Monte Carlo; Wilson 95% CI for supported split rejection probability")
    for nm in ("free", "conditional"):
        valid = [r for r in rows if r["null"] == nm and r["supported"] and np.isfinite(r["p"])]
        hits = sum(r["p"] < alpha for r in valid)
        out[f"n_valid_{nm}"] = len(valid)
        out[f"rate_{nm}"] = hits/len(valid) if valid else np.nan
        out[f"ci95_{nm}"] = _rate_ci(hits, len(valid))
        out[f"n_resolved_{nm}"] = sum(2/(r["n_null_valid"]+1) < alpha for r in valid)
    out["passed"] = bool(out["n_resolved_conditional"] == out["n_valid_conditional"] >= needed
                         and out["rate_conditional"] <= bound)
    return out
