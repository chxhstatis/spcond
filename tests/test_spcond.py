"""Self-contained tests on synthetic regions (no external data). Run with pytest, or: python tests/test_spcond.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spcond as sc


def make_region(n=4000, side=1400.0, seed=0, nfeat=30):
    """Uniform cells in a square (µm), log-normal depth, and non-gene features modulated by a smooth technical field."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, side, (n, 2))
    depth = np.round(rng.lognormal(6.0, 0.4, n)) + 20
    T = np.sin(xy[:, 0] / 300.0) + np.cos(xy[:, 1] / 250.0)
    lam = 0.004 * depth * np.exp(0.5 * (T - T.mean())) / nfeat
    neg = rng.poisson(lam[:, None], (n, nfeat)).astype(float)
    return xy, depth, neg, rng


def labels_regional(xy, rng, side=1400.0):
    """A and B both enriched on the left; independent of each other given position (no niche)."""
    p = 0.02 + 0.16 / (1 + np.exp((xy[:, 0] - side / 2) / 100.0))
    u = rng.random(len(xy))
    return np.where(u < p, 1, np.where(u < 2 * p, 2, 0)).astype(np.int8)


def labels_niche(ctx, rng, beta=0.8, beta_slope=0.0, s=None):
    """B at random (10 %); A drawn among the other cells with weights exp(beta * z(number of B within 30 µm))."""
    n = ctx.n
    lab = np.zeros(n, np.int8); lab[rng.choice(n, n // 10, replace=False)] = 2
    nb = np.asarray(ctx.NB @ (lab == 2).astype(np.float32)).ravel()
    b = beta + (beta_slope * s if s is not None else 0.0)
    w = np.exp(b * sc.zs(nb)); w[lab == 2] = 0
    lab[rng.choice(n, n // 10, replace=False, p=w / w.sum())] = 1
    return lab


def test_technical_field_and_context():
    xy, depth, neg, rng = make_region()
    ctx = sc.SpatialContext(xy, depth)
    assert ctx.check(warn=False) == []
    th = ctx.technical_field(neg.sum(1))
    assert th.shape == (ctx.n,) and abs(th.mean()) < 1e-9 and abs(th.std() - 1) < 1e-6
    true = np.sin(xy[:, 0] / 300.0) + np.cos(xy[:, 1] / 250.0)
    assert np.corrcoef(th, true)[0, 1] > 0.3            # the pooled field follows the injected one


def test_regional_coenrichment_is_not_a_niche():
    xy, depth, neg, rng = make_region(seed=1)
    ctx = sc.SpatialContext(xy, depth); th = ctx.technical_field(neg.sum(1))
    lab = labels_regional(xy, rng)
    free = sc.niche_test(ctx, lab, null_mode="N0", rng=np.random.default_rng(2), collapse=False)
    cond = sc.niche_test(ctx, lab, technical=th, rng=np.random.default_rng(2), collapse=False)
    assert free["p"] < 0.05, free          # free permutation reads the compartment as a niche
    assert cond["p"] > 0.05, cond          # the conditional null does not


def test_true_niche_is_detected():
    xy, depth, neg, rng = make_region(seed=3)
    ctx = sc.SpatialContext(xy, depth); th = ctx.technical_field(neg.sum(1))
    lab = labels_niche(ctx, rng, beta=0.8)
    cond = sc.niche_test(ctx, lab, technical=th, rng=np.random.default_rng(4), collapse=False, return_null=True)
    assert cond["p"] < 0.05 and cond["statistic"] > 1 and len(cond["null"]) == 199, cond["p"]


def test_evolution_composition_gradient_and_trend():
    # composition gradient only (B more common to the right, no niche trend): rejections should stay rare
    rej = 0
    for seed in range(8):
        xy, depth, neg, rng = make_region(n=6000, side=1700.0, seed=100 + seed)
        ctx = sc.SpatialContext(xy, depth); s = sc.rank01(xy[:, 0])
        lab = np.zeros(ctx.n, np.int8); lab[rng.random(ctx.n) < 0.04 + 0.16 * s] = 2
        free_idx = np.where(lab == 0)[0]; lab[rng.choice(free_idx, ctx.n // 10, replace=False)] = 1
        r0 = sc.evolution_test(ctx, lab, xy[:, 0], n_null=99, rng=np.random.default_rng(seed), collapse=False)
        assert np.isfinite(r0["statistic"])
        rej += r0["p"] < 0.05
    assert rej <= 3, rej
    # niche that strengthens along the axis
    xy, depth, neg, rng = make_region(n=6000, side=1700.0, seed=5)
    ctx = sc.SpatialContext(xy, depth); s = sc.rank01(xy[:, 0])
    lab = labels_niche(ctx, rng, beta=0.0, beta_slope=1.6, s=s)
    r1 = sc.evolution_test(ctx, lab, xy[:, 0], rng=np.random.default_rng(7), collapse=False)
    assert r1["statistic"] > 0 and r1["p"] < 0.05, r1


def test_windows_and_combination():
    xy, depth, neg, rng = make_region(n=9000, side=2100.0, seed=8)
    W = sc.split_windows(xy, None, 4000)
    assert sorted(np.concatenate(W).tolist()) == list(range(9000)) and max(len(w) for w in W) <= 4000
    assert np.isclose(sc.combine_pvalues([0.003, 1.0], "acat"), 0.5)  # opposite clipped tails cancel
    assert sc.combine_pvalues([0.01, 0.5], "bonferroni") == 0.02
    lab = labels_regional(xy, rng, side=2100.0)
    r = sc.wholeslide_niche(xy, depth, neg.sum(1), lab, cap=4000, n_null=99, rng=np.random.default_rng(9), collapse=False)
    assert len(r["windows"]) == len(W) and 0 < r["p"] <= 1


def test_pseudotype_control_runs():
    xy, depth, neg, rng = make_region(n=3000, seed=10)
    ctx = sc.SpatialContext(xy, depth)
    r = sc.pseudotype_control(ctx, neg, n_splits=4, n_null=49, rng=np.random.default_rng(11))
    assert 0 <= r["rate_conditional"] <= 1 and 0 <= r["rate_free"] <= 1 and len(r["table"]) == 8


def test_dynamics_runs_and_detects_change():
    xy, depth, neg, rng = make_region(n=6000, side=1700.0, seed=12)
    ctx = sc.SpatialContext(xy, depth); th = ctx.technical_field(neg.sum(1)); s = sc.rank01(xy[:, 0])
    grade = np.minimum((s * 3).astype(int), 2)
    lab = labels_niche(ctx, rng, beta=0.0, beta_slope=2.0, s=s)
    r = sc.dynamics_test(ctx, lab, grade, technical=th, n_null=99, rng=np.random.default_rng(13), collapse=False)
    assert np.isfinite(r["statistic"]) and r["p"] < 0.05 and len(r["n_A_by_grade"]) == 3, r["p"]


def test_measure_c_runs():
    rng = np.random.default_rng(14); n, ng = 3000, 120
    xy = rng.uniform(0, 1200, (n, 2)); cl = rng.integers(0, 4, n)
    base = rng.gamma(2.0, 1.0, (4, ng)); base[:, :60] = base[0, :60]            # first 60 genes do not differ between clusters
    genes = rng.poisson(base[cl] * 1.5)
    negs = rng.poisson(0.05, (n, 20))
    r = sc.measure_c(xy, genes, negs, n_boot=20, k_clusters=4, verbose=False)
    assert set(r) >= {"inert", "marker", "validated_for_niche_test"} and np.isfinite(r["inert"]["c"])


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f(); print("ok  ", k)
    print("all tests passed")
