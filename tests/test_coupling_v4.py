"""Inference and numerical edge cases for coupling, evolution and transport."""
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from spcond import SpatialContext, dynamics_test, evolution_slope, evolution_test, measure_c
from spcond.dynamics import _calibrated_probs, sinkhorn
from spcond.evolution import p_two_sided
from spcond.measure_c import _fieller


def test_fieller_uses_joint_covariance_and_preserves_disjoint_sets():
    # Perfectly proportional slopes give a singleton, not the wide independent-errors CI.
    kind, intervals = _fieller(2., 4., np.array([[.25, .5], [.5, 1.]]), 1.96)
    assert kind == 'bounded'
    np.testing.assert_allclose(intervals[0], [.5, .5])
    kind, ((a, b), (c, d)) = _fieller(2., .1, np.diag([.01, 1.]), 1.96)
    assert kind == 'disjoint' and a == -np.inf and b < 0 < c and d == np.inf


def coupling_data():
    rng = np.random.default_rng(83)
    xy = rng.uniform(0, 450, (240, 2))
    genes = rng.poisson(3., (len(xy), 32))
    field = (xy[:, 0] - 225.) / 120.
    negs = rng.poisson(np.exp(field[:, None]), (len(xy), 4))
    return xy, genes, negs, field


def test_coupling_parallel_block_bootstrap_and_residualization():
    xy, genes, negs, field = coupling_data()
    opts = dict(n_split=1, k_clusters=2, block=65, n_boot=8, rng=7, verbose=False)
    serial = measure_c(xy, genes, negs, **opts)
    parallel = measure_c(xy, genes, negs, n_jobs=2, **opts)
    np.testing.assert_allclose(serial['inert']['ci'], parallel['inert']['ci'], atol=1e-10)
    np.testing.assert_allclose(serial['beta_probe_ci'], parallel['beta_probe_ci'], atol=1e-10)
    assert 0 < serial['beta_probe_lo'] < serial['beta_probe'] < serial['beta_probe_hi']
    abl = measure_c(xy, genes, negs, residualize_pcs=field, **opts)
    assert abs(abl['beta_probe']) < serial['beta_probe'] / 2
    assert abl['beta_probe_lo'] <= 0 and abl['unidentifiable']
    assert abl['inert']['tier'] == 'undetermined' and not abl['validated_for_niche_test']
    point = measure_c(xy, genes, negs, **{**opts, 'n_boot': 0})
    assert point['inert']['c'] == pytest.approx(serial['inert']['c'])
    assert point['inert']['fieller']['kind'] == 'unavailable' and np.isnan(point['beta_probe_lo'])


def test_field_ablation_never_residualizes_heldout_counts(monkeypatch):
    mod = importlib.import_module('spcond.measure_c')
    xy, genes, negs, pc = coupling_data()
    seen = []
    original = mod._betas

    def record(w, x, pairs, ys, depth):
        seen.append(pairs)
        return original(w, x, pairs, ys, depth)

    monkeypatch.setattr(mod, '_betas', record)
    for score in (None, pc):
        measure_c(xy, genes, negs, n_split=1, k_clusters=2, n_boot=0, rng=11,
                  residualize_pcs=score, verbose=False)
    for (before, heldout), (after, check) in zip(*seen):
        np.testing.assert_array_equal(heldout, check)
        assert abs(np.corrcoef(before, pc)[0, 1]) > .5
        assert abs(np.corrcoef(after, pc)[0, 1]) < 1e-12


def test_evolution_empty_neighbour_bin_has_finite_sample_leverage():
    # Each anchor in the second bin sees a B, none in the first does. Same B prevalence.
    labels = np.tile([1]*5 + [2]*5, 2)
    graph = csr_matrix((np.ones(10), (np.r_[0:5, 10:15], np.r_[1, 2, 3, 4, 0, 15:20])), shape=(20, 20))
    ctx = SimpleNamespace(n=20, NB=graph, deg=np.asarray(graph.sum(1)).ravel())
    axis = np.repeat([.25, .75], 10)
    assert evolution_slope(ctx, labels, axis, 2) == pytest.approx(np.log(11))
    assert evolution_slope(ctx, labels, 1 - axis, 2) == pytest.approx(-np.log(11))


def test_sinkhorn_checks_both_marginals_and_flags_nonconvergence():
    a, b = np.array([[.8, .2, 0.]]), np.array([[.2, .5, .3]])
    C = np.abs(np.arange(3)[:, None] - np.arange(3))
    cost, pi, info = sinkhorn(a, b, C, return_diagnostics=True, tol=1e-8)
    assert cost[0] > 0 and info['converged'][0]
    np.testing.assert_allclose(pi.sum(1), b, atol=1e-8)
    np.testing.assert_allclose(pi.sum(2), a, atol=1e-8)
    with pytest.raises(RuntimeError, match='residual'):
        sinkhorn(a, b, C, n_iter=1)
    bad, _, info = sinkhorn(a, b, C, n_iter=1, return_diagnostics=True)
    assert np.isnan(bad[0]) and not info['converged'][0] and info['residual'][0] > info['tolerance']
    cost, pi = sinkhorn(a, b, C * 0)
    np.testing.assert_allclose(cost, 0.)
    np.testing.assert_allclose(pi.sum(2), a)


def test_nearly_disconnected_transport_refines_without_changing_the_objective():
    # A tiny imbalance between two weakly connected components takes many thousands
    # of ordinary Sinkhorn updates to transfer. Include an entirely empty state.
    a = np.array([[.500025, .499975, 0.]])
    b = np.array([[.5, .5, 0.]])
    C = 1. - np.eye(3)
    _, pi, info = sinkhorn(a, b, C, tol=1e-8, return_diagnostics=True)
    assert info["refined"][0] and info["pre_refinement_residual"][0] > 1e-5
    assert info["converged"][0] and info["residual"][0] <= 1e-8
    P = pi[0]
    np.testing.assert_allclose(P.sum(1), a[0], atol=1e-8, rtol=0)
    np.testing.assert_allclose(P.sum(0), b[0], atol=1e-8, rtol=0)
    # Diagonal row/column scalings preserve the Gibbs kernel cross-ratio exactly.
    np.testing.assert_allclose(np.log(P[0, 0]*P[1, 1] / (P[0, 1]*P[1, 0])), 2 / .05)


def test_grade_calibration_shifts_logits_not_fixed_count_odds():
    eta = np.array([-300., -2., 0., .5, 1., 300.])
    p = _calibrated_probs(eta, 3)
    assert p.sum() == pytest.approx(3.) and p[1] < p[2] < p[3]
    np.testing.assert_allclose(p, _calibrated_probs(eta + 30., 3))
    np.testing.assert_array_equal(_calibrated_probs(eta, 6), np.ones(6))
    np.testing.assert_array_equal(_calibrated_probs(eta, 0), np.zeros(6))


def test_direction_reversal_and_state_ablation_apply_to_null_too():
    rng = np.random.default_rng(49)
    n = 600
    xy = rng.uniform(0, 330, size=(n, 2))
    ctx = SpatialContext(xy, rng.uniform(25, 50, n), l_block=45.)
    grade = np.arange(n) % 2
    lab = rng.choice(3, n, p=[.45, .25, .30])
    opts = dict(technical=None, n_null=9, n_grades=2, rng=5, return_null=True, n_boot=9,
                include_homotypic=False, sampler='calibrated_bernoulli')
    reverse = dynamics_test(ctx, lab, grade, reverse=True, **opts)
    manual = dynamics_test(ctx, lab, grade, a=2, b=1, **opts)
    assert reverse['direction'] == 'B_to_A' and reverse['centres'].shape == (8, 2)
    np.testing.assert_allclose(reverse['null'], manual['null'])
    np.testing.assert_allclose(reverse['n_A_by_grade'], np.bincount(grade[(lab == 2) & (ctx.deg > 0)]))
    assert reverse['p'] == reverse['p_two_sided'] == p_two_sided(reverse['statistic'], reverse['null'])
    assert reverse['p_upper_legacy'] == (1 + (reverse['null'] >= reverse['statistic']).sum()) / 10
    assert np.isfinite(reverse['effect_ci']).all()
    assert reverse['sinkhorn']['null']['n_failed'] == 0
    assert np.isfinite(reverse['changes']['table'][0]['change_ci']).all()
    trend = evolution_test(ctx, lab, xy[:, 0], n_segments=2, rng=5, n_null=9, n_boot=12)
    assert np.isfinite(trend['effect_ci']).all() and trend['p_two_sided'] == trend['p']
