"""Window nulls: geometries, identifiable fields, finite tails and signed estimates."""
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from spcond import SpatialContext, combine_pvalues, conditional_null, niche_test, wholeslide_niche
from spcond.niche import _design


def paired_region(pairs=40):
    # One spatial block and one graph component per pair; every A contacts one B.
    x = np.repeat(np.arange(pairs) * 300., 2) + np.tile([0., 1.], pairs)
    xy = np.column_stack((x, np.zeros_like(x)))
    return SpatialContext(xy, np.ones(len(x))), np.tile([1, 2], pairs)


@pytest.mark.parametrize('method', ['acat', 'stouffer'])
def test_complementary_tails_and_legacy_clipping(method):
    assert combine_pvalues([0., np.nan, 1.], method) == pytest.approx(.5)
    ps = np.array([.002, .12, .27])
    assert combine_pvalues(ps, method) + combine_pvalues(1 - ps, method) == pytest.approx(1.)
    assert combine_pvalues([0., 1.], method, symmetric_clip=False) > .5
    assert combine_pvalues([.003, 1.], symmetric_clip=False) == pytest.approx(.990, abs=.001)
    assert np.isnan(combine_pvalues([np.nan], method))
    assert combine_pvalues([.001, 1.], 'bonferroni') == .002


def test_radius_boundaries_self_safe_pooling_and_sparse_controls():
    x = [0., 0., 0., 0., 30., 30.000001, 150., 150.000001]
    ctx = SpatialContext(np.column_stack([x, np.zeros(len(x))]), np.arange(1, len(x) + 1), kmax=2)
    np.testing.assert_array_equal(ctx.NB[0].indices, [4])
    np.testing.assert_array_equal(sorted(ctx.NBann[0].indices), [5, 6])
    np.testing.assert_array_equal(ctx.degann[0], 2)
    assert ctx.NBann.multiply(ctx.NB).nnz == 0
    np.testing.assert_array_equal(ctx.idxK[:, 0], np.arange(len(x)))
    assert np.all(ctx.idxK[:, 0] != ctx.idxK[:, 1])
    with pytest.warns(UserWarning, match='zero'):
        assert ctx.technical_field(np.zeros(len(x))) is None
    F = np.arange(len(x))
    raw = np.log((F[ctx.idxK].sum(axis=1) + .5) / ctx.D[ctx.idxK].sum(axis=1))
    np.testing.assert_allclose(ctx.technical_field(F), (raw - raw.mean()) / raw.std())
    singleton = SpatialContext([[0, 0]], [1])
    np.testing.assert_array_equal(singleton.technical_field([1]), [0])
    with pytest.raises(ValueError, match='nonnegative'):
        ctx.technical_field(-np.ones(len(x)))


def test_annulus_disk_design_and_reduced_field_contract():
    rng = np.random.default_rng(510)
    xy = rng.uniform(0, 400, (180, 2))
    ctx = SpatialContext(xy, rng.lognormal(4, 1, 180))
    lab, field = rng.integers(0, 3, ctx.n), rng.normal(3, 2, ctx.n)
    for geom, graph, deg in [('disk', ctx.NBreg_full, ctx.degreg), ('annulus', ctx.NBann, ctx.degann)]:
        design = _design(ctx, lab, field, 'N3c', geom)
        raw = np.column_stack([ctx.lDc, field, field**2, field * ctx.lDc,
                               (graph @ (lab == 1)) / deg, (graph @ (lab == 2)) / deg])
        np.testing.assert_allclose(design, (raw - raw.mean(0)) / raw.std(0), atol=1e-9)
        np.testing.assert_allclose(_design(ctx, lab, None, 'N3_comp', geom), design[:, [0, 4, 5]])
    assert not np.allclose(_design(ctx, lab, field, 'N3c', 'annulus')[:, -1],
                           _design(ctx, lab, field, 'N3c', 'disk')[:, -1])
    g = conditional_null(ctx, lab, field, 9)
    assert g.fit_status == 'converged' and g.null_mode == 'N3c'
    np.testing.assert_array_equal(g.classes, [0, 1, 2])
    np.testing.assert_allclose(g.probabilities.sum(axis=1), 1.)
    r = niche_test(ctx, lab, n_null=19, n_boot=0, return_null=True)
    reduced = niche_test(ctx, lab, technical=field, null_mode='N3_comp', n_null=19, n_boot=0, return_null=True)
    assert r['null_mode'] == 'N3_comp' and r['fallback_reason'] == 'no_technical_field'
    np.testing.assert_array_equal(r['null'], reduced['null'])


def test_anatomical_strata_boundaries_precedence_and_permutation_counts():
    # Each group's center has four neighbors: exact cutoffs of 2/4 EPI and 1/4 MUSNRV.
    x = np.repeat(np.arange(3) * 300., 5) + np.tile(np.arange(5), 3)
    ctx = SpatialContext(np.column_stack((x, np.zeros_like(x))), np.ones(len(x)))
    epi, mus = np.zeros(len(x), bool), np.zeros(len(x), bool)
    epi[[1, 2, 6]] = True
    mus[[3, 7]] = True
    lab = np.tile([0, 1, 2], 5)
    for mode, expected in [('N_comp2', [1, 0, 0]), ('N_comp3', [1, 2, 0])]:
        g = conditional_null(ctx, lab, None, 7, null_mode=mode, epithelial=epi, muscle_nerve=mus)
        np.testing.assert_array_equal(g.strata[::5], expected)
        draws = [g() for _ in range(8)]
        assert any(np.any(y != lab) for y in draws)
        for group in np.unique(g.strata):
            mask = g.strata == group
            for y in draws:
                np.testing.assert_array_equal(np.bincount(y[mask], minlength=3), np.bincount(lab[mask], minlength=3))
    free = conditional_null(ctx, lab, None, 7, null_mode='N0')
    np.testing.assert_array_equal(free(), np.random.default_rng(7).permutation(lab))
    with pytest.raises(ValueError, match='muscle_nerve'):
        conditional_null(ctx, lab, None, 7, null_mode='N_comp3', epithelial=epi)
    with pytest.raises(ValueError, match='cov_geometry'):
        conditional_null(ctx, lab, None, 7, cov_geometry='circle')


def test_observed_eligibility_at_twenty_and_isolated_anchors():
    ctx, lab = paired_region(20)
    good = niche_test(ctx, lab, null_mode='N0', n_null=9)
    assert good['status'] == 'ok' and good['n_non_isolated_A'] == 20 and good['statistic'] == 2.
    for label in [1, 2]:
        too_few = lab.copy()
        too_few[np.flatnonzero(lab == label)[0]] = 0
        result = niche_test(ctx, too_few, n_null=9)
        assert result['status'] == 'insufficient_support' and np.isnan(result['p'])
    xy = ctx.xy.copy()
    xy[-2, 0] += 100.
    ctx = SpatialContext(xy, ctx.D)
    assert niche_test(ctx, lab, n_null=9)['n_non_isolated_A'] == 19
    assert np.isnan(niche_test(ctx, lab, n_null=9)['statistic'])
    assert np.isfinite(niche_test(ctx, lab, n_null=9, null_mode='N0', min_non_isolated_a=19)['statistic'])


def test_finite_two_tails_and_block_effect_interval_are_not_null_quantiles():
    ctx, lab = paired_region()
    args = dict(null_mode='N0', n_null=79, n_boot=31, return_null=True)
    r = niche_test(ctx, lab, **args)
    q, null = r['statistic'], r['null']
    assert r['p_enrichment'] == (1 + (null >= q).sum()) / 80 == 1 / 80
    assert r['p_depletion'] == 1.
    assert r['p'] == r['p_two_sided'] == 2 / 80
    assert r['effect'] == pytest.approx(np.log(2 / np.median(null)))
    # Every block has the same observed Q: conditional effect CI is a point interval,
    # unlike the variable permuted Q distribution.
    assert np.std(null) > 0 and r['effect_ci95'] == pytest.approx([r['effect'], r['effect']])
    assert r['n_boot_valid'] == 31
    parallel = niche_test(ctx, lab, n_jobs=2, **args)
    np.testing.assert_array_equal(null, parallel['null'])
    assert r['effect_ci95'] == parallel['effect_ci95']
    # Exact zero contacts: do not manufacture a finite log effect via a pseudocount.
    depleted = np.tile([1, 1, 2, 2], 20)
    d = niche_test(ctx, depleted, **args)
    assert d['p_depletion'] == 1 / 80 and d['p_enrichment'] == 1 and d['p_two_sided'] == 2 / 80
    assert d['effect'] == -np.inf and d['effect_ci95'] == (-np.inf, -np.inf)


def test_mc_ties_count_in_both_tails():
    x = np.linspace(0., 1., 40)
    ctx = SpatialContext(np.column_stack((x, x)), np.ones(len(x)))
    r = niche_test(ctx, np.tile([1, 2], 20), null_mode='N0', n_null=11)
    assert r['p'] == r['p_enrichment'] == r['p_depletion'] == 1
    assert r['effect'] == 0 and np.isnan(r['effect_ci95']).all()  # only one spatial block


def test_nonconvergence_not_reported_as_success(monkeypatch):
    original = LogisticRegression.fit
    def warn_fit(self, X, y):
        result = original(self, X, y)
        warnings.warn('iteration limit', ConvergenceWarning)
        return result
    monkeypatch.setattr(LogisticRegression, 'fit', warn_fit)
    ctx, lab = paired_region()
    r = niche_test(ctx, lab, n_null=5)
    assert r['fit_status'] == 'convergence_warning' and r['status'] == 'nonconverged'
    assert np.isnan(r['p']) and r['n_null_valid'] == 0


def test_whole_slide_does_not_mask_discordance_or_count_skipped_windows():
    ctx, lab = paired_region(80)
    lab[::2][:20] = 0  # window 0: ineligible
    lab[40:80] = 3 - lab[40:80]  # window 1: positive, reversed labels
    lab[80:] = np.tile([1, 1, 2, 2], 20)  # windows 2,3: complete depletion
    args = dict(cap=40, n_null=39, null_mode='N0', n_boot=9, collapse=False)
    r = wholeslide_niche(ctx.xy, ctx.D, None, lab, **args)
    assert (r['n_windows'], r['n_tested_windows'], r['n_effect_windows'], r['n_pos_windows']) == (4, 3, 3, 1)
    assert not r['direction_consistent'] and r['median_window_effect'] == -np.inf
    assert r['median_window_effect_ci95'] == (-np.inf, -np.inf)
    assert r['p'] == combine_pvalues([w['p_two_sided'] for w in r['windows']], n_null=39)
    par = wholeslide_niche(ctx.xy, ctx.D, None, lab, n_jobs=2, mc_n_jobs=2, **args)
    for key in ('p', 'p_enrichment', 'median_window_effect', 'median_window_effect_ci95', 'direction_consistent'):
        assert r[key] == par[key]
    with pytest.raises(ValueError, match='cap'):
        wholeslide_niche(ctx.xy, ctx.D, None, lab, cap=0)
