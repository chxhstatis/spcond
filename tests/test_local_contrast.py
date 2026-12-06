"""Hand-computed overlap and independent patient-scale reference distributions."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from spcond.local_contrast import aggregate_patients, local_contrast, summarize_patients


def _footprint():
    coords, labels = [], []

    def add(x, y, group):
        coords.append((x, y))
        labels.append(group)

    # Two primary tiles, each with P and I clusters >150 µm apart. All annular
    # target fractions are zero. Tile 1 P fractions = [1/3,1/4,1/4]: the
    # background cell at x=43 lies exactly 30 µm from the middle P anchor.
    for j in range(3):
        add(12+j, 12, 'P')
        add(135+j, 140, 'I')
    add(12, 14, 'B')
    add(43, 12, '.')
    add(12, -60, '.')
    add(140, 70, '.')
    # Tile 2 has 4 P (all 0), 6 I (all 1/6) and a different overlap weight.
    for j in range(4):
        add(462+j, 12, 'P')
    for j in range(6):
        add(585+j, 140, 'I')
    add(585, 139, 'B')
    add(462, -60, '.')
    add(585, 70, '.')
    # This P has a target within 30 but no outer neighbors: not in medians or
    # eligible anchor totals. This I lacks an inner neighbor (150 only).
    add(1000, 15, 'P')
    add(1001, 15, 'B')
    add(1500, 15, 'I')
    add(1650, 15, '.')
    return np.array(coords, float), np.array(labels)


def _analyze(xy, labels, depth=None, **kwargs):
    return local_contrast(xy, np.ones(len(xy)) if depth is None else depth,
                          labels == 'P', labels == 'I', labels == 'B', origin=(0., 0.),
                          **kwargs).set_index('analysis')


def test_full_footprint_weighted_estimand_variance_and_all_origins():
    xy, labels = _footprint()
    res = _analyze(xy, labels)
    r = res.loc['primary']
    assert (r.shared_strata, r.perivascular_retained, r.inflammatory_retained) == (2, 7, 9)
    assert (r.paired_anchors, r.perivascular_total, r.inflammatory_total, r.n_assigned) == (7, 7, 9, 18)
    w = np.array([1.5, 2.4])
    mp = 100*np.array([1/3, 1/4, 1/4])
    expected_p = np.average([mp.mean(), 0], weights=w)
    expected_i = np.average([0, 100/6], weights=w)
    assert r.perivascular_pct == pytest.approx(expected_p)
    assert r.inflammatory_pct == pytest.approx(expected_i)
    assert r.delta_pp == pytest.approx(expected_p-expected_i)
    assert r.variance_pp2 == pytest.approx((w[0]/w.sum())**2 * mp.var(ddof=1)/3)
    assert r.overlap_weight == pytest.approx(w.sum())
    shifts = res.loc[['shift_x', 'shift_y', 'shift_xy']]
    assert (shifts.status == 'no_shared_strata').all()
    assert shifts.delta_pp.isna().all() and shifts.variance_pp2.isna().all()


def test_region_medians_are_pooled_across_eligible_anchors_and_not_tiles():
    xy, labels = _footprint()
    depth = np.ones(len(labels))
    depth[labels == 'I'] = 5
    depth[(labels == 'P') & (xy[:, 0] > 400)] = 6
    depth[xy[:, 0] > 999] = 1e6  # ineligible cells must not move the threshold
    r = _analyze(xy, labels, depth).loc['primary']
    assert r.depth_median == 5
    assert r.shared_strata == 1
    assert (r.perivascular_retained, r.inflammatory_retained) == (3, 3)
    assert r.delta_pp == pytest.approx(100*(1/3+1/4+1/4)/3)


def test_annulus_boundaries_and_zero_unmeasured_distinction():
    # Two far clusters in one square. Distinct coincident cells are neighbors;
    # B at exactly 150 is an outer neighbor, 150+epsilon is not.
    xy = np.array([(0., 0.)]*3 + [(140., 140.)]*3 + [(-150., 0.), (140., 200.),
                                                      (0., -60.)])
    labels = np.array(list('PPPIIIB..'))
    res = _analyze(xy, labels).loc['primary']
    assert res.status == 'no_shared_strata' and np.isnan(res.delta_pp)
    assert res.annulus_median == .25
    xy[6, 0] -= .001
    r = _analyze(xy, labels).loc['primary']
    assert r.status == 'estimable' and r.delta_pp == r.variance_pp2 == 0
    assert r.perivascular_retained == r.inflammatory_retained == 3
    # One observed anchor per group permits a point estimate, not a variance.
    labels[1:3] = labels[4:6] = '.'
    singleton = _analyze(xy, labels, min_per_group=1).loc['primary']
    assert singleton.delta_pp == 0 and np.isnan(singleton.variance_pp2)
    assert _analyze(xy, labels).loc['primary', 'status'] == 'no_shared_strata'
    assert _analyze(xy, np.full(len(xy), '.')).delta_pp.isna().all()


def test_patient_aggregation_retains_real_zeros_unavailable_and_equal_core_weights():
    cores = pd.DataFrame({'patient': ['a','a','a','b','c','c','d'],
                          'core': [1,2,3,1,1,2,1], 'analysis':'primary',
                          'delta_pp':[0, 8, np.nan, np.nan, 1, 2, 0],
                          'variance_pp2':[0, 4, np.nan, np.nan, 1, np.nan, 0],
                          'shared_strata':[1, 50, 0, 0, 3, 1, 1]})
    shifts = cores.assign(analysis='shift_x', delta_pp=100)
    pts = aggregate_patients(pd.concat([cores, shifts])).set_index('patient')
    assert tuple(pts.loc['a',['available_cores','evaluable_cores','delta_pp','variance_pp2','shared_strata']]) == (3,2,4,1,51)
    assert (pts.loc['b','status'], pts.loc['b','evaluable_cores']) == ('no_evaluable_core', 0)
    assert np.isnan(pts.loc['b','delta_pp']) and np.isnan(pts.loc['c','variance_pp2'])
    assert pts.loc['d','delta_pp'] == 0
    out = summarize_patients(pts.reset_index())
    assert out['n_patients'] == 3 and out['n_zero'] == 1
    assert out['DL']['status'] == out['REML']['status'] == 'insufficient_positive_variances'
    assert out['DL']['n_missing_variance'] == out['DL']['n_zero_variance'] == 1
    with pytest.raises(ValueError, match='one row per patient/core'):
        aggregate_patients(pd.concat([cores, cores]))
    with pytest.raises(ValueError, match='one row per patient'):
        summarize_patients(cores)
    assert aggregate_patients(cores.drop(columns='variance_pp2')).variance_pp2.isna().all()


def _patients(x, v=None):
    df = pd.DataFrame({'patient': np.arange(len(x)), 'delta_pp': x})
    if v is not None:
        df['variance_pp2'] = v
    return df


def test_ties_and_zeros_exact_against_all_signs_and_reversal():
    x = np.array([-4., -2., 0., 2., 2., 2., 1., 3., 4.])
    y = x[x != 0]
    weights = stats.rankdata(np.abs(y))
    signs = np.array(list(product([-1, 1], repeat=len(y))))
    rank_p = np.mean(abs(signs @ weights) >= abs(np.sign(y) @ weights))
    flip_p = np.mean(abs(signs @ abs(y)) >= abs(y.sum()))
    t = stats.ttest_1samp(x, 0.)
    r = summarize_patients(_patients(x))
    assert r['sign']['p'] == stats.binomtest(6, 8).pvalue
    assert r['signed_rank']['p'] == rank_p
    assert r['sign_flip']['p'] == flip_p
    assert r['sign_flip']['n_configurations'] == 2**8
    assert r['t']['p'] == pytest.approx(t.pvalue)
    assert r['t']['ci_low'] == pytest.approx(x.mean()-stats.t.ppf(.975,8)*stats.sem(x))
    assert r['sign']['ci_design_coverage'] >= .95
    rev = summarize_patients(_patients(-x))
    for key in ['sign', 'signed_rank', 'sign_flip', 't']:
        assert rev[key]['p'] == pytest.approx(r[key]['p'])
        assert rev[key]['effect'] == pytest.approx(-r[key]['effect'])
        assert rev[key]['ci_low'] == pytest.approx(-r[key]['ci_high'])


def test_exact_at_twenty_three_and_finite_mc_have_distinct_resolutions():
    x = np.arange(1, 24.)
    pts = _patients(x)
    r = summarize_patients(pts)
    assert r['sign_flip']['p'] == 2/2**23
    assert r['signed_rank']['p'] == r['sign']['p'] == 2/2**23
    finite = summarize_patients(pts, exact_max_n=15, n_draws=99, seed=320)['sign_flip']
    assert finite['method'] == 'monte_carlo_sign_flip'
    assert finite['p'] == (finite['n_extreme']+1)/100
    assert finite == summarize_patients(pts, exact_max_n=15, n_draws=99, seed=320)['sign_flip']
    assert r['DL']['n_missing_variance'] == 23 and np.isnan(r['REML']['effect'])


def test_exact_tail_beyond_two_bounded_tables_and_constant_fraction_variance():
    # At equal magnitudes the complete signed-mean distribution reduces to
    # Binomial(n, 1/2), including the boundary configurations.
    x = np.r_[np.ones(26), -np.ones(4)]
    r = summarize_patients(_patients(x))
    assert r['sign_flip']['p'] == pytest.approx(stats.binomtest(26, 30).pvalue)
    # Non-binary representation with many identical cell fractions must not
    # manufacture a positive variance (which could dominate an IV meta-analysis).
    xy = np.array([(0., 0.)]*18 + [(140., 140.)]*18 + [(-55., 0.), (140., 210.)])
    labels = np.array(list('P'*17+'B'+'I'*17+'B'+'..'))
    row = _analyze(xy, labels).loc['primary']
    assert row.status == 'estimable'
    assert row.delta_pp == row.variance_pp2 == 0
    # Removing *all* target annotations is not a measured local zero:
    # potential overlap may still exist while the contrast is unavailable.
    labels[labels == 'B'] = '.'
    row = _analyze(xy, labels).loc['primary']
    assert row.status == 'no_annotated_target' and row.shared_strata == 1
    assert np.isnan(row.delta_pp) and np.isnan(row.perivascular_pct) and np.isnan(row.variance_pp2)


def test_homoscedastic_random_effects_known_solution_and_missing_variance():
    x = np.array([-2., 1., 3., 6.]); v = .5
    pts = _patients(np.r_[x, -800., 999.], [v]*len(x)+[0., np.nan])
    r = summarize_patients(pts)
    expected_tau2 = x.var(ddof=1)-v
    for method in ['DL', 'REML']:
        model = r[method]
        assert model['n'] == 4 and model['effect'] == pytest.approx(x.mean())
        assert model['tau2'] == pytest.approx(expected_tau2)
        se = np.sqrt((expected_tau2+v)/len(x))
        assert model['ci_low'] == pytest.approx(x.mean()-stats.norm.ppf(.975)*se)
        assert model['p'] == pytest.approx(2*stats.norm.sf(abs(x.mean())/se))
        assert model['n_missing_variance'] == model['n_zero_variance'] == 1
    fixed = summarize_patients(_patients([1,1,1], [1,2,4]))
    for method in ['DL','REML']:
        assert fixed[method]['tau2'] == 0 and fixed[method]['se'] == pytest.approx(1/np.sqrt(1.75))


def test_all_measured_zero_versus_all_unevaluable_and_short_median_interval():
    zeros = summarize_patients(_patients([0., 0., 0.]))
    missing = summarize_patients(_patients([np.nan, np.nan]))
    for m in ['sign','signed_rank','sign_flip']:
        assert zeros[m]['p'] == 1. and zeros[m]['effect'] == 0.
        assert np.isnan(missing[m]['p']) and np.isnan(missing[m]['effect'])
    assert (zeros['sign']['ci_low'], zeros['sign']['ci_high']) == (-np.inf,np.inf)
    assert np.isnan(zeros['t']['p']) and zeros['REML']['n'] == 0
