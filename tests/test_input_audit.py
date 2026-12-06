"""Raw-count reader and fixed-slide audit regressions (no external data)."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spcond.audit import audit_slide
from spcond.context import SpatialContext
from spcond.controls import pseudotype_control
from spcond.io import from_anndata, read_cosmx, read_merfish, read_xenium, rule_rx


def target(kind, name, source, coverage=0):
    return dict(type=dict(descriptor=kind, data=dict(name=name)), source=dict(category=source),
                info=dict(gene_coverage=coverage))


def test_real_xenium_schema_count_composition_and_filter(tmp_path):
    h5py = pytest.importorskip('h5py')
    # QC cells in matrix order z,a, not CSV order. The excluded third cell
    # must never dominate the count-composition denominator or pass depth QC.
    names = ['Gene', 'AddonGene', 'NegControlProbe_1', 'UnassignedCodeword_8', 'NegControlCodeword_9',
             'DeprecatedCodeword_0034', 'DeprecatedCodeword_16', 'Intergenic_Region_1']
    types = ['Gene Expression']*2 + ['Negative Control Probe', 'Unassigned Codeword', 'Negative Control Codeword',
                                     'Deprecated Codeword', 'Deprecated Codeword', 'Genomic Control']
    panel = dict(payload=dict(panel=dict(type=dict(descriptor='add_on')), targets=[
        target('gene', 'Gene', 'base', 1), target('gene', 'AddonGene', 'current', 3),
        target('negative_control', names[2], 'base', 1), target('deprecated_codeword', 'DeprecatedCodeword_34', 'base', 2),
        target('deprecated_codeword', names[6], 'current', 1), target('genomic_control', names[7], 'base', 1)]))
    (tmp_path/'gene_panel.json').write_text(json.dumps(panel))
    X = sparse.csc_matrix(np.array([[18, 2, 1, 1, 0, 4, 9, 0], [17, 4, 2, 2, 1, 0, 2, 1],
                                    [0, 1, 99, 0, 0, 0, 0, 0]]).T)
    with h5py.File(tmp_path/'cell_feature_matrix.h5', 'w') as f:
        m = f.create_group('matrix'); g = m.create_group('features')
        for key in ('shape', 'data', 'indices', 'indptr'):
            m.create_dataset(key, data=getattr(X, key))
        m.create_dataset('barcodes', data=np.array([b'z', b'a', b'discard']))
        g.create_dataset('name', data=np.array(names, dtype='S')); g.create_dataset('feature_type', data=np.array(types, dtype='S'))
    pd.DataFrame({'cell_id': ['a', 'discard', 'z'], 'x_centroid': [10., 5., 0.], 'y_centroid': [0., 0., 1.]}).to_csv(
        tmp_path/'cells.csv.gz', index=False)
    with pytest.warns(UserWarning, match='Rule R-x excluded'):
        data = read_xenium(tmp_path)
    np.testing.assert_array_equal(data['barcodes'], ['z', 'a'])
    np.testing.assert_array_equal(data['depth'], [20, 21]); np.testing.assert_array_equal(data['neg'], [6, 6])
    np.testing.assert_array_equal(data['xy'], [[0, 1], [10, 0]])
    r = data['rule_rx']; assert r['metadata_verified'] and r['dropped_features'] == [names[6]]
    assert r['gene_coverage'][5] == 2
    assert r['excluded_addon_counts'] == 11 and r['excluded_addon_fraction'] == pytest.approx(11/23)
    dep = r['composition']['deprecated_codeword']
    assert dep['counts'] == 15 and dep['retained_fraction'] == pytest.approx(4/12)
    assert r['composition']['targetless_negative']['counts'] == 3
    assert r['composition']['negative_control_codeword']['counts'] == 1
    assert sparse.isspmatrix_csr(data['genes']) and data['neg_matrix'].shape == (2, 5)


def test_predesigned_current_does_not_mean_addon_and_unmapped_is_unverified():
    panel = dict(payload=dict(panel=dict(type=dict(descriptor='predesigned')),
                              targets=[target('deprecated_codeword', 'DeprecatedCodeword_34', 'current', 1)]))
    args = [['DeprecatedCodeword_0034', 'Blank_3'], ['Deprecated Codeword', 'Blank Codeword']]
    r = rule_rx(*args, panel=panel)
    assert r['control_mask'].all() and not r['add_on'].any() and r['metadata_verified']
    assert not rule_rx(['unrelated'], ['Negative Control Probe'], panel=panel)['metadata_verified']
    assert not rule_rx(*args)['metadata_verified']


def test_anndata_uses_selected_raw_layer_and_excludes_unknown():
    a = SimpleNamespace(var_names=['TP53', 'NegControlProbe_1', 'module'], obs_names=['a', 'b', 'c'],
                        var=pd.DataFrame({'feature_types': ['Gene Expression', 'Negative Control Probe', 'Protein']}),
                        X=np.full((3, 3), 0.125), layers={'raw_counts': sparse.csr_matrix([[21, 2, 50], [10, 30, 50], [30, 2, 2]])},
                        obsm={'xy': np.array([[1, 2], [2, 3], [3, np.nan]])})
    with pytest.warns(UserWarning, match='unverified metadata'):
        out = from_anndata(a, spatial_key='xy', coordinate_scale=2., layer='raw_counts')
    np.testing.assert_array_equal(out['xy'], [[2, 4]]); np.testing.assert_array_equal(out['neg'], [2])
    assert out['rule_rx']['composition']['unknown']['counts'] == 50
    with pytest.raises(ValueError, match='raw integer counts'):
        from_anndata(a, spatial_key='xy')


def test_merfish_aligns_string_ids_and_excludes_blank_from_depth(tmp_path):
    pd.DataFrame({'id': ['002', '003', '001'], 'A': [24, 1, 28], 'Blank-1': [2, 99, 1]}).to_csv(tmp_path/'cell_by_gene.csv', index=False)
    pd.DataFrame({'id': ['001', '002', '003'], 'center_x': [3, 2, 1], 'center_y': [0, 1, 2]}).to_csv(tmp_path/'cell_metadata.csv', index=False)
    with pytest.warns(UserWarning, match='unverified metadata'):
        d = read_merfish(tmp_path, coordinate_scale=0.5)
    np.testing.assert_array_equal(d['barcodes'], ['002', '001'])
    np.testing.assert_array_equal(d['xy'], [[1., .5], [1.5, 0.]])
    np.testing.assert_array_equal(d['depth'], [24, 28]); np.testing.assert_array_equal(d['neg'], [2, 1])
    assert not d['rule_rx']['metadata_verified']


def test_cosmx_filters_nonfinite_centroids_and_excludes_negprb(tmp_path):
    pd.DataFrame({'fov': [1, 1, 1], 'cell_ID': [1, 0, 2], 'ACTB': [20, 40, 21], 'NegPrb1': [4, 3, 2]}).to_csv(
        tmp_path/'a_exprMat_file.csv', index=False)
    pd.DataFrame({'fov': [1, 1], 'cell_ID': [1, 2], 'CenterX_global_px': [5., 8.], 'CenterY_global_px': [4., np.inf]}).to_csv(
        tmp_path/'a_metadata_file.csv', index=False)
    d = read_cosmx(tmp_path, pixel_um=0.5, warn=False)
    np.testing.assert_array_equal(d['cell'], ['1_1']); np.testing.assert_array_equal(d['xy'], [[2.5, 2.]])
    np.testing.assert_array_equal(d['neg'], [4])


def test_sparse_zero_quota_is_not_a_quiet_negative():
    rng = np.random.default_rng(2); n = 320
    ctx = SpatialContext(rng.uniform(0, 180, (n, 2)), np.full(n, 50))
    x = np.zeros((n, 6), int); x[:4, :] = 1
    r = pseudotype_control(ctx, x)
    assert r['supported_splits'] == 0 and r['n_splits'] == 40 and r['required_splits'] == 36
    assert r['n_zero_fill_required'] == 40 and not r['zero_tie_broken'] and not r['passed']
    assert r['n_valid_conditional'] == 0 and np.isnan(r['rate_conditional'])
    replay = pseudotype_control(ctx, x, zero_fill=True, n_splits=1, n_null=9)
    assert replay['zero_tie_broken'] and replay['supported_splits'] == 0 and not replay['passed']
    assert all(row['zero_tie_broken'] for row in replay['table'])


def test_integrated_quick_calibration_runs_on_counts_and_rejects_uninformative_precision():
    rng = np.random.default_rng(27); n = 1200
    xy = rng.uniform(0, 490, (n, 2)); genes = sparse.csr_matrix(rng.poisson(1.8, (n, 24)))
    depth = np.asarray(genes.sum(1)).ravel(); field = np.sin(xy[:, :1]/65.)
    controls = sparse.csr_matrix(rng.poisson(np.exp(field)*0.7, (n, 9)))
    slide = dict(xy=xy, genes=genes, depth=depth, neg_matrix=controls)
    kwargs = dict(n_splits=2, n_null=49, calibration=True, n_calibration=3,
                  measure_kwargs={'n_boot': 4, 'n_split': 1, 'k_clusters': 2}, seed=7)
    a = audit_slide(slide, **kwargs); b = audit_slide(slide, n_jobs=2, **kwargs)
    assert not a['gates']['metadata'] and a['status'] == 'descriptive_only'
    assert a['pseudotype']['supported_splits'] == 2 and a['pseudotype']['n_valid_conditional'] == 2
    assert a['pseudotype']['ci95_conditional'] == b['pseudotype']['ci95_conditional']
    for r, s in zip(a['pseudotype']['table'], b['pseudotype']['table']):
        assert (r['p'], r['effect_ci95']) == (s['p'], s['effect_ci95'])
        assert r['n_null_valid'] == 49 and r['p'] == r['p_two_sided']
    assert a['calibration'] == b['calibration']
    q = a['calibration']; assert q['n_valid'] == 3 and q['n_resolved'] == 3
    assert q['rate'] == sum(p < .05 for p in q['p_values'])/3
    assert all(2/50 <= p <= 1 for p in q['p_values'])
    assert q['c'] == .5 and q['ci95'][1] > .1 and not a['gates']['calibration']
    assert np.isfinite(q['observed_moran']) and q['tau_F'] > 0
    assert 'beta_probe_ci' in a['coupling'] and 'fieller' in a['coupling']['inert']


def test_no_probe_data_never_passes_even_with_tiny_draw_budget():
    d = dict(xy=np.arange(30.).reshape(15, 2), depth=np.full(15, 20))
    out = audit_slide(d, n_null=3, calibration=True, n_calibration=1)
    assert out['status'] == 'no_controls' and not out['gates']['density']
    assert out['pseudotype']['status'] == out['coupling']['status'] == out['calibration']['status'] == 'not_evaluable'
    d['neg'] = np.arange(15)
    out = audit_slide(d, n_null=3)
    assert out['status'] == 'descriptive_only' and not out['gates']['support'] and out['gates']['calibration'] is None


def test_quiet_but_underresolved_diagnostic_cannot_pass():
    rng = np.random.default_rng(9)
    ctx = SpatialContext(rng.uniform(0, 290, (600, 2)), rng.integers(25, 60, 600))
    counts = rng.poisson(2, (600, 9))
    out = pseudotype_control(ctx, counts, n_splits=2, n_null=9)
    assert out["support_passed"] and out["n_valid_conditional"] == 2
    assert out["rate_conditional"] == 0 and out["n_resolved_conditional"] == 0 and not out["passed"]
