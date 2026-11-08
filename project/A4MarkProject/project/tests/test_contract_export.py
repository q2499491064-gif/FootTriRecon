"""The file contract exporter (measurement/contract_export.py): strict JSON, required fields, ground convention, the uncertainty file, and the
round trip through the part-2 loader (skipped when shoe_cavity cannot be imported)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measurement import girth_estimate as ge  # noqa: E402
from measurement.contract_export import (CONTRACT_VERSION, STD_SOURCE_KINDS, UNCERTAINTY_VERSION, ContractExportError, b4_std, build_uncertainty,  # noqa: E402
                                         export_foot_input, ground_block, measure_for_contract, sigma_plane_of_group, to_mm)
from measurement.synthetic_foot import make_foot  # noqa: E402


@pytest.fixture(scope='module')
def foot():
    return make_foot(spacing=1.5)


def direct_entry(fl=(1.2, 0.3), fw=(1.1, 0.2), bounds_only_fw=False):
    def one(ns, sh, tau, bounds):
        return {'m_hat': None if bounds else 100.0, 'bounds_only': bounds, 'tau': tau,
                'sigma': {'shared': {'plane': 0.1, 'block_scale': 0.2, 'rss': sh}, 'nonshared': {'fx': 0.05, 'contour': ns, 'rss': ns}, 'pose': 0.4,
                          'shared_rss': sh, 'nonshared_rss': ns, 'nonshared_rss_with_pose': math.hypot(ns, 0.4),
                          'nonshared_rss_with_model': math.hypot(ns, 1.0), 'model_proxy': 1.0}}
    return {'FL': one(*fl, 2.76, False), 'FW': one(*fw, 1.11, bounds_only_fw)}


def test_measure_for_contract_fields_and_strict_json(foot):
    V, F = foot
    _, m, g = measure_for_contract(V, F, 'left')
    for k in ('spec_version', 'units', 'footedness', 'frame', 'planes', 'axis', 'qc', 'FL', 'FW', 'BG', 'IG', 'IH', 'HW'):
        assert k in m, k
    assert m['units'] == 'mm' and m['frame'] == 'world' and m['footedness'] == 'left'
    json.dumps(m, allow_nan=False)                                   # no NaN tokens anywhere
    assert len(m['axis']['origin']) == 3 and len(m['axis']['direction']) == 3 and m['axis']['direction'][2] == 0.0
    assert {'ball', 'ig_gb', '50', 'heel', 'th', 'm1_station', 'm5_station'} <= set(m['planes'])
    assert 'footedness_inferred' not in m['qc']['flags']
    assert g['convention'] == 'scene' and g['lowered_by_mm'] == 0.0


def test_station_planes_sit_at_the_gb_stations(foot):
    V, F = foot
    _, m, _ = measure_for_contract(V, F, 'left')
    ax = np.array(m['axis']['direction'][:2])
    s0 = float(np.array(m['planes']['50']['origin'][:2]) @ ax) - 0.5 * m['FL']
    for tag, u in (('m1_station', 0.725), ('m5_station', 0.635)):
        o = np.array(m['planes'][tag]['origin'][:2])
        assert abs(float(o @ ax) - (s0 + u * m['FL'])) < 1e-9
        assert np.allclose(m['planes'][tag]['normal'][:2], ax)


def test_footedness_inferred_and_flagged(foot):
    V, F = foot
    _, m, g = measure_for_contract(V, F, None)
    assert m['footedness'] == 'left' and g['footedness_inferred'] and 'footedness_inferred' in m['qc']['flags']


def test_ground_contact_lowers_the_mesh(foot):
    V, F = foot
    V_in = V + np.array([0.0, 0.0, 3.0])                              # a mesh floating 3 mm
    _, m_scene, g_scene = measure_for_contract(V_in, F, 'left', 'scene')
    V_c, m_contact, g_contact = measure_for_contract(V_in, F, 'left', 'contact')
    assert g_scene['lowered_by_mm'] == 0.0 and abs(m_scene['qc']['floor_offset'] - 3.0) < 0.1
    assert abs(g_contact['lowered_by_mm'] - m_scene['qc']['floor_offset']) < 1e-9
    assert abs(m_contact['qc']['floor_offset']) < 0.1 and abs(V_c[:, 2].min() - (V_in[:, 2].min() - g_contact['lowered_by_mm'])) < 1e-9
    assert abs(m_contact['FL'] - m_scene['FL']) < 0.05 and abs(m_contact['FW'] - m_scene['FW']) < 0.05   # FL, FW do not depend on the floor


def test_undefined_required_quantity_is_an_error(foot):
    V, F = foot
    with pytest.raises(ContractExportError):
        measure_for_contract(V * 0.1, F, 'left')                      # a 25 mm foot: measure_foot refuses the extent


def test_to_mm():
    V = np.array([[0.0, 0.0, 0.0], [0.25, 0.1, 0.05]])
    assert np.allclose(to_mm(V, 'auto'), V * 1000)
    assert np.allclose(to_mm(V * 1000, 'auto'), V * 1000)


def test_b4_std_is_the_full_sigma_not_truncated():
    d = direct_entry()                                                        # FL: nonshared 1.2, shared 0.3, pose 0.4, model 1.0; FW: 1.1, 0.2
    std, comp = b4_std(d, 'FL', 'tight')                                      # the tier "tight" has no pose: it is added once
    assert abs(std - math.sqrt(1.2 ** 2 + 0.4 ** 2 + 0.3 ** 2)) < 1e-12
    std, _ = b4_std(d, 'FL', 'pose')                                          # the tier "pose" holds it already
    assert abs(std - math.sqrt(1.2 ** 2 + 0.4 ** 2 + 0.3 ** 2)) < 1e-12
    std, comp = b4_std(d, 'FW', 'model')                                      # not cut at tau = 1.11; nonshared with the model term, plus the pose once
    assert abs(std - math.sqrt(1.1 ** 2 + 1.0 ** 2 + 0.4 ** 2 + 0.2 ** 2)) < 1e-12 and std > 1.11 and comp['fx'] == 0.05
    std, _ = b4_std(d, 'FL', 'tight', bias_mm=2.0)                            # the Foot3D mean error of B4 as a sigma term
    assert abs(std - math.sqrt(1.2 ** 2 + 0.4 ** 2 + 0.3 ** 2 + 2.0 ** 2)) < 1e-12
    base = math.sqrt(1.2 ** 2 + 0.4 ** 2 + 0.3 ** 2)
    std, comp = b4_std(d, 'FL', 'tight', fit_rms=5.0)                         # after E1: max(sqrt(RMS^2 + shared^2), sigma_B4)
    assert abs(std - math.hypot(5.0, 0.3)) < 1e-12 and 'fit_rms_with_shared' in comp
    std, _ = b4_std(d, 'FL', 'tight', fit_rms=0.5)                            # a small measured RMS does not lower the sigma below B4's
    assert abs(std - base) < 1e-12
    std, comp = b4_std(d, 'FL', 'tight', group_sd=3.0)                        # the E2 within-group SD is a lower limit
    assert std == 3.0 and comp['group_sd_floor'] == 3.0
    assert b4_std(direct_entry(bounds_only_fw=True), 'FW') is None


def test_uncertainty_components_declaration_and_table():
    measure = {q: 100.0 for q in ('FL', 'FW', 'BG', 'IG', 'IH', 'HW', 'BW', 'IG_GB', 'TH', 'BH')}
    u, unv = build_uncertainty(measure, direct_entry(), 'model')
    assert u['provenance'] == 'dev_estimate' and u['components'] == ['intrinsics'] and u['std_source']['FL'].startswith('b4')
    assert u['std']['BW'] == u['std']['FW'] and 'HPH' not in u['quantities']
    assert np.allclose(np.diag(u['corr']), 1.0) and u['corr'][0][1] == 0.5
    # BG, IG, IG_GB from the bundled Foot3D table, IH TH BH stay assumed and are listed as unvalidated; default bias mode: the table bias widens sigma, bias is 0
    assert u['std_source']['BG'].startswith('table: Foot3D 13 cases P0') and u['bias']['IG_GB'] == 0.0 and u['bias']['IG'] == 0.0
    assert abs(u['std']['IG_GB'] - math.hypot(8.93, 14.18)) < 1e-9 and 16.5 < u['std']['IG_GB'] < 16.8 and abs(u['std']['BG'] - math.hypot(8.24, 0.3)) < 1e-9
    ubias, _ = build_uncertainty(measure, direct_entry(), 'model', bias_mode='bias')
    assert ubias['bias']['IG_GB'] == -14.18 and ubias['std']['IG_GB'] == 8.93
    unone, _ = build_uncertainty(measure, direct_entry(), 'model', bias_mode='none')
    assert unone['bias']['IG_GB'] == 0.0 and unone['std']['IG_GB'] == 8.93
    assert set(unv) == {'IH', 'TH', 'BH'} and u['unvalidated'] == unv
    # FW only bounds -> the file does not claim the fx term; FW falls back to the table (an unconstrained fit has a 4 mm error, not the assumed 1.5)
    u2, _ = build_uncertainty(measure, direct_entry(bounds_only_fw=True), 'model')
    assert 'components' not in u2 and u2['std_source']['FW'].startswith('table') and u2['std']['FW'] > 4.0
    # the fit was not constrained -> no B4 sigma
    u3, _ = build_uncertainty(measure, direct_entry(), 'model', fit_flags=['mvp_constraint_unmet:FL'])
    assert 'components' not in u3 and u3['std_source']['FL'].startswith('table')
    u4, _ = build_uncertainty(measure, direct_entry(), 'model', fit_flags=['mvp_b4_mask_anomaly'])
    assert 'components' not in u4
    # a given table; without a table everything but B4 is assumed and unvalidated
    u5, _ = build_uncertainty(measure, None, table={'std': {'BG': 6.0}, 'bias': {'BG': -1.0}, 'source': 'dev'})
    assert abs(u5['std']['BG'] - math.hypot(6.0, 1.0)) < 1e-9 and u5['bias']['BG'] == 0.0 and 'components' not in u5
    u5b, _ = build_uncertainty(measure, None, table={'std': {'BG': 6.0}, 'bias': {'BG': -1.0}, 'source': 'dev'}, bias_mode='bias')
    assert u5b['std']['BG'] == 6.0 and u5b['bias']['BG'] == -1.0
    u6, unv6 = build_uncertainty(measure, None, table=None)
    assert u6['std']['BG'] == 2.5 and 'BG' in unv6
    # the B4 bias of Foot3D: as a sigma term (default) or in bias
    err = {'FL': {'bias_mm': 2.7}, 'FW': {'bias_mm': 1.4}}
    us, _ = build_uncertainty(measure, direct_entry(), 'tight', foot3d_b4_error=err, bias_mode='sigma')
    assert abs(us['std']['FL'] - math.sqrt(1.2 ** 2 + 0.4 ** 2 + 0.3 ** 2 + 2.7 ** 2)) < 1e-9 and us['bias']['FL'] == 0.0
    ub, _ = build_uncertainty(measure, direct_entry(), 'tight', foot3d_b4_error=err, bias_mode='bias')
    assert abs(ub['std']['FL'] - math.sqrt(1.2 ** 2 + 0.4 ** 2 + 0.3 ** 2)) < 1e-9 and ub['bias']['FL'] == 2.7


def test_ground_block():
    formal = {'err_z_by_height': {'0.0': {'rms': 0.02}, '40.0': {'rms': 0.05}, '100.0': {'rms': 0.09}}}
    assert abs(sigma_plane_of_group(formal) - 0.09) < 1e-12
    g = ground_block(formal, 'g')
    assert g['value'] == 0.4 and g['coefficients']['BG'] == 2.0 and 'sigma_plane = 0.090' in g['source']
    assert ground_block(None, None, 1.3)['value'] == 1.3


def test_export_writes_the_three_files_and_loads(tmp_path, foot):
    V, F = foot
    info = export_foot_input(tmp_path, V, F, 'left', direct=direct_entry(), formal_entry={'err_z_by_height': {'0.0': {'rms': 0.03}}}, group='g')
    for f in ('foot_mm.obj', 'foot_measure.json', 'foot_uncertainty.json', 'export_info.json'):
        assert (tmp_path / f).exists()
    for f in ('foot_measure.json', 'foot_uncertainty.json', 'export_info.json'):
        json.loads((tmp_path / f).read_text(), parse_constant=lambda c: pytest.fail(f'{f}: non-standard token {c}'))
    assert info['components'] == ['intrinsics']
    flags = json.loads((tmp_path / 'foot_measure.json').read_text())['qc']['flags']
    assert any(f.startswith('assumed_sigma_unvalidated:') for f in flags)
    root = Path(__file__).resolve().parents[3] / 'shoe_cavity' / 'src'
    sys.path.insert(0, str(root))
    try:
        from shoe_cavity.contract import load_foot_input
    except Exception as e:                                                # noqa: BLE001
        pytest.skip(f'shoe_cavity not importable: {e}')
    fi = load_foot_input(tmp_path, mode='development', on_block='return')
    assert not fi.blocked and fi.footedness == 'left'
    m = json.loads((tmp_path / 'foot_measure.json').read_text())
    assert abs(fi.measure['FL'] - m['FL']) < 1e-9 and abs(fi.measure['FW'] - m['FW']) < 1e-9
    assert fi.uncertainty.provenance == 'dev_estimate' and fi.uncertainty.sigma_ground >= 0.4


# ------------------------------------------------------------------------------------------------------------------------------------- v1.1: std_source_kind and girth_estimates

GIRTH_TABLE = {'provenance': 'dev_estimate', 'b_mv_mm': {'BG': 0.1, 'IG_GB': 2.7}, 'b_mv_sign': {'BG': 0.0, 'IG_GB': 1.0},
               'corr': {'BG,IG_GB': 0.4, 'BG,FL': 0.3, 'BG,FW': -0.25, 'IG_GB,FL': -0.1, 'IG_GB,FW': -0.2}, 'corr_note': 'test table'}
GIRTH_REG = {'BG': dict(a=5.0, b=2.0, c=1.0, sigma_reg=6.0), 'IG_GB': dict(a=9.0, b=1.7, c=1.3, sigma_reg=7.0)}
GIRTH_CASE = {'BG': dict(G_hat=265.0, W=105.0, H=50.0, ewz=1.0, Hp=50.0, cls='steep', height_flags=[]),
              'IG_GB': dict(G_hat=261.0, W=85.0, H=70.0, ewz=0.87, Hp=80.5, cls='regular', height_flags=[])}
MEASURE_ALL = {q: 100.0 for q in ('FL', 'FW', 'BG', 'IG', 'IH', 'HW', 'BW', 'IG_GB', 'TH', 'BH')}


def test_versions_and_std_source_kind_without_girth_estimates():
    u, _ = build_uncertainty(MEASURE_ALL, direct_entry(), 'model')
    assert u['version'] == UNCERTAINTY_VERSION == 'uncertainty-v1.1' and CONTRACT_VERSION == 'foot-input-v1.1'
    k = u['std_source_kind']
    assert set(k) == set(u['quantities']) and set(k.values()) <= set(STD_SOURCE_KINDS)
    assert k['FL'] == k['FW'] == k['BW'] == 'b4'                                  # BW follows FW
    assert k['BG'] == k['IG'] == k['IG_GB'] == 'table' and k['IH'] == k['TH'] == k['BH'] == 'assumed'
    for q, kind in k.items():                                                     # the free text agrees with the enumeration
        assert (kind == 'b4') == u['std_source'][q].startswith('b4') or q == 'BW'
    u2, _ = build_uncertainty(MEASURE_ALL, None, table=None)
    assert set(u2['std_source_kind'].values()) == {'assumed'}


def test_girth_estimates_replace_bg_and_ig_gb_in_the_uncertainty_file():
    block = ge.build_block(GIRTH_CASE, GIRTH_REG, GIRTH_TABLE)
    u, unv = build_uncertainty(MEASURE_ALL, direct_entry(), 'model', girth=block)
    assert abs(u['std']['BG'] - math.hypot(6.0, 0.1)) < 1e-12 and abs(u['std']['IG_GB'] - math.hypot(7.0, 2.7)) < 1e-12
    assert u['bias']['BG'] == 0.0 and u['bias']['IG_GB'] == 0.0
    assert u['std_source_kind']['BG'] == u['std_source_kind']['IG_GB'] == 'regression' and u['std_source_kind']['IG'] == 'table'
    assert u['std_source']['BG'].startswith('regression') and not u['std_source']['IG_GB'].startswith('b4')      # the loader adds the fx term to these
    assert 'BG' not in unv and 'IG_GB' not in unv
    q = u['quantities']
    C = np.array(u['corr'])
    i = {n: q.index(n) for n in q}
    given = {('BG', 'IG_GB'): 0.4, ('BG', 'FL'): 0.3, ('BG', 'FW'): -0.25, ('IG_GB', 'FL'): -0.1, ('IG_GB', 'FW'): -0.2}
    for (a, b), r in given.items():                                                # the entries of the block are in the matrix, both triangles
        assert abs(C[i[a], i[b]] - r) < 1e-6 and abs(C[i[b], i[a]] - r) < 1e-6, (a, b)
    assert float(np.linalg.eigvalsh(C).min()) > -1e-9 and np.allclose(np.diag(C), 1.0)       # a correlation matrix; the other pairs may have moved to keep it one
    assert u['corr_note'].startswith('test table') and 'regression centre' in u['notes']
    json.dumps(u, allow_nan=False)
    # bias mode 'bias': the IG_GB bias is carried in `bias`, the std is sigma_reg
    ub, _ = build_uncertainty(MEASURE_ALL, direct_entry(), 'model', girth=ge.build_block(GIRTH_CASE, GIRTH_REG, GIRTH_TABLE, bias_mode='bias'))
    assert ub['bias']['IG_GB'] == 2.7 and ub['std']['IG_GB'] == 7.0
    # only BG has an estimate: IG_GB stays on the table
    only = ge.build_block(dict(GIRTH_CASE, IG_GB=dict(G_hat=None)), GIRTH_REG, GIRTH_TABLE)
    u1, _ = build_uncertainty(MEASURE_ALL, direct_entry(), 'model', girth=only)
    assert u1['std_source_kind']['BG'] == 'regression' and u1['std_source_kind']['IG_GB'] == 'table'


def test_export_writes_girth_estimates_and_versions(tmp_path, foot):
    V, F = foot
    _, m0, _ = measure_for_contract(V, F, 'left')
    shifted = {tag: dict(origin=[m0['planes'][tag]['origin'][0] + 2.0, m0['planes'][tag]['origin'][1], 0.0], normal=m0['planes'][tag]['normal']) for tag in ('ball', 'ig_gb')}
    block = ge.build_block(GIRTH_CASE, GIRTH_REG, GIRTH_TABLE, planes=shifted)
    info = export_foot_input(tmp_path, V, F, 'left', direct=direct_entry(), formal_entry={'err_z_by_height': {'0.0': {'rms': 0.03}}}, group='g', girth_estimates=block)
    m = json.loads((tmp_path / 'foot_measure.json').read_text())
    u = json.loads((tmp_path / 'foot_uncertainty.json').read_text())
    assert m['contract_version'] == 'foot-input-v1.1' and u['version'] == 'uncertainty-v1.1'
    g = m['girth_estimates']
    assert g['BG']['value'] == 265.0 and g['IG_GB']['value'] == 261.0 and g['includes_intrinsics'] is False and g['BG']['source'] == 'b4_regression'
    assert m['BG'] != 265.0 and m['IG_GB'] != 261.0                               # the top-level values are still the ones measured on the mesh
    assert u['std']['BG'] == g['BG']['std'] and u['std']['IG_GB'] == g['IG_GB']['std'] and u['std_source_kind']['BG'] == 'regression'
    assert set(g['planes']) == {'ball', 'ig_gb'}
    pc = info['girth_estimates']['plane_check']
    assert set(pc) == {'ball', 'ig_gb'} and all(v['normal_angle_deg'] < 1e-6 for v in pc.values()) and pc['ball']['origin_to_mesh_plane_mm'] > 0.5
    assert info['std_source_kind'] == u['std_source_kind'] and info['contract_version'] == 'foot-input-v1.1'
    assert block['planes']['ball']['origin'][2] == 0.0 and 'plane_check' not in block                # the caller's block is not touched
    root = Path(__file__).resolve().parents[3] / 'shoe_cavity' / 'src'
    sys.path.insert(0, str(root))
    try:
        from shoe_cavity.contract import load_foot_input
    except Exception as e:                                                # noqa: BLE001
        pytest.skip(f'shoe_cavity not importable: {e}')
    fi = load_foot_input(tmp_path, mode='development', on_block='return')                  # a loader that does not know v1.1 reads the file (the new fields are additions)
    assert not fi.blocked and fi.uncertainty.std[fi.uncertainty.index('BG')] > 0


def test_export_without_girth_estimates_has_no_block_and_the_new_versions(tmp_path, foot):
    V, F = foot
    export_foot_input(tmp_path, V, F, 'left', direct=direct_entry())
    m = json.loads((tmp_path / 'foot_measure.json').read_text())
    u = json.loads((tmp_path / 'foot_uncertainty.json').read_text())
    assert 'girth_estimates' not in m and m['contract_version'] == 'foot-input-v1.1' and u['version'] == 'uncertainty-v1.1'
    assert u['std_source_kind']['BG'] == 'table'
    assert json.loads((tmp_path / 'export_info.json').read_text())['girth_estimates'] is None


def test_the_planes_of_the_block_are_lowered_with_the_mesh(tmp_path, foot):
    V, F = foot
    V_in = V + np.array([0.0, 0.0, 3.0])
    pl = {'ball': dict(origin=[10.0, 20.0, 5.0], normal=[0.0, 1.0, 0.0])}
    block = ge.build_block(GIRTH_CASE, GIRTH_REG, GIRTH_TABLE, planes=pl)
    info = export_foot_input(tmp_path, V_in, F, 'left', ground='contact', girth_estimates=block)
    lowered = info['ground']['lowered_by_mm']
    m = json.loads((tmp_path / 'foot_measure.json').read_text())
    assert lowered > 2.5 and abs(m['girth_estimates']['planes']['ball']['origin'][2] - (5.0 - lowered)) < 1e-9


def test_the_flags_of_a_b4_group_are_carried_behind_the_prefix():
    f = ge.b4_qc_flags
    assert f(None) == [] and f({}) == [] and f({'flags': []}) == []
    assert f({'flags': ['uncalibrated', 'sam_low_score:medial', 'hw_regression_estimate'], 'mask_anomaly': False, 'b4_axis_reversed': False}) == ['b4:hw_regression_estimate', 'b4:sam_low_score:medial', 'b4:uncalibrated']
    assert f({'flags': ['uncalibrated'], 'b4_axis_reversed': True}) == ['b4:b4_axis_reversed', 'b4:uncalibrated']                    # the record says so, the list does not
    assert f({'flags': ['mask_anomaly', 'axis_unstable'], 'mask_anomaly': True}) == ['b4:axis_unstable', 'b4:mask_anomaly']          # not twice
    assert ge.B4_FLAG_PREFIX == 'b4:'


def test_command_line_writes_the_girth_estimates(tmp_path, foot, monkeypatch):
    import importlib.util
    from measurement.contract_export import write_obj
    V, F = foot
    write_obj(tmp_path / 'fit.obj', V, F)
    targets = {'schema': 'mvp_girth_targets/1', 'regression': GIRTH_REG, 'cases': {'foot3d/0035': {'planes': GIRTH_CASE}, 'foot3d/0042': {'planes': {'BG': {'G_hat': None}, 'IG_GB': {'G_hat': None}}},
                                                                                'c5/p/leftfoot/leftfoot1': {'planes': GIRTH_CASE, 'b4_planes': {'ig_gb': dict(origin=[1.0, 2.0, 0.0], normal=[0.0, 0.6, 0.8])}},
                                                                                'c5/p/leftfoot/leftfoot2': {'planes': GIRTH_CASE, 'b4_qc': {'flags': ['axis_unstable', 'heel_underconstrained', 'fw_underconstrained', 'uncalibrated']}},
                                                                                'foot3d/0045': {'planes': GIRTH_CASE, 'b4_qc': {'flags': ['toe_radius_at_bound', 'toe_underconstrained', 'uncalibrated']}},
                                                                                'c5/p/leftfoot/leftfoot3': {'planes': GIRTH_CASE, 'b4_qc': {'flags': ['uncalibrated', 'hw_regression_estimate', 'hw_direct_leg_bias', 'sam_low_score:medial', 'edge_contact_endpoint:FL', 'view_pose_uncertain:lateral'],
                                                                                                                                         'mask_anomaly': False, 'b4_axis_reversed': False}},
                                                                                'c5/p/leftfoot/leftfoot4': {'planes': {'BG': {'G_hat': None, 'dropped': 'b4_axis_reversed'}, 'IG_GB': {'G_hat': None, 'dropped': 'b4_axis_reversed'}},
                                                                                                            'b4_qc': {'flags': ['uncalibrated', 'toe_radius_at_bound'], 'mask_anomaly': False, 'b4_axis_reversed': True}}}}
    (tmp_path / 'targets.json').write_text(json.dumps(targets))
    (tmp_path / 'table.json').write_text(json.dumps(GIRTH_TABLE))
    (tmp_path / 'planes.json').write_text(json.dumps({'ball': dict(origin=[0.0, 0.0, 0.0], normal=[1.0, 0.0, 0.0])}))
    spec = importlib.util.spec_from_file_location('export_foot_input_cli', Path(__file__).resolve().parents[1] / 'scripts' / 'export_foot_input.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def run(*extra, out='out'):
        monkeypatch.setattr(sys, 'argv', ['export_foot_input.py', '--mesh', str(tmp_path / 'fit.obj'), '--out', str(tmp_path / out), '--footedness', 'left', *extra])
        cli.main()
        return tmp_path / out

    out = run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'foot3d/0035', '--girth-table', str(tmp_path / 'table.json'), '--girth-planes', str(tmp_path / 'planes.json'))
    m = json.loads((out / 'foot_measure.json').read_text())
    u = json.loads((out / 'foot_uncertainty.json').read_text())
    assert m['girth_estimates']['BG']['value'] == 265.0 and set(m['girth_estimates']['planes']) == {'ball'} and u['std_source_kind']['IG_GB'] == 'regression'
    assert abs(u['std']['IG_GB'] - math.hypot(7.0, 2.7)) < 1e-12
    out2 = run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'foot3d/0035', '--girth-table', str(tmp_path / 'table.json'), '--bias-mode', 'bias', out='out2')
    u2 = json.loads((out2 / 'foot_uncertainty.json').read_text())
    assert u2['bias']['IG_GB'] == 2.7 and u2['std']['IG_GB'] == 7.0
    out6 = run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'c5/p/leftfoot/leftfoot1', '--girth-table', str(tmp_path / 'table.json'), out='out6')                # a photo group: its own planes
    assert set(json.loads((out6 / 'foot_measure.json').read_text())['girth_estimates']['planes']) == {'ig_gb'}
    out7 = run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'c5/p/leftfoot/leftfoot2', '--girth-table', str(tmp_path / 'table.json'), out='out7')       # B4 FL / FW are bounds only: no block
    assert 'girth_estimates' not in json.loads((out7 / 'foot_measure.json').read_text())
    skipped = json.loads((out7 / 'export_info.json').read_text())['girth_estimates_skipped']
    assert skipped['reason'] == 'b4_planes_unreliable' and skipped['flags'] == ['axis_unstable', 'heel_underconstrained', 'fw_underconstrained'] and skipped['case'] == 'c5/p/leftfoot/leftfoot2'
    out8 = run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'foot3d/0045', '--girth-table', str(tmp_path / 'table.json'), out='out8')              # FL only an interval, the axis is stable: no block either
    assert 'girth_estimates' not in json.loads((out8 / 'foot_measure.json').read_text())
    assert json.loads((out8 / 'export_info.json').read_text())['girth_estimates_skipped']['flags'] == ['toe_underconstrained']
    assert json.loads((out6 / 'export_info.json').read_text()).get('girth_estimates_skipped') is None
    # the group-level flags of B4 go into qc.flags behind `b4:`, with a block, without one (planes unreliable, group dropped), and not at all where the case has none
    out9 = run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'c5/p/leftfoot/leftfoot3', '--girth-table', str(tmp_path / 'table.json'), out='out9')
    m9 = json.loads((out9 / 'foot_measure.json').read_text())
    b4 = sorted(f for f in m9['qc']['flags'] if f.startswith('b4:'))
    assert 'girth_estimates' in m9 and b4 == sorted('b4:' + f for f in ['uncalibrated', 'hw_regression_estimate', 'hw_direct_leg_bias', 'sam_low_score:medial', 'edge_contact_endpoint:FL', 'view_pose_uncertain:lateral'])
    assert json.loads((out9 / 'export_info.json').read_text())['b4_flags'] == b4 and set(b4) <= set(m9['qc']['flags']) and m9['qc']['flags'] == sorted(m9['qc']['flags'])
    assert json.loads((out9 / 'foot_uncertainty.json').read_text())['std'] == json.loads((out6 / 'foot_uncertainty.json').read_text())['std']                      # the flags change no sigma
    m7 = json.loads((out7 / 'foot_measure.json').read_text())
    assert sorted(f for f in m7['qc']['flags'] if f.startswith('b4:')) == ['b4:axis_unstable', 'b4:fw_underconstrained', 'b4:heel_underconstrained', 'b4:uncalibrated']          # no block, flags still carried
    out10 = run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'c5/p/leftfoot/leftfoot4', out='out10')
    m10 = json.loads((out10 / 'foot_measure.json').read_text())
    assert 'girth_estimates' not in m10 and sorted(f for f in m10['qc']['flags'] if f.startswith('b4:')) == ['b4:b4_axis_reversed', 'b4:toe_radius_at_bound', 'b4:uncalibrated']
    assert not [f for f in json.loads((out / 'foot_measure.json').read_text())['qc']['flags'] if f.startswith('b4:')] and 'b4_flags' not in json.loads((out / 'export_info.json').read_text())
    out3 = run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'foot3d/0042', out='out3')                     # no usable B4 section: exported without the block
    assert 'girth_estimates' not in json.loads((out3 / 'foot_measure.json').read_text())
    with pytest.raises(SystemExit):
        run('--girth-targets', str(tmp_path / 'targets.json'), '--girth-case', 'foot3d/9999', out='out4')                         # an unknown case
    with pytest.raises(SystemExit):
        run('--girth-targets', str(tmp_path / 'targets.json'), out='out5')                                                        # --girth-targets needs --girth-case
