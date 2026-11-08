"""Helpers of scripts/run_c2_eval.py: the normal-angle comparison between a fit and a scan and the run-record lookup."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from measurement.synthetic_foot import half_ellipsoid

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('run_c2_eval', ROOT / 'scripts' / 'run_c2_eval.py')
c2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c2)


def test_normal_error_is_zero_for_the_same_surface_whatever_the_winding():
    V, F = half_ellipsoid(130, 50, 60, n_u=96, n_v=48)
    F = F[V[F][:, :, 2].min(1) > 6.0]                             # leave out the flat base: sole faces are recognised through the winding
    same = c2.normal_error(V, F, V, F, n=8000)
    flipped = c2.normal_error(V, F[:, ::-1], V, F, n=8000)       # the fit and the scan do not share one winding convention
    assert same['mean'] < 3.0 and flipped['mean'] < 3.0
    assert same['paired'] > 0.99


def test_normal_error_grows_with_a_wrong_shape_and_loses_partners_far_away():
    V, F = half_ellipsoid(130, 50, 60, n_u=96, n_v=48)
    scaled = V * np.array([1.0, 1.0, 1.3])                        # a taller fit: normals tilt
    assert c2.normal_error(scaled, F, V, F, n=8000)['mean'] > 3.0
    far = c2.normal_error(V + np.array([400.0, 0.0, 0.0]), F, V, F, n=8000)
    assert far['paired'] == 0.0 and np.isnan(far['mean'])                                   # nothing within 10 mm: no pairs, no angle statistics from distant pairs


def test_run_records_are_keyed_by_case_method_subset_and_rotation(tmp_path):
    p = tmp_path / 'runs.jsonl'
    p.write_text('\n'.join(json.dumps(r) for r in (
        dict(case='0035', method='focus_o', subset='three', rot=3, n_views=3, seconds=1.0),
        dict(case='0035', method='focus_o', subset='three', rot=1, n_views=2, seconds=1.0))) + '\n')
    runs = c2.read_runs([str(p), str(tmp_path / 'missing.jsonl')])
    assert c2.run_for(runs, 'FOCUS_O_3v', '0035')['n_views'] == 3
    assert c2.run_for(runs, 'FOCUS_O_3v_rot1', '0035')['n_views'] == 2
    assert c2.run_for(runs, 'FOUND_fit_all', '0035') is None
