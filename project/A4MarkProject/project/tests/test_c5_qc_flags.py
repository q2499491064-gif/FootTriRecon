import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/c5_qc_flags.py'
spec = importlib.util.spec_from_file_location('c5_qc_flags', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_obj(path, z_values):
    with open(path, 'w') as f:
        for i, z in enumerate(z_values):
            f.write(f'v {i} {2 * i} {z}\n')


def make_run(tmp_path, z_values, success=True, pose_sd=(0.05, 0.2, 0.2), ambiguous=(), hull_fallback=False, views=3):
    run = tmp_path / 'run'
    for folder in ('final', 'contact', 'base/focus_runtime'):
        (run / folder).mkdir(parents=True)
    (run / 'input_manifest.json').write_text(json.dumps(dict(group_id='g/a/b')))
    (run / 'prediction_frozen.json').write_text(json.dumps(dict(calibration_source='locked', orientation_ambiguous_views=list(ambiguous),
                                                                view_weights=[1, 1, 1])))
    write_obj(run / 'final/candidate_mm.obj', z_values)
    (run / 'contact/result.json').write_text(json.dumps(dict(optimizer_success=success, optimizer_message='m')))
    (run / 'base/focus_runtime/multistart.json').write_text(json.dumps(dict(selected='official', hull_fallback=hull_fallback, starts={})))
    (run / 'base/focus_runtime/runtime_metadata.json').write_text(json.dumps(dict(view_count=views)))
    locked = tmp_path / 'locked'
    (locked / 'rigid').mkdir(parents=True)
    names = ('top', 'medial', 'lateral')
    (locked / 'rigid/locked_extrinsics.json').write_text(json.dumps({'g/a/b': dict(zoom=[1.1667], views=[
        dict(view=n, camera_height_std_mm=s, camera_height_total_std_mm=s + 0.5) for n, s in zip(names, pose_sd)])}))
    (locked / 'rigid/locked_intrinsics.json').write_text(json.dumps({'(1.1667,)': dict(selection_status='distinguishable')}))
    return run, locked


def test_clean_run_has_no_flags_and_default_plane_uncertainty(tmp_path):
    run, locked = make_run(tmp_path, np.linspace(0.1, 60, 400))
    result = module.compute(run, locked)
    assert result['flags'] == [] and result['values']['sigma_plane_mm'] == 0.4
    assert result['values']['camera_height_sd_mm'] == pytest.approx(0.75 + 0.0, abs=0.2)


def test_penetration_hover_and_optimizer_flags_use_the_fixed_limits(tmp_path):
    run, locked = make_run(tmp_path, np.r_[-2.0, np.linspace(0.1, 60, 399)])          # 2 mm below the paper
    assert 'penetration_fail' in module.compute(run, locked)['flags']
    run2, locked2 = make_run(tmp_path / 'b', np.linspace(1.5, 60, 400), success=False)  # floating 1.5 mm
    flags = module.compute(run2, locked2)['flags']
    assert 'contact_fail' in flags and 'optimizer_not_converged' in flags and 'penetration_fail' not in flags
    run3, locked3 = make_run(tmp_path / 'c', np.r_[-6.0, np.linspace(0.1, 60, 399)])
    assert 'hard_fail' in module.compute(run3, locked3)['flags']


def test_uncertain_pose_view_and_fallback_flags(tmp_path):
    run, locked = make_run(tmp_path, np.linspace(0.1, 60, 400), pose_sd=(0.05, 1.12, 0.3), ambiguous=('top',),
                           hull_fallback=True, views=2)
    flags = module.compute(run, locked)['flags']
    assert 'view_pose_uncertain:medial' in flags and 'view_pose_uncertain:lateral' not in flags
    assert 'orientation_ambiguous_view:top' in flags and 'hull_fallback_n_minus_1' in flags and 'view_missing' in flags


def write_plane_mc(locked, rms):
    (locked / 'ground_height_mc').mkdir()
    (locked / 'ground_height_mc/fx_rel_std_1pct.json').write_text(json.dumps({'g/a/b': {'err_z_by_height': {'0.0': {'rms': rms}}}}))


def test_threshold_is_three_times_the_larger_of_sigma_plane_and_the_floor(tmp_path):
    run, locked = make_run(tmp_path, np.linspace(0.7, 60, 400))                       # z_c about 1.0 mm (3 x 0.1 would flag it)
    write_plane_mc(locked, 0.1)                                                       # Monte Carlo below the floor: threshold stays 1.2 mm
    result = module.compute(run, locked)
    assert result['values']['tolerance_mm'] == pytest.approx(1.2) and result['values']['sigma_plane_mm'] == 0.1
    assert 'contact_fail' not in result['flags']
    run2, locked2 = make_run(tmp_path / 'b', np.linspace(1.0, 60, 400))               # z_c about 1.3 mm
    write_plane_mc(locked2, 0.6)                                                      # above the floor: threshold follows sigma_plane
    result2 = module.compute(run2, locked2)
    assert result2['values']['tolerance_mm'] == pytest.approx(1.8) and 'contact_fail' not in result2['flags']
    run3, locked3 = make_run(tmp_path / 'c', np.linspace(2.0, 60, 400))               # z_c about 2.3 mm
    write_plane_mc(locked3, 0.6)
    assert 'contact_fail' in module.compute(run3, locked3)['flags']
