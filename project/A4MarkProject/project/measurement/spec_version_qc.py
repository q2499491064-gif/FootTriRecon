"""Spec-version QC of the FL / FW acceptance scoring (decision thread 2026-10-24, `_coord/决策.md`, freeze checklist).

The MVP pins FL and FW with the specification measurement of its own code tree (`local/mvp` a67c0fd: `measurement/foot_measure.py`, spec-v2.4), the acceptance scores the contract export, which measures with the
specification of `main` (spec-v2.5).  When the second toe is not judged the same way, the foot axis turns and the two versions read different FL, FW from the same mesh (on the P01 + P02 development set 21 of 22 group-tier meshes agree to 0.001 mm,
the 22nd is P02 left 2 of plan A: FW -1.53 mm, FL +1.15 mm).  The scoring therefore measures every scored mesh with both versions:

    group flag `spec_version_mismatch`   |FL(v2.5) - FL(v2.4)| > THRESHOLD_MM or |FW(v2.5) - FW(v2.4)| > THRESHOLD_MM   (0.5 mm, strictly greater)

The verdict (pass counts, mean |FL| and |FW| errors, "not worse") stays on spec-v2.5; a flagged group is neither dropped nor re-scored, it is only marked.  A group whose mesh cannot be measured by one of the versions
gets `spec_version_unmeasurable` (no number to compare; no verdict effect either).

The v2.4 module is the frozen MVP one, vendored verbatim in `measurement/legacy/foot_measure_v24.py` (git blob `EXPECTED_V24_BLOB`; the tests check the blob and the version string).

    from measurement import spec_version_qc as qc
    r = qc.check_export(group_dir, 'left')        # group_dir: <foot_input/<tier>/<group>> with foot_mm.obj and foot_measure.json
    r['flags']                                    # [] or ['spec_version_mismatch'] (or ['spec_version_unmeasurable'])
"""
import hashlib
import json
import os

import numpy as np

from measurement import foot_measure as _v25
from measurement.legacy import foot_measure_v24 as _v24
from measurement.objio import load_obj

THRESHOLD_MM = 0.5
FLAG_MISMATCH = 'spec_version_mismatch'
FLAG_UNMEASURABLE = 'spec_version_unmeasurable'
EXPECTED_V24_BLOB = '1784e8fd4aa85e7d39f7f772012e61791c40b781'      # measurement/foot_measure.py of local/mvp a67c0fd, spec-v2.4
JSON_TOLERANCE_MM = 1e-3                                              # the exported foot_measure.json against the re-measurement of foot_mm.obj with v2.5


def v24_blob_sha1():
    """git blob id of the vendored v2.4 module (identity check against the MVP code tree)."""
    with open(_v24.__file__, 'rb') as f:
        data = f.read()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def _sizes(module, V, F, footedness):
    out = module.measure_foot(V, F, footedness=footedness)
    return dict(FL=float(out['FL']), FW=float(out['FW']), version=out.get('version'))


def evaluate(v25, v24, threshold=THRESHOLD_MM):
    """Compare the two readings {FL, FW} (None for a version that failed): differences v2.5 - v2.4, flags."""
    if v25 is None or v24 is None:
        return dict(dFL=None, dFW=None, mismatch=False, flags=[FLAG_UNMEASURABLE])
    d_fl, d_fw = v25['FL'] - v24['FL'], v25['FW'] - v24['FW']
    mismatch = bool(abs(d_fl) > threshold or abs(d_fw) > threshold)
    return dict(dFL=d_fl, dFW=d_fw, mismatch=mismatch, flags=[FLAG_MISMATCH] if mismatch else [])


def check_mesh(V, F, footedness, threshold=THRESHOLD_MM):
    """Measure the mesh (mm, floor z = 0) with spec-v2.5 and spec-v2.4 and compare.  Returns {v25, v24, dFL, dFW, mismatch, flags, errors}."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    readings, errors = {}, {}
    for name, module in (('v25', _v25), ('v24', _v24)):
        try:
            readings[name] = _sizes(module, V, F, footedness)
        except Exception as exc:                                  # noqa: BLE001  a version that cannot measure the mesh is reported, not raised
            readings[name], errors[name] = None, f'{type(exc).__name__}: {exc}'
    res = evaluate(readings['v25'], readings['v24'], threshold)
    res.update(v25=readings['v25'], v24=readings['v24'], errors=errors, threshold_mm=threshold)
    return res


def check_export(group_dir, footedness, threshold=THRESHOLD_MM):
    """The scored mesh of a contract export (`foot_mm.obj` next to `foot_measure.json`): the same comparison, plus whether the exported spec-v2.5 numbers are what this mesh gives
    (`json_matches_v25`; False means the mesh in the folder is not the one that was scored and the QC says nothing about the score)."""
    V, F = load_obj(os.path.join(group_dir, 'foot_mm.obj'))
    res = check_mesh(V, F, footedness, threshold)
    with open(os.path.join(group_dir, 'foot_measure.json'), encoding='utf-8') as f:
        scored = json.load(f)
    res['json_matches_v25'] = bool(res['v25'] is not None and abs(res['v25']['FL'] - scored['FL']) <= JSON_TOLERANCE_MM and abs(res['v25']['FW'] - scored['FW']) <= JSON_TOLERANCE_MM)
    return res


def summary_line(flagged):
    """One line for the scoring reports: which groups carry the flag."""
    return 'spec_version_mismatch (|dFL| or |dFW| > %.1f mm between spec-v2.5 and spec-v2.4, marked only, the verdict is spec-v2.5): %s' % (THRESHOLD_MM, ', '.join(flagged) if flagged else 'none')
