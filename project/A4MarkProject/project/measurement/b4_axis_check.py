"""B4 axis direction check against a fitted mesh (v2, decision thread 2026-10-19 after P01 set 3): B4 finds the heel and the toe tip by itself from three masks, and it can swap the two ends (P01 set 3: pternion and
acropodion reversed, 179.2 degrees against the fitted meshes, every other set of the development and acceptance data within 8 degrees).  Nothing in B4's own flags names such a swap, so the direction of B4's
heel-to-toe vector is compared with the direction the specification measurement gives on a fitted mesh that exists before the MVP (the chain mesh of the same photos):

    angle(B4 pternion -> acropodion, mesh pternion -> second toe), horizontal projections

More than `MAX_ANGLE_DEG` (90 degrees) is an end swap: the flag `b4_axis_reversed`, and the B4 record of that group is treated as not available (no constraint on the fit, not in the B4-alone column; the values
are kept as diagnostics).  An angle of 90 degrees or less is not looked at further.  Only directions are used: no size, no reference value.

    check = axis_check(b4_landmarks3d, V, F, side)       # V, F: the mesh in the frame of B4's landmarks (mm, ground at z = 0)
    -> dict(checked, angle_deg, reversed, flag, reason, b4_vector, mesh_vector)
"""
import numpy as np

MAX_ANGLE_DEG = 90.0
FLAG = 'b4_axis_reversed'
FLAG_UNCHECKED = 'b4_axis_unchecked'


def _xy(a, b):
    v = (np.asarray(b, float) - np.asarray(a, float))[:2]
    n = float(np.linalg.norm(v))
    return None if n < 1e-9 else v / n


def b4_vector(landmarks3d):
    """Unit vector (xy) from B4's pternion to its acropodion, or None."""
    if not landmarks3d or landmarks3d.get('pternion') is None or landmarks3d.get('acropodion') is None:
        return None
    return _xy(landmarks3d['pternion'], landmarks3d['acropodion'])


def mesh_vector(V, F, side):
    """Unit vector (xy) from the pternion to the second toe (else the acropodion) of the specification measurement on the mesh (mm, ground at z = 0), or None."""
    from .foot_measure import measure_foot
    side = {'L': 'left', 'R': 'right'}.get(str(side), str(side))
    lm = measure_foot(np.asarray(V, float), np.asarray(F, int), footedness=side)['landmarks']
    tip = lm.get('toe2') if lm.get('toe2') is not None else lm.get('acropodion')
    return None if lm.get('pternion') is None or tip is None else _xy(lm['pternion'], tip)


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0))))


def axis_check(landmarks3d, V, F, side, max_deg=MAX_ANGLE_DEG):
    """-> dict(checked, angle_deg, reversed, flag, reason, b4_vector, mesh_vector).  Not checked (no B4 landmarks, a mesh the measurement cannot read): `checked` False, `reversed` False, flag `b4_axis_unchecked`, the
    reason says why; a group that cannot be checked keeps its B4."""
    out = dict(checked=False, angle_deg=None, reversed=False, flag=None, reason=None, b4_vector=None, mesh_vector=None)
    b = b4_vector(landmarks3d)
    if b is None:
        return dict(out, flag=FLAG_UNCHECKED, reason='no_b4_landmarks')
    try:
        m = mesh_vector(V, F, side)
    except Exception as e:                                                         # noqa: BLE001  the measurement refuses the mesh (units, no foot): the group stays as it is
        return dict(out, flag=FLAG_UNCHECKED, reason=f'mesh_measure_failed:{type(e).__name__}', b4_vector=b.tolist())
    if m is None:
        return dict(out, flag=FLAG_UNCHECKED, reason='mesh_has_no_heel_toe', b4_vector=b.tolist())
    a = angle_deg(b, m)
    rev = bool(a > max_deg)
    return dict(checked=True, angle_deg=a, reversed=rev, flag=FLAG if rev else None, reason=None, b4_vector=b.tolist(), mesh_vector=m.tolist())


def prepare_mesh(V, units='mm'):
    """Mesh as `axis_check` wants it: millimetres, lowest point at z = 0 (the measurement needs the ground at z = 0; only directions are used afterwards)."""
    V = np.asarray(V, float) * {'mm': 1.0, 'm': 1000.0}[units]
    V = V.copy()
    V[:, 2] -= V[:, 2].min()
    return V
