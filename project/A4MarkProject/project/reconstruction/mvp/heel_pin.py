"""Heel pin of the MVP (H1, v3 candidate V3-1; plan `实验方案_v3_H1与后跟支撑函数先验`, `第六轮补充_让MVP尊重B4后跟`).

The along-axis coordinate of the specification pternion of the fitted mesh is constrained to the heel end point of B4 (``landmarks3d.pternion`` of the B4 record, projected on the foot axis of B4):

    HEEL(mesh) = pternion_xy . axis_b4   in   [s_hat - h, s_hat + h],     h = max(k * sigma_B4,heel, min_half_width)

``sigma_B4,heel`` is the non-shared sigma of the B4 heel end point (RSS of the three non-shared terms of the Monte Carlo, made by the cloud thread on the v2 path); the file has one entry per case:

    {"schema": "mvp_heel_pin/1", "cases": {"c5/<group>": {"axis_b4": [x, y], "pternion_b4_xy": [x, y], "sigma_nonshared": <mm>}}}

Frames: B4 works in the paper-corner frame X' = X + A4_HALF (A4_HALF = (105, 148.5, 0) mm, `scripts/b4_run_c5.py`), the MVP mesh in the A4-centre world X.  ``pternion_b4_xy`` is the raw
``direct.landmarks3d.pternion[:2]`` of the B4 record (paper-corner frame); the target is s_hat = (pternion_b4_xy - A4_HALF[:2]) . axis_b4.  An entry may give ``s_hat`` directly instead, then it must already be
in the A4-centre world frame (same convention).

Height is not constrained (the plan: nothing is taken from the visual hull low behind the heel).  A case without an entry, or without a usable sigma, gets no heel pin and the flag ``mvp_heel_pin_dropped``;
``truth_dev`` or any truth is never read.
"""
import json
from pathlib import Path

import numpy as np

from reconstruction.mvp.b4_io import SizeConstraint

A4_HALF_XY = np.array([105.0, 148.5])            # paper-corner frame of B4 -> A4-centre world of the MVP mesh: X = X' - A4_HALF


def load_entry(path, case_key):
    """The entry of ``case_key`` of the heel-pin file, or None."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return (data.get('cases') or {}).get(case_key)


def parse_heel_pin(entry, k=1.0, min_half_width=0.25):
    """-> dict(constraints={'HEEL': SizeConstraint} or {}, axis=np.ndarray or None, flags=[...])."""
    usable = entry and entry.get('axis_b4') is not None and entry.get('sigma_nonshared') is not None and (entry.get('s_hat') is not None or entry.get('pternion_b4_xy') is not None)
    if not usable:
        return dict(constraints={}, axis=None, flags=['mvp_heel_pin_dropped'])
    axis = np.asarray(entry['axis_b4'], float)[:2]
    axis = axis / np.linalg.norm(axis)
    sigma = float(entry['sigma_nonshared'])
    s_hat = float(entry['s_hat']) if entry.get('s_hat') is not None else float((np.asarray(entry['pternion_b4_xy'], float)[:2] - A4_HALF_XY) @ axis)
    kappa = max(float(k) * sigma, 1e-6)
    half = max(kappa, float(min_half_width))
    c = SizeConstraint(name='HEEL', mode='point', m_hat=s_hat, sigma_nonshared=sigma, kappa=kappa, half_width=half, lo=s_hat - half, hi=s_hat + half, flags=[])
    return dict(constraints={'HEEL': c}, axis=axis, flags=[])
