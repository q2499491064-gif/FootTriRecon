"""Girth targets of the MVP second version (spec section 9): the cloud file ``derived/b4_mvp/mvp_girth_targets.json`` (schema ``mvp_girth_targets/1``).

Per case (``foot3d/<case>``) the entry has ``planes.BG`` and ``planes.IG_GB`` with the regression centre ``G_hat`` (UQ fBW model m1 on the B4 width and in-plane height) and
``kappa_G = k68 * sigma_G`` (not truncated by the task tolerance, spec 9.2); a plane without ``G_hat`` carries ``dropped`` (e.g. ``b4_mask_anomaly``) and gets no constraint.

``parse_girth(entry)`` returns ``{'constraints': {name: SizeConstraint}, 'flags': [...]}``: the interval of a girth is ``[G_hat - kappa_G, G_hat + kappa_G]`` (point mode, scale kappa_G).
A case without any usable target gets the flag ``mvp_girth_dropped`` (and ``mvp_girth_dropped:<name>:<reason>`` per plane); ``truth_dev`` or any truth is never read.
"""
from reconstruction.mvp.b4_io import SizeConstraint

GIRTHS = ('BG', 'IG_GB')


def parse_girth(entry, names=GIRTHS):
    constraints, flags = {}, []
    planes = (entry or {}).get('planes') or {}
    for name in names:
        plane = planes.get(name) or {}
        g, kappa = plane.get('G_hat'), plane.get('kappa_G')
        if g is None or kappa is None:
            flags.append(f"mvp_girth_dropped:{name}:{plane.get('dropped', 'no_target')}")
            continue
        constraints[name] = SizeConstraint(name=name, mode='point', m_hat=float(g), sigma_nonshared=plane.get('sigma_G'), kappa=float(kappa), half_width=float(kappa),
                                           lo=float(g) - float(kappa), hi=float(g) + float(kappa),
                                           flags=[f'girth_sigma_exceeds_task'] if plane.get('sigma_G') is not None else [])
    if not constraints:
        flags = ['mvp_girth_dropped'] + flags
    return dict(constraints=constraints, flags=flags)
