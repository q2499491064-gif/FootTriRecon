"""Start set and the start selection of the MVP (spec 2.4): mesh check, then the two-level rule.

Start set: ``official`` and ``prior_fwd`` when the visual hull is reliable; ``prior_rev`` is added only when it is not (a view missing or a wrong mask).
``prior_fwd`` / ``prior_rev`` are the physical names (toe toward / away from the widest bin of the hull footprint, ``scripts/start_toe_side_rule.py``).

Selection among the solved starts (each start was first fitted with the B4 interval constraints, the check is on that solution):

0. Mesh check: the exported mesh of every start is measured again with the measurement code of the evaluation (``reconstruction.mvp.mesh_check.remeasure``, candidate key ``M_check``)
   and compared with the sizes ``M`` the fit reported for it. A start whose FL or FW differs by more than ``MESH_CHECK_TOL_MM`` (or whose mesh cannot be measured) does not describe the
   foot the constraints were checked on: it leaves the candidate set (flag ``mvp_start_mesh_inconsistent:<start>``, row key ``excluded_by_mesh_check``). If every start fails, all stay
   and the result carries ``mvp_mesh_check_all_failed``. Candidates without ``M_check`` are not checked.
1. B4 usable and giving at least one point estimate: keep the starts that satisfy every constrained size (``M_j`` inside its interval; point mode:
   ``|M - m| <= kappa`` and ``L <= M <= U``, bounds mode: ``L <= M <= U``);
2. among the starts that pass choose the smallest TOC residual; if none passes choose the smallest normalised violation ``max_j violation_j / scale_j``
   and flag ``mvp_constraint_unmet``;
3. B4 missing, bounds only, or with a view-level mask anomaly: smallest TOC residual (B4 is not used to choose); if two starts differ by < 1 px in TOC residual
   but by more than 2 tau_j in FL or FW the result is flagged ``start_ambiguous``.
"""
from reconstruction.mvp.b4_io import TAU

RESIDUAL_GAP_PX = 1.0
AMBIGUITY_TAUS = 2.0
MESH_CHECK_TOL_MM = 5.0          # larger than any version difference of the two measurements on a foot-shaped mesh (<= 2 mm in the stored fits), far below the gaps of malformed heels (>= 11 mm)


def start_set(hull_reliable):
    return ['official', 'prior_fwd'] if hull_reliable else ['official', 'prior_fwd', 'prior_rev']


def _normalised_violation(item, constraints, tau):
    values = []
    for name, c in constraints['sizes'].items():
        if c.mode in ('point', 'bounds') and item['M'].get(name) is not None:
            values.append(c.violation(item['M'][name]) / c.scale(tau))
    return max(values) if values else 0.0


def _ambiguous(candidates, tau):
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            if abs(a['toc_residual_px'] - b['toc_residual_px']) < RESIDUAL_GAP_PX and any(
                    a['M'].get(n) is not None and b['M'].get(n) is not None and abs(a['M'][n] - b['M'][n]) > AMBIGUITY_TAUS * tau[n] for n in tau):
                return True
    return False


def mesh_gap(item):
    """Largest |re-measured - own| over FL and FW (mm) of a candidate with ``M_check``; None without one, infinity where the mesh could not be measured."""
    check = item.get('M_check')
    if not check:
        return None
    return max(float('inf') if check.get(n) is None or item['M'].get(n) is None else abs(check[n] - item['M'][n]) for n in ('FL', 'FW'))


def select_start(candidates, constraints, tau=TAU, mesh_tol=MESH_CHECK_TOL_MM):
    """candidates: list of dict(name, toc_residual_px, M={'FL', 'FW'} (mm, exact measurement of the solved start), converged, M_check={'FL', 'FW'} (optional: the exported mesh measured again));
    constraints: ``parse_b4`` result.

    Returns dict(selected, flags, rule, table) where table has one row per start: passed, normalised violation, TOC residual and the sizes (and, with ``M_check``, the mesh gap in mm).
    """
    if not candidates:
        raise ValueError('no candidate start')
    flags = list(constraints.get('flags', []))
    gaps = {item['name']: mesh_gap(item) for item in candidates}
    bad = {name for name, gap in gaps.items() if gap is not None and gap > mesh_tol}
    if len(bad) == len(candidates):
        flags.append('mvp_mesh_check_all_failed')
        bad = set()
    flags += [f'mvp_start_mesh_inconsistent:{name}' for name in sorted(bad)]
    has_point = constraints['status'] == 'ok' and any(c.mode == 'point' for c in constraints['sizes'].values())
    table = []
    for item in candidates:
        violation = _normalised_violation(item, constraints, tau) if constraints['status'] == 'ok' else 0.0
        row = dict(name=item['name'], toc_residual_px=item['toc_residual_px'], M=dict(item['M']), converged=item.get('converged'),
                   normalised_violation=violation, passed=violation <= 0.0 and constraints['status'] == 'ok')
        if gaps[item['name']] is not None:
            row['mesh_gap_mm'] = None if gaps[item['name']] == float('inf') else gaps[item['name']]
            row['excluded_by_mesh_check'] = item['name'] in bad
        table.append(row)
    pool = [row for row in table if row['name'] not in bad]
    if has_point:
        passing = [row for row in pool if row['passed']]
        if passing:
            selected = min(passing, key=lambda row: row['toc_residual_px'])
            rule = 'b4_consistent_then_toc_residual'
        else:
            selected = min(pool, key=lambda row: row['normalised_violation'])
            rule = 'smallest_normalised_violation'
            flags.append('mvp_constraint_unmet')
    else:
        selected = min(pool, key=lambda row: row['toc_residual_px'])
        rule = 'toc_residual_only'
        if _ambiguous([item for item in candidates if item['name'] not in bad], tau):
            flags.append('start_ambiguous')
    return dict(selected=selected['name'], flags=sorted(set(flags)), rule=rule, table=table)
