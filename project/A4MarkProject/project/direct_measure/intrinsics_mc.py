"""Uncertainty of the pooled intrinsics of a zoom class with two groups, read through B4 (rule of the decision thread, 2026-10-19, in force before P02 is opened).

A zoom class needs its own pooled calibration; intrinsics or distortion are never borrowed from another zoom class (B2 report, section 9).  How many groups the class has decides:

* one group  -> the class fails (the frozen B2 pooled calibration cannot be made);
* two groups -> the frozen B2 pooled calibration is run as usual; if it gives a result (the model selection is not ``None``) it is used, the groups carry the flag ``zoom_class_small_n``, and the
  uncertainty of the pooled intrinsics is added to the non-shared sigma of B4: parameters (fx, fy, cx, cy and the distortion of the selected model) are drawn from the covariance of the pooled fit, the board
  poses of the group are re-solved with every draw, the masks are carried into the frame of that draw (``reconstruction.marked_a4_v2_chain.rectified_frame``), B4 is run, and the spread of FL and FW over the
  draws is the term; if the pooled calibration fails the class fails like a single group;
* three or more groups -> the frozen practice, no term.

Why the distortion is the main risk: the polynomial of k1, k2 is poorly constrained away from the board points, and two groups pin it down less well than many (B2 report, section 9).

A draw for which B4 gives only bounds for a quantity (``bounds_only``: no point value) has no value to put into the spread: it is left out of the sigma and counted.  When more than 5 % of the draws are bounds-only
for a quantity (more than 2 of 40) the quantity carries ``intrinsics_mc_unstable``: the end points are not fixed once the intrinsics wobble, which is a reliability problem and is reported as one (decision thread,
2026-10-19; disposition like ``mvp_b4_bounds_only``).

What the term does not cover: it is the parameter covariance of the selected model.  A wrong model selection on two groups (the held-out error of the models is large and close) is not in it.

This module holds the arithmetic (status of a class, draws from the covariance, the term from the draws, how the term enters the B4 record); ``scripts/b4_intrinsics_mc.py`` runs it.
"""
import copy

import numpy as np

ZOOM_CLASS_SMALL_N = 'zoom_class_small_n'
INTRINSICS_MC_UNSTABLE = 'intrinsics_mc_unstable'
BOUNDS_ONLY_FRACTION_LIMIT = 0.05              # more than this share of the draws bounds-only (more than 2 of 40) -> intrinsics_mc_unstable
SMALL_N_GROUPS = 2
QUANTITIES = ('FL', 'FW')
DIST_NAMES = ('k1', 'k2', 'p1', 'p2')


def zoom_class_status(n_groups, selected):
    """Status of a zoom class from the number of groups in its pooled calibration and the selected model of that calibration (None = no result).

    -> dict(status = 'ok' | 'small_n' | 'failed', flags, reason, intrinsics_term = whether the term of this module is added)."""
    if n_groups < 1:
        raise ValueError('a zoom class has at least one group')
    if selected is None:
        return dict(status='failed', flags=[], reason='no_pooled_calibration', intrinsics_term=False)
    if n_groups < SMALL_N_GROUPS:
        return dict(status='failed', flags=[], reason='single_group_zoom_class', intrinsics_term=False)
    if n_groups == SMALL_N_GROUPS:
        return dict(status='small_n', flags=[ZOOM_CLASS_SMALL_N], reason=None, intrinsics_term=True)
    return dict(status='ok', flags=[], reason=None, intrinsics_term=False)


def parameter_vector(fit):
    """(names, values, covariance) of the camera parameters of a pooled fit (``parameter_names`` / ``parameter_cov`` of ``calibrate.calibrate``)."""
    names = list(fit['parameter_names'])
    dist = list(fit['distortion']) + [0.0] * 4
    value = dict(fx=fit['fx'], fy=fit['fy'], cx=fit['cx'], cy=fit['cy'], **dict(zip(DIST_NAMES, dist[:4])))
    unknown = [n for n in names if n not in value]
    if unknown:
        raise ValueError(f'parameters {unknown} of the pooled fit are not intrinsics this module can draw')
    cov = np.asarray(fit['parameter_cov'], float)
    if cov.shape != (len(names), len(names)):
        raise ValueError(f'covariance {cov.shape} does not match the parameters {names}')
    return names, np.array([value[n] for n in names], float), (cov + cov.T) / 2


def intrinsics_from_vector(fit, names, theta):
    """(K, distortion k1, k2, p1, p2) of the pooled fit with the named parameters replaced by theta."""
    value = dict(fx=fit['fx'], fy=fit['fy'], cx=fit['cx'], cy=fit['cy'], **dict(zip(DIST_NAMES, (list(fit['distortion']) + [0.0] * 4)[:4])))
    value.update(dict(zip(names, map(float, theta))))
    k = np.array([[value['fx'], 0.0, value['cx']], [0.0, value['fy'], value['cy']], [0.0, 0.0, 1.0]])
    return k, np.array([value[n] for n in DIST_NAMES], float)


def draw_intrinsics(fit, n, seed, subset=None):
    """n draws from N(theta, covariance) of the pooled fit -> list of dict(K, dist, params).  The covariance is made positive semidefinite (negative eigenvalues of a nearly singular matrix are set to 0).

    subset  names of the parameters to draw (their marginal block of the covariance); the others stay at the pooled value.  The rule uses all parameters; a subset is a diagnostic of where the term comes from."""
    names, theta, cov = parameter_vector(fit)
    if subset is not None:
        missing = [s for s in subset if s not in names]
        if missing:
            raise ValueError(f'{missing} are not parameters of the pooled fit {names}')
        index = [names.index(s) for s in names if s in subset]
        sub_names, sub_theta, sub_cov = [names[i] for i in index], theta[index], cov[np.ix_(index, index)]
    else:
        sub_names, sub_theta, sub_cov = names, theta, cov
    w, v = np.linalg.eigh(sub_cov)
    root = v * np.sqrt(np.clip(w, 0.0, None))
    z = np.random.default_rng(seed).standard_normal((n, len(sub_theta)))
    out = []
    for row in sub_theta + z @ root.T:
        k, dist = intrinsics_from_vector(fit, sub_names, row)
        out.append(dict(K=k, dist=dist, params=dict(zip(sub_names, map(float, row)))))
    return out


def term_from_draws(nominal, draws, controls=None):
    """The intrinsics term from the B4 results of the draws.

    nominal   {'FL': value, 'FW': value} of the nominal pooled calibration;  draws  list of such dicts (one per draw), optionally with ``bounds_only`` = {'FL': bool, 'FW': bool}: a draw for which B4 gives only
    bounds for a quantity has no point value to put into a spread: it is left out of that quantity's sigma and counted (``n_bounds_only``, ``bounds_only_fraction``); more than ``BOUNDS_ONLY_FRACTION_LIMIT`` of
    the draws makes ``unstable`` true.  ``sigma_with_bounds_only`` adds the point values of those draws back where B4 has them (an upper reading, information only).  With fewer than two usable draws the sigma
    is NaN (not defined) and the quantity is unstable.  controls  optional list of dicts from runs without any change of geometry (masks carried to the frame of a draw and back, nominal cameras): the root
    mean square of their differences is the size of the re-sampling noise that the term contains.
    -> {q: dict(sigma = standard deviation of the draws about their own mean, mean_shift, rms_about_nominal, max_abs, n, n_bounds_only, bounds_only_fraction, unstable, control_rms, n_controls)}"""
    if len(draws) < 2:
        raise ValueError('the term needs at least two draws')
    out = {}
    for q in QUANTITIES:
        used = [x for x in draws if not x.get('bounds_only', {}).get(q)]
        n_bounds_only = len(draws) - len(used)
        fraction = n_bounds_only / len(draws)
        entry = dict(n=int(len(used)), n_bounds_only=int(n_bounds_only), bounds_only_fraction=float(fraction), unstable=bool(fraction > BOUNDS_ONLY_FRACTION_LIMIT or len(used) < 2))
        if len(used) >= 2:
            d = np.array([x[q] for x in used], float) - nominal[q]
            entry.update(sigma=float(np.std(d, ddof=1)), mean_shift=float(np.mean(d)), rms_about_nominal=float(np.sqrt(np.mean(d ** 2))), max_abs=float(np.max(np.abs(d))))
        else:
            entry.update(sigma=float('nan'), mean_shift=float('nan'), rms_about_nominal=float('nan'), max_abs=float('nan'))
        if n_bounds_only:
            every = np.array([x[q] for x in draws], float) - nominal[q]
            every = every[np.isfinite(every)]
            if len(every) >= 2:
                entry['sigma_with_bounds_only'] = float(np.std(every, ddof=1))
        if controls:
            c = np.array([x[q] for x in controls], float) - nominal[q]
            c = c[np.isfinite(c)]
            if len(c):
                entry.update(control_rms=float(np.sqrt(np.mean(c ** 2))), n_controls=int(len(c)))
        out[q] = entry
    return out


def apply_term(direct, term, status):
    """The B4 record ``direct`` (one value of ``direct_measurements.json[group]['direct']``) with the intrinsics term added to the non-shared sigma.

    sigma_nonshared -> hypot(sigma_nonshared, sigma_intrinsics), sigma_all_components -> hypot(sigma_shared, that) (when the record has the one-source-at-a-time split); `sigma_intrinsics` and the previous
    sigma_nonshared are kept next to it; the interval and the Monte Carlo sigma are not touched.  A quantity whose sigma is not defined (fewer than two usable draws) keeps its sigma_nonshared.  The flag of the
    class goes into the flags of FL, FW and the qc flags; ``intrinsics_mc_unstable`` into the flags of the unstable quantity and the qc flags.  Returns a new dict."""
    out = copy.deepcopy(direct)
    unstable = [q for q in QUANTITIES if term[q].get('unstable')]

    def add(flags, flag):
        if flag not in flags:
            flags.append(flag)

    for q in QUANTITIES:
        o = out[q]
        o['sigma_intrinsics'] = term[q]['sigma']
        if 'sigma_nonshared' in o:
            o['sigma_nonshared_before_intrinsics'] = o['sigma_nonshared']
            if np.isfinite(term[q]['sigma']):
                o['sigma_nonshared'] = float(np.hypot(o['sigma_nonshared'], term[q]['sigma']))
            if 'sigma_shared' in o:
                o['sigma_all_components'] = float(np.hypot(o['sigma_shared'], o['sigma_nonshared']))
        for flag in status['flags']:
            add(o['flags'], flag)
        if q in unstable:
            add(o['flags'], INTRINSICS_MC_UNSTABLE)
    for flag in status['flags'] + ([INTRINSICS_MC_UNSTABLE] if unstable else []):
        add(out['qc']['flags'], flag)
    out['intrinsics_mc'] = dict(status=status['status'], reason=status['reason'], unstable=unstable, term={q: dict(term[q]) for q in QUANTITIES},
                                note='sigma of FL / FW over draws from the covariance of the pooled intrinsics (re-solved board poses, masks carried to the frame of the draw); added to sigma_nonshared')
    return out
