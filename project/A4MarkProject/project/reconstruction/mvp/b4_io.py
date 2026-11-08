"""B4 direct measurements (``direct_measurements.json``) turned into the interval constraints of the MVP (scheme A, spec 2.1 / 2.2).

B4 output (measurement direct-output spec, section 1): per size ``FL`` and ``FW`` an ``estimate``, a ``sigma``, ``lower`` / ``upper`` bounds, a ``qc`` block
with ``flags``. The MVP spec asks B4 for the sigma split into a shared part (intrinsics fx, paper height sigma_plane, block scale: they move the fit and B4
together) and a non-shared part (contour, heel / toe tangent fit, widest-point height, TOC triangulation: B4 only). The tolerance of the constraint uses the
non-shared part only: ``kappa_j = min(tau_j, k * sigma_nonshared_j)``.

Format of the cloud's ``derived/b4_mvp/mvp_direct_measurements.json`` (schema ``mvp_direct_measurements/1``, one entry per case under ``cases``): per size ``m_hat`` (null where
``bounds_only``), ``m_hat_raw``, ``L``, ``U`` (95 % MC interval, upper clipped by the hull), ``hull_upper``, ``bounds_only``, ``flags``, ``tau`` and ``sigma`` with
``shared.rss`` (plane, block scale: cancels, not in kappa), ``nonshared.rss`` (fx, contour, mask, height: the kappa source), ``pose`` (separate) and
``nonshared_rss_with_pose`` / ``nonshared_rss_with_model`` (conservative alternatives, selectable with ``kappa_source``); ``qc`` with ``flags`` and the set-level
boolean ``mask_anomaly`` (some view contradicted by the others), ``hull_reliable``, ``view_pose_uncertain``, ``sam_low_score_views`` (information only). ``truth_dev``
of the Foot3D cases is an evaluation field and is never read here.
Older / simpler forms are accepted too: per size ``sigma_components`` (list of ``{"name", "value", "shared"}``), ``sigma_nonshared`` (+ ``sigma_shared``), or a plain ``sigma``
(total, counted as non-shared with the flag ``mvp_sigma_not_split:<j>``).

Intervals (spec 2.2):

=============================================  =====================================================  ==================================
case                                           constraint                                             flag
=============================================  =====================================================  ==================================
point estimate, bounds                         ``max(m - kappa, L) <= M <= min(m + kappa, U)``         -
size flagged ``*_underconstrained``            ``L <= M <= U`` only                                    ``mvp_b4_bounds_only:<j>``
``[m +- kappa]`` and ``[L, U]`` do not meet    ``L <= M <= U`` only                                    ``mvp_interval_conflict:<j>``
no B4 output (or no size in it)                no constraint                                          ``mvp_b4_unavailable``
view-level mask anomaly in the B4 qc           no constraint, B4 not used to pick the start            ``mvp_b4_mask_anomaly``
=============================================  =====================================================  ==================================
"""
from dataclasses import dataclass, field

TAU = {'FL': 2.76, 'FW': 1.11}                 # mm, sigma_req of part 2 (C8, Gaussian tier); FW uses the BW value as a proxy
SIZES = ('FL', 'FW')
MASK_ANOMALY_MARKERS = ('mask_anomaly',)                  # the set-level flag of B4; sam_low_score:<view> and view_pose_uncertain:<view> are information, not anomalies
KAPPA_SOURCES = {'nonshared': 'rss', 'with_pose': 'nonshared_rss_with_pose', 'with_model': 'nonshared_rss_with_model'}
BOUNDS_ONLY_FLAGS = {'heel_underconstrained': ('FL',), 'toe_underconstrained': ('FL',), 'tip_underconstrained': ('FL',),
                     'fw_underconstrained': ('FW',), 'width_underconstrained': ('FW',)}


@dataclass
class SizeConstraint:
    name: str
    mode: str = 'none'                         # 'point' (estimate + bounds), 'bounds' (hard bounds only), 'none'
    m_hat: float = None
    sigma_nonshared: float = None
    sigma_shared: float = 0.0
    lower: float = None
    upper: float = None
    kappa: float = None
    half_width: float = None                   # half width of the point interval: kappa (mc mode) or max(kappa, min_half_width) (geo mode)
    clipped: bool = False                      # mc mode: the MC 95 % interval [L, U] cut the interval m +- kappa
    lo: float = None                           # effective interval used by the constraint (mm)
    hi: float = None
    flags: list = field(default_factory=list)

    def scale(self, tau=TAU):
        """Length scale of the penalty and of the normalised violation: kappa in point mode, the task tolerance in bounds mode."""
        return (self.half_width or self.kappa) if self.mode == 'point' and self.kappa else tau[self.name]

    def violation(self, value):
        """Signed distance (mm) of ``value`` outside the interval (<= 0 inside)."""
        if self.lo is None and self.hi is None:
            return 0.0
        over = value - self.hi if self.hi is not None else float('-inf')
        under = self.lo - value if self.lo is not None else float('-inf')
        return max(over, under)


def _sigma_split(entry, name, kappa_source='nonshared'):
    """(nonshared, shared, flags) of one size entry; ``kappa_source`` picks the non-shared sigma of the real B4 format."""
    flags = []
    sigma_block = entry.get('sigma')
    if isinstance(sigma_block, dict) and isinstance(sigma_block.get('nonshared'), dict):
        nonshared = sigma_block['nonshared'].get('rss')
        if kappa_source != 'nonshared':
            nonshared = sigma_block.get(KAPPA_SOURCES[kappa_source], nonshared)
        shared = (sigma_block.get('shared') or {}).get('rss', 0.0)
        return (None if nonshared is None else float(nonshared)), float(shared or 0.0), flags
    components = entry.get('sigma_components') or entry.get('components')
    if components:
        shared = sum(float(c['value']) ** 2 for c in components if c.get('shared')) ** 0.5
        nonshared = sum(float(c['value']) ** 2 for c in components if not c.get('shared')) ** 0.5
        return nonshared, shared, flags
    if entry.get('sigma_nonshared') is not None:
        return float(entry['sigma_nonshared']), float(entry.get('sigma_shared') or 0.0), flags
    sigma = entry.get('sigma')
    if isinstance(sigma, dict):
        if sigma.get('nonshared') is not None:
            return float(sigma['nonshared']), float(sigma.get('shared') or 0.0), flags
        sigma = sigma.get('total')
    if sigma is None:
        return None, 0.0, [f'mvp_sigma_missing:{name}']
    return float(sigma), 0.0, [f'mvp_sigma_not_split:{name}']


def _qc_flags(data):
    qc = data.get('qc') or {}
    return [str(f) for f in (qc.get('flags') or [])]


def is_mask_anomaly(flag):
    return any(marker in flag for marker in MASK_ANOMALY_MARKERS)


def parse_b4(data, k=1.0, tau=TAU, kappa_source='nonshared', interval_mode='mc', min_half_width=0.75):
    """-> dict(status, sizes, flags, qc_flags); status is ``ok``, ``unavailable`` or ``mask_anomaly``.

    ``sizes`` always holds a SizeConstraint for every name in SIZES (mode ``none`` when there is nothing to constrain with).
    """
    sizes = {name: SizeConstraint(name) for name in SIZES}
    if data and 'cases' in data and 'FL' not in data:
        raise ValueError('parse_b4 takes the entry of one case, not the whole file')
    if not data:
        return dict(status='unavailable', sizes=sizes, flags=['mvp_b4_unavailable'], qc_flags=[])
    qc_flags = _qc_flags(data)
    anomalies = [f for f in qc_flags if is_mask_anomaly(f)]
    if anomalies or (data.get('qc') or {}).get('mask_anomaly'):
        return dict(status='mask_anomaly', sizes=sizes, flags=['mvp_b4_mask_anomaly'], qc_flags=qc_flags)
    flags = []
    forced_bounds = {name for flag in qc_flags for name in BOUNDS_ONLY_FLAGS.get(flag, ())}
    for name in SIZES:
        entry = data.get(name)
        if not entry:
            flags.append(f'mvp_b4_unavailable:{name}')
            continue
        item = sizes[name]
        m_hat = entry.get('estimate', entry.get('m_hat'))
        item.m_hat = None if m_hat is None else float(m_hat)
        lower, upper = entry.get('lower', entry.get('L')), entry.get('upper', entry.get('U'))           # the real file names them L / U
        item.lower = None if lower is None else float(lower)
        item.upper = None if upper is None else float(upper)
        item.sigma_nonshared, item.sigma_shared, split_flags = _sigma_split(entry, name, kappa_source)
        item.flags += split_flags
        entry_flags = [str(f) for f in (entry.get('flags') or [])]
        size_tau = float(entry.get('tau') or tau[name])
        if entry.get('bounds_only') or name in forced_bounds or any(f.endswith('underconstrained') or f == 'no_estimate' for f in entry_flags):
            if item.upper is None and entry.get('hull_upper') is not None:
                item.upper = float(entry['hull_upper'])
            item.mode = 'bounds' if (item.lower is not None or item.upper is not None) else 'none'
            item.flags.append(f'mvp_b4_bounds_only:{name}')
            item.lo, item.hi = item.lower, item.upper
        elif item.m_hat is not None and item.sigma_nonshared is not None:
            item.mode = 'point'
            item.kappa = min(size_tau, k * item.sigma_nonshared)
            if interval_mode == 'geo':
                # feasible domain: [m - h, m + h] cut by the geometric hard bounds only (geo_lower or 0, hull_upper), h = max(kappa, min_half_width);
                # the MC 95 % interval [L, U] does not enter
                item.half_width = max(item.kappa, min_half_width)
                lo, hi = item.m_hat - item.half_width, item.m_hat + item.half_width
                geo_lower = entry.get('geo_lower')
                lo = max(lo, 0.0 if geo_lower is None else float(geo_lower))
                if entry.get('hull_upper') is not None:
                    hi = min(hi, float(entry['hull_upper']))
                item.lower = None if entry.get('geo_lower') is None else float(entry['geo_lower'])
                item.upper = None if entry.get('hull_upper') is None else float(entry['hull_upper'])
            else:
                item.half_width = item.kappa
                lo, hi = item.m_hat - item.kappa, item.m_hat + item.kappa
                if item.lower is not None:
                    lo = max(lo, item.lower)
                if item.upper is not None:
                    hi = min(hi, item.upper)
                item.clipped = bool(lo > item.m_hat - item.kappa + 1e-9 or hi < item.m_hat + item.kappa - 1e-9)
            if lo > hi:                                              # B4 contradicts itself: the hard bounds only
                item.flags.append(f'mvp_interval_conflict:{name}')
                if item.lower is not None or item.upper is not None:
                    item.mode = 'bounds'
                    item.lo, item.hi = item.lower, item.upper
                else:
                    item.mode = 'none'
            else:
                item.lo, item.hi = lo, hi
        elif item.lower is not None or item.upper is not None:
            item.mode = 'bounds'
            item.lo, item.hi = item.lower, item.upper
        flags += item.flags
    if all(item.mode == 'none' for item in sizes.values()):
        return dict(status='unavailable', sizes=sizes, flags=sorted(set(flags + ['mvp_b4_unavailable'])), qc_flags=qc_flags)
    return dict(status='ok', sizes=sizes, flags=flags, qc_flags=qc_flags)
