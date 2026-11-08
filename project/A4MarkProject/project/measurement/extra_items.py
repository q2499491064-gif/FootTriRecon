"""Extra acceptance items beyond FL and FW (acceptance analysis plan section 4, decision thread 2026-10-20): W50, IH and BG are judged per photo group with
their own lines and reported with the pass count and its Wilson 95 % interval; they do NOT enter the part-1 verdict (FL, FW only).  BH, TH, HW, IG, IG_GB and H_D are
reported only (bias, SD, RMSE, no line).

    item_values(group)            the value of every item from each source of one photo group (B4 record, MVP sizes, girth_estimates block)
    judge_group(values, ref)      error, sigma_ref, pass / fail per item of one group (main source; the parallel source beside it)
    summarize(rows)               per item: pass count / n, Wilson interval, bias / SD / RMSE of the errors, the failure reasons
    wilson(k, n)                  Wilson score interval

Main source per item (fixed before P03 is opened, by the development rule "the source with the smaller RMSE on Foot3D", Foot3D only, no P01 photo-scan error):
W50 and IH from B4 (`sections.IG.W`, `heights.IH` E1), BG from the regression centre G_hat (`girth_estimates.BG`); the MVP mesh measured by spec v2.5 is the parallel column.
A group whose main source gives no value (QC stop, no estimate, `mask_anomaly`, ...) counts as not passed, with the reason.
"""
import math

import numpy as np

ITEMS = {
    # line: |error| <= abs_mm and (rel is None or |error| <= rel * reference); extra: further |error| lines reported beside (label, mm); sigma_floor: lower bound of sigma_ref
    # (the larger same-station scan SD of the two P01 feet, all three scans, and 0.5 mm; computed on the P01 scans only, no photo comparison)
    'W50': dict(main='b4', parallel='mvp', abs_mm=2.0, rel=0.02, extra=(('3mm', 3.0),), sigma_floor=0.58),
    'IH': dict(main='b4', parallel='mvp', abs_mm=4.0, rel=None, extra=(('2mm_target', 2.0),), sigma_floor=0.60),
    # BG extra line: one shoe width type, 7 mm in GB/T 3293.1-1998, which GB/T 43293-2022 replaced; not checked against the current text, so shown as unverified, never a line
    'BG': dict(main='ghat', parallel='mvp', abs_mm=4.0, rel=None, extra=(('7mm_one_type_unverified', 7.0),), sigma_floor=0.73, open_rule=True),
}
REPORT_ONLY = {'BH': ('mvp', 'b4'), 'TH': ('mvp',), 'HW': ('b4', 'mvp'), 'IG': ('mvp',), 'IG_GB': ('ghat', 'mvp'), 'H_D': ('b4',)}   # sources, first = main column
REPORT_SIGMA_FLOOR = {'BH': 0.57, 'TH': 0.56, 'HW': 0.51}
SIGMA_FLOOR_MM = 0.5
B4_STOP_FLAGS = ('mask_anomaly',)                  # a B4 record with one of these gives no value for any item


def _num(v):
    return float(v) if v is not None and np.isfinite(float(v)) else None


def b4_value(direct, item):
    """(value, reason) of one item from a B4 record (`direct` block of `direct_measurements.json`, or the whole record holding it).  W50 = `sections.IG.W` (the 0.50 FL
    section width read on the hull at the widest-point heights), IH / H_D = `heights.<q>.estimate` (E1 default), BH = `heights.BH` (E3), HW = `heel_width.estimate` (FL regression)."""
    d = direct.get('direct', direct)
    flags = list((d.get('qc') or {}).get('flags') or [])
    stop = [f for f in flags if f in B4_STOP_FLAGS]
    if stop:
        return None, 'b4:' + stop[0]
    try:
        if item == 'W50':
            v = d['sections']['IG']['W']
        elif item in ('IH', 'BH', 'H_D'):
            h = d['heights'][item]
            if h.get('bounds_only'):
                return None, f'b4:{item}_bounds_only'
            v = h.get('estimate')
        elif item == 'HW':
            v = d['heel_width']['estimate']
        else:
            return None, f'b4:no_{item}'
    except (KeyError, TypeError):
        return None, f'b4:no_{item}'
    v = _num(v)
    return (v, None) if v is not None else (None, f'b4:{item}_null')


def ghat_value(block, item):
    """(value, reason) from a `girth_estimates` block (contract foot-input-v1.1); no block or no plane: the export rule left it out (axis / heel / toe flags) or B4 had no section."""
    if not block or not isinstance(block.get(item), dict):
        return None, f'ghat:no_{item}'
    v = _num(block[item].get('value'))
    return (v, None) if v is not None else (None, f'ghat:{item}_null')


def mvp_value(sizes, item):
    if sizes is None:
        return None, 'mvp:no_mesh'
    v = _num(sizes.get(item))
    return (v, None) if v is not None else (None, f'mvp:no_{item}')


READERS = dict(b4=b4_value, ghat=ghat_value, mvp=mvp_value)


def item_values(group):
    """{item: {source: (value, reason)}} of one photo group.  group: dict(b4=<B4 record or None>, mvp_sizes=<spec sizes of the selected mesh or None>, girth_estimates=<block or None>)."""
    src = dict(b4=group.get('b4'), mvp=group.get('mvp_sizes'), ghat=group.get('girth_estimates'))
    out = {}
    for item, cfg in ITEMS.items():
        out[item] = {s: (READERS[s](src[s], item) if src[s] is not None or s == 'mvp' else (None, f'{s}:missing')) for s in (cfg['main'], cfg['parallel'])}
    for item, sources in REPORT_ONLY.items():
        out[item] = {s: (READERS[s](src[s], item) if src[s] is not None or s == 'mvp' else (None, f'{s}:missing')) for s in sources}
    return out


def sigma_ref(item, ref):
    """sigma of the reference value of one item: max(same-station scan SD, floor); BG on an open-rule scan (no ink: z_arch fallback) also adds sigma_open in quadrature."""
    floor = ITEMS.get(item, {}).get('sigma_floor', REPORT_SIGMA_FLOOR.get(item, SIGMA_FLOOR_MM))
    sd = _num((ref.get('sd') or {}).get(item)) or 0.0
    s = max(sd, floor, SIGMA_FLOOR_MM)
    so = _num((ref.get('sigma_open') or {}).get(item))
    if ITEMS.get(item, {}).get('open_rule') and so:
        s = math.hypot(s, so)
    return s


def passes(item, err, ref_value):
    cfg = ITEMS[item]
    lim = cfg['abs_mm'] if cfg['rel'] is None else min(cfg['abs_mm'], cfg['rel'] * abs(ref_value))
    return abs(err) <= lim, lim


def judge_group(values, ref):
    """Per item of one group: main and parallel error (photo - reference), the line, pass, the extra lines, sigma_ref, `near_line` (|error| within 1.96 sigma_ref of the line,
    information only).  ref: dict(mean={item: value}, sd={item: same-station SD}, sigma_open={'BG': ...}); an item without a reference value is `no_reference` (left out of the counts)."""
    res = {}
    for item in list(ITEMS) + list(REPORT_ONLY):
        r = _num((ref.get('mean') or {}).get(item))
        ent = dict(reference=r)
        if r is None:
            ent['status'] = 'no_reference'
            res[item] = ent
            continue
        ent['sigma_ref'] = sigma_ref(item, ref)
        cols = {}
        for s, (v, why) in values[item].items():
            cols[s] = dict(value=v, error=None if v is None else v - r, reason=why)
        ent['sources'] = cols
        if item in ITEMS:
            cfg = ITEMS[item]
            main = cols[cfg['main']]
            if main['error'] is None:
                ent.update(status='failed', passed=False, reason=main['reason'])
            else:
                ok, lim = passes(item, main['error'], r)
                ent.update(status='judged', passed=bool(ok), line_mm=lim, near_line=bool(abs(abs(main['error']) - lim) <= 1.96 * ent['sigma_ref']),
                           extra={lab: bool(abs(main['error']) <= mm) for lab, mm in cfg['extra']})
        else:
            ent['status'] = 'report_only'
        res[item] = ent
    return res


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _err_stats(e):
    e = np.asarray([x for x in e if x is not None], float)
    if not len(e):
        return dict(n=0)
    return dict(n=int(len(e)), bias=float(e.mean()), sd=float(e.std(ddof=1)) if len(e) > 1 else None, rmse=float(np.sqrt((e ** 2).mean())), median_abs=float(np.median(np.abs(e))))


def summarize(rows):
    """rows: [{'group': .., 'items': judge_group(...)}].  Per judged item: n (groups with a reference), passed, Wilson interval, the extra-line counts, failures by reason, error
    statistics of the main and the parallel source; per report-only item the error statistics of each source."""
    out = {}
    for item in list(ITEMS) + list(REPORT_ONLY):
        ents = [r['items'][item] for r in rows if r['items'][item]['status'] != 'no_reference']
        if item in ITEMS:
            cfg = ITEMS[item]
            n = len(ents)
            k = sum(1 for e in ents if e.get('passed'))
            fails = {}
            for e in ents:
                if e['status'] == 'failed':
                    fails[e['reason']] = fails.get(e['reason'], 0) + 1
            lo, hi = wilson(k, n)
            out[item] = dict(n=n, passed=k, wilson95=[lo, hi], line=dict(abs_mm=cfg['abs_mm'], rel=cfg['rel']), failed=fails,
                             near_line=sum(1 for e in ents if e.get('near_line')),
                             extra={lab: sum(1 for e in ents if e.get('extra', {}).get(lab)) for lab, _ in cfg['extra']},
                             main=dict(source=cfg['main'], **_err_stats([e['sources'][cfg['main']]['error'] for e in ents])),
                             parallel=dict(source=cfg['parallel'], **_err_stats([e['sources'][cfg['parallel']]['error'] for e in ents])))
        else:
            out[item] = dict(n=len(ents), sources={s: _err_stats([e['sources'][s]['error'] for e in ents]) for s in REPORT_ONLY[item]})
    return out
