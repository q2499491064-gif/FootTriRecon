"""Reference values from hand-held scans (A7): OBJ with texture -> S1 frame -> spec-v2.5 sizes -> 3 scans per foot -> reference value and its repeatability; hand-measured values from the table.

    process_scan(path, side, ...)        one scan: read, register to S1 (`scan_register`), delete the ground ring, keep the foot that stands on the liner strip, measure; mode='ring': no S1 (`scan_ring`)
    geometry_screen(paper_check, paper)  the paper rectangle of a ring-mode scan against the length of the paper measured in the photos: `scan_geometry_distorted` (acceptance analysis plan, section 3)
    reference_from_scans([...])          mean, SD and range of the sizes of the scans of one foot that pass the geometry screen (the mean of all scans beside it); `reference_unstable` when FL or FW range > 0.5 mm,
                                         `single_scan_reference` when one scan is left, `reference_geometry_suspect` when none passes (acceptance analysis plan, section 3)
    read_hand_table(xlsx)                the hand-measured values (3 per item): mean, SD, range, the tape reference with sigma = max(SD, 1 mm)
    read_caliper_sheet(xlsx)             the caliper / ruler values of the sheet S1 (page 7 of the table)
    scale_check(registration, ...)       block spacing in the scan against the steel-ruler values
    footprint_scan_check(fp, Vc)         the ink print must lie inside the outline of the scanned foot (gross misplacement of the print: foot moved, print not on the same spot)

The values computed here are the REFERENCE: they are kept apart from the photo results (own output directory) until the method is frozen.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .foot_measure import measure_foot
from .ink_section import remove_ground
from .scan_io import read_textured_obj
from .scan_register import register_scan

SIZE_KEYS = ('FL', 'FW', 'FWd', 'FBmax', 'BW', 'BG', 'BG_allproj', 'BH', 'IG', 'IG_GB', 'IH', 'TH', 'HPH', 'HW', 'AL', 'W50')   # W50: 2026-10-20 (extra acceptance items, `measure_foot` addendum)
LINER_X = (40.0, 170.0)                    # S1 X range of the strip between the two columns of blocks, where the measured foot stands (the liner is 118 mm wide, centred on the page)
SIDES = {'L': 'left', 'R': 'right', 'left': 'left', 'right': 'right'}
FL_FW_RANGE_LIMIT = 0.5                    # mm, reference repeatability (total plan, section 4)
GEOM_SIDE_TOL_MM = 3.0                     # a side of the paper rectangle of the scan further than this from the paper measured in the photos: the scan is distorted (plan, section 3 item 2)
GEOM_CORNER_TOL_DEG = 1.0                  # a corner of the paper rectangle further than this from 90 degrees: the same
PAPER_NOMINAL_MM = (210.0, 297.0)
PAPER_DEV_MM = (211.6, 297.6)              # the paper of the development photos (10 photo groups, 211.61 x 297.56), the reference length where the photos of the subject give none
SINGLE_SCAN_SIGMA_MM = 0.5                 # floor of the reference sigma when only one scan is left (plan, section 3 item 3)
SCALE_FLAG_MM = 0.3


# ---------------------------------------------------------------------------------------------------------------------------------------------------- one scan

def clean_scan(V, F, ground_tol=0.6, strip_x=LINER_X, min_extent=120.0):
    """Ground ring out (up-facing faces within ground_tol of Z = 0), then the connected piece of the rest that stands on the liner strip: the one with the most vertices at X within strip_x
    and below 40 mm.  Returns (Vc, Fc, info)."""
    F1 = remove_ground(V, F, 0.0, ground_tol)
    used = np.unique(F1)
    idx = -np.ones(len(V), int)
    idx[used] = np.arange(len(used))
    a, b, c = idx[F1[:, 0]], idx[F1[:, 1]], idx[F1[:, 2]]
    n, lab = connected_components(coo_matrix((np.ones(3 * len(F1)), (np.r_[a, b, c], np.r_[b, c, a])), shape=(len(used), len(used))), directed=False)
    P = V[used]
    score = np.zeros(n)
    near = (P[:, 0] >= strip_x[0]) & (P[:, 0] <= strip_x[1]) & (P[:, 2] < 40.0)
    np.add.at(score, lab[near], 1.0)
    pieces = [dict(n_vertices=int((lab == k).sum()), on_strip=int(score[k]), extent_mm=float(np.ptp(P[lab == k, :2], axis=0).max())) for k in range(n)]
    ok = [k for k in range(n) if pieces[k]['extent_mm'] >= min_extent and score[k] > 0]
    if not ok:
        return None, None, dict(ok=False, reason='no piece of the scan stands on the liner strip', pieces=sorted(pieces, key=lambda p: -p['n_vertices'])[:5])
    k = max(ok, key=lambda j: score[j])
    keep = lab[a] == k
    Fk = F1[keep]
    used_k = np.unique(Fk)
    remap = -np.ones(len(V), int)
    remap[used_k] = np.arange(len(used_k))
    Vc, Fc = V[used_k], remap[Fk]
    low = (np.abs(Vc[Fc][:, :, 2]).max(1) < 1.0)
    return Vc, Fc, dict(ok=True, n_pieces=int(n), chosen=pieces[k], faces_removed_ground=int(len(F) - len(F1)), other_pieces=[p for j, p in enumerate(pieces) if j != k and p['n_vertices'] >= 200][:5],
                        floor_remnant_faces=int(low.sum()))


PENETRATION_Q = 0.5                        # percentile of the vertex heights that stands for how far the scan sinks below the floor (the minimum is a noise point on the open edge)
PENETRATION_MM = 2.0


def measure_scan(Vc, Fc, side, footprint=None, params=None, open_params=None, penetration_q=PENETRATION_Q):
    """spec-v2.5 sizes of a cleaned scan in the S1 frame (floor Z = 0).  The scan has no sole: BG, IG, IG_GB come from the open-bottom rules (ink footprint when given, else the z_arch fallback).
    `penetration_gt_2mm` of a scan: `measure_foot` takes the lowest vertex, which on an open scan is a noise point of the open edge (a few dozen vertices below -2 mm, nearly all of them boundary
    vertices, on every blue-light scan of the trial); here the flag is judged on the `penetration_q`-th percentile of the vertex heights instead (the measurement itself does not use it: sections are cut
    at z = 0 either way).  `penetration_q=None` keeps the minimum.  The values are kept: qc.max_penetration (minimum, from `measure_foot`) and `penetration_p` (the percentile used)."""
    m = measure_foot(Vc, Fc, footedness=SIDES[side], params=params, footprint=footprint, open_bottom='auto', open_params=open_params)
    sizes = {k: float(m[k]) for k in SIZE_KEYS if k in m and m[k] is not None and np.isfinite(m[k])}
    ob = m.get('open_bottom') or {}
    flags = list(m['qc']['flags'])
    pen_p = None
    if penetration_q is not None:
        pen_p = max(0.0, -float(np.percentile(np.asarray(Vc, float)[:, 2], penetration_q)))
        flags = [f for f in flags if f != 'penetration_gt_2mm'] + (['penetration_gt_2mm'] if pen_p > PENETRATION_MM else [])
        flags.sort()
    return dict(sizes=sizes, flags=flags, penetration_p=pen_p, penetration_min=float(m['qc'].get('max_penetration', np.nan)), floor_offset=float(m['qc'].get('floor_offset', np.nan)), open_bottom={k: ob.get(k) for k in ('mesh_open_bottom', 'footprint_source', 'rule', 'sigma', 'girth_rim', 'ink_wall', 'withheld') if k in ob},
                sigma=m.get('sigma'), raw=m)


FOOTPRINT_OUTSIDE_MM = 3.0


def footprint_scan_check(fp, Vc, tol=FOOTPRINT_OUTSIDE_MM):
    """The ink print (`ink_section.Footprint`, S1 frame) against the scan (S1 frame): the print lies on the floor under the foot, so it must be inside the convex hull of the foot seen from above.
    Returns dict(outside_p99_mm, outside_max_mm, outside_frac, flag): distance of the print pixels to the hull (0 inside); flag when the 99th percentile exceeds `tol`.  A print shifted by 10 mm
    against the scan (UQ-like foot) gives 4-6 mm; it does not see shifts smaller than the margin between print and outline (5-15 mm), the ink-section rule itself is insensitive to those."""
    import cv2
    from scipy import ndimage as ndi
    from scipy.spatial import ConvexHull
    P = np.asarray(Vc, float)[:, :2]
    hull = P[ConvexHull(P).vertices]
    hm = np.zeros(fp.mask.shape, np.uint8)
    cv2.fillPoly(hm, [np.round((hull - [fp.x0, fp.y0]) / fp.res).astype(np.int32)], 1)
    d = (ndi.distance_transform_edt(hm == 0) * fp.res)[fp.mask]
    return dict(outside_p99_mm=float(np.percentile(d, 99)), outside_max_mm=float(d.max()), outside_frac=float((d > 0.3).mean()), flag=bool(np.percentile(d, 99) > tol))


def process_scan(path, side, spec=None, tiers=('color', 'holes', 'cones'), marker_xy_s1=None, footprint=None, block_offsets=None, ppm=6.0, params=None, mesh=None, mode='s1', ring=None, align_params=None):
    """One scan file -> dict(ok, sizes, flags, registration, clean, measure ...).  `mesh` takes an already read scan (tests).  mode 's1': registration to S1 (colour / holes / cones); 'ring': no S1, the ground
    plane from a ring round the foot, the ink print aligned to the foot (`scan_ring.process_scan_ring`)."""
    if mode == 'ring':
        from .scan_ring import RING_MM, process_scan_ring
        return process_scan_ring(path, side, footprint=footprint, params=params, mesh=mesh, ring=tuple(ring) if ring else RING_MM, align_params=align_params)
    if mode != 's1':
        raise ValueError(f'mode {mode!r}: s1 or ring')
    if spec is None:
        from reconstruction.marked_a4_v2.board import load_board_spec
        spec = load_board_spec()
    mesh = mesh or read_textured_obj(path)
    reg = register_scan(mesh, spec, tiers=tiers, marker_xy_s1=marker_xy_s1, ppm=ppm, block_offsets=block_offsets)
    out = dict(path=str(path), side=side, ok=False, mode='s1', attempts=reg['attempts'], registration=reg['registration'], plane={k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in reg['plane'].items()})
    if not reg['ok']:
        out['reason'] = 'registration to S1 failed: ' + '; '.join(f"{a['tier']}: {a.get('reason')}" for a in reg['attempts'])
        return out
    Vc, Fc, cinfo = clean_scan(reg['V'], mesh['F'])
    out['clean'] = cinfo
    if not cinfo['ok']:
        out['reason'] = cinfo['reason']
        return out
    m = measure_scan(Vc, Fc, side, footprint=footprint, params=params)
    if footprint is not None:
        out['footprint_check'] = footprint_scan_check(footprint, Vc)
        if out['footprint_check']['flag']:
            m['flags'] = list(m['flags']) + ['footprint_outside_foot']
    out.update(ok=True, sizes=m['sizes'], flags=m['flags'], floor_offset=m['floor_offset'], open_bottom=m['open_bottom'], sigma=m['sigma'], mesh=(Vc, Fc))
    if reg['registration'].get('tier') == 'color':
        out['s1_complete'] = bool(len(reg['registration'].get('blocks', {})) == 4)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------- one foot

def paper_reference(photo_lengths=None, tol=GEOM_SIDE_TOL_MM):
    """The (short, long) length of the paper the geometry screen holds the scans to: the lengths measured in the photos (`photo_lengths`: one or two numbers, None skipped; each is the short or the long one by
    which A4 length it is nearer to, and is used only within `tol` of A4 as printed), the paper of the development photos (`PAPER_DEV_MM`) for the one that has none.  Returns ((short, long), source {'short', 'long':
    'photo' / 'dev_default'}).  A4 as printed is not the default: the paper in use is 1.6 mm wider and 0.6 mm longer than 210 x 297."""
    dims = dict(zip(('short', 'long'), PAPER_DEV_MM))
    nominal = dict(zip(('short', 'long'), PAPER_NOMINAL_MM))
    src = dict(short='dev_default', long='dev_default')
    for x in photo_lengths or ():
        if x is None or not np.isfinite(x):
            continue
        name = 'short' if abs(x - nominal['short']) <= abs(x - nominal['long']) else 'long'
        if abs(x - nominal[name]) <= tol and src[name] == 'dev_default':
            dims[name], src[name] = float(x), 'photo'
    return (dims['short'], dims['long']), src


def geometry_screen(paper_check, paper_mm=PAPER_DEV_MM, source=None, side_tol=GEOM_SIDE_TOL_MM, corner_tol=GEOM_CORNER_TOL_DEG):
    """The geometry validity screen of a hand-held scan (acceptance analysis plan, section 3 item 2): the paper is a rigid ruler, so the paper rectangle of the scan (`scan_ring.paper_check`, four line fits)
    must have its sides within `side_tol` of the paper length measured in the photos and its corners within `corner_tol` of 90 degrees, else `scan_geometry_distorted` and the scan does not enter the main reference.
    Judged on what the fits give: at least three sides found (`n_edges`), every side between two found corners, every found corner.  Fewer than three sides: not checked (`passed` False, `distorted` False, reason
    `sheet_check_unavailable`): a scan whose geometry cannot be verified does not pass.  No sizes of the foot in the result, paper numbers only.
    Returns dict(applies, checked, passed, distorted, reasons, max_side_dev_mm, max_corner_dev_deg, paper_reference_mm, paper_reference_source, side_tol_mm, corner_tol_deg)."""
    out = dict(applies=True, checked=False, passed=False, distorted=False, reasons=[], max_side_dev_mm=None, max_corner_dev_deg=None, paper_reference_mm=[float(x) for x in paper_mm],
               paper_reference_source=source, side_tol_mm=float(side_tol), corner_tol_deg=float(corner_tol))
    pc = paper_check or {}
    if not pc.get('ok') or (pc.get('n_edges') or 0) < 3:
        out['reasons'].append('sheet_check_unavailable')
        return out
    sides = [x for x in (pc.get('sides_mm') or []) if x is not None]
    corners = [a for a in (pc.get('corner_deg') or []) if a is not None]
    if not corners:
        out['reasons'].append('sheet_check_unavailable')
        return out
    out['checked'] = True
    if sides:
        out['max_side_dev_mm'] = float(max(min(abs(x - ref) for ref in paper_mm) for x in sides))
    out['max_corner_dev_deg'] = float(max(abs(a - 90.0) for a in corners))
    if out['max_side_dev_mm'] is not None and out['max_side_dev_mm'] > side_tol:
        out['reasons'].append('side_deviates_gt_3mm_from_paper')
    if out['max_corner_dev_deg'] > corner_tol:
        out['reasons'].append('corner_off_90_gt_1deg')
    out['distorted'] = bool(out['reasons'])
    out['passed'] = not out['distorted']
    return out


def passes_geometry(r):
    """A scan result enters the main reference unless its geometry screen applies and is not passed (the S1-registered scans have their own scale check)."""
    g = r.get('geometry_screen')
    return g is None or not g.get('applies', True) or bool(g.get('passed'))


def _stats(results, keys):
    """n, mean, sd (n - 1), range, n_per_size of the sizes over `results`."""
    out = dict(n=len(results), mean={}, sd={}, range={}, n_per_size={})
    for k in keys:
        v = np.array([r['sizes'][k] for r in results if k in r['sizes']], float)
        if len(v):
            out['mean'][k] = float(v.mean())
            out['n_per_size'][k] = int(len(v))
        if len(v) >= 2:
            out['sd'][k] = float(v.std(ddof=1))
            out['range'][k] = float(v.max() - v.min())
    return out


def _unstable(stats, n):
    return [k for k in ('FL', 'FW') if n >= 2 and stats['range'].get(k, 0.0) > FL_FW_RANGE_LIMIT]


def reference_from_scans(results, keys=SIZE_KEYS, min_scans=3):
    """Mean / SD (n - 1) / range of every size over the scans that worked and pass the geometry screen (`geometry_screen`; scans without a screen pass), the mean of all scans that worked beside it, and the flags
    of the reference (acceptance analysis plan, section 3): `fewer_than_3_scans` (scans that worked), `reference_unstable` (FL or FW range of the main set above 0.5 mm; needs two scans), `single_scan_reference`
    (one scan is the main set: no self-assessed repeatability, `sigma_ref` per size = the larger of the SD of all scans and 0.5 mm), `reference_geometry_suspect` (none passes: the main set is all scans).
    Returns dict(n, n_main, n_requested, mean, sd, range, n_per_size, flags, unstable_codes, main_set 'screened' / 'all', n_screened_out, screened_out, all_scans (n, mean, sd, range, n_per_size, unstable_codes), sigma_ref)."""
    good = [r for r in results if r.get('ok')]
    passed = [r for r in good if passes_geometry(r)]
    main = passed if passed else good
    out = dict(n_requested=len(results), flags=[])
    out.update(_stats(main, keys))
    allst = _stats(good, keys)
    allst['unstable_codes'] = _unstable(allst, len(good))
    out.update(main_set='screened' if passed else 'all', n_screened_out=len(good) - len(passed), screened_out=[r.get('file') for r in good if not passes_geometry(r)], all_scans=allst)
    out['n'], out['n_main'] = len(good), len(main)                   # n: scans that worked; n_main: scans of the main set (mean, sd, range, n_per_size are over those)
    if len(good) < min_scans:
        out['flags'].append('fewer_than_3_scans')
    out['unstable_codes'] = _unstable(out, len(main))               # which sizes are over the limit (codes only, no values)
    if out['unstable_codes']:
        out['flags'].append('reference_unstable')
    if good and not passed:
        out['flags'].append('reference_geometry_suspect')
    if len(main) == 1:
        out['flags'].append('single_scan_reference')
        out['sigma_ref'] = {k: float(max(allst['sd'].get(k, 0.0), SINGLE_SCAN_SIGMA_MM)) for k in out['mean']}
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------- hand measurements and the sheet

RANGE_LIMIT = {'IG': 3.0, 'IG_GB': 3.0, 'BG': 3.0}                                           # table page 4: red when the range exceeds this; the other items 2 mm
TAPE_ITEMS = ('IG', 'IG_GB')                                                                 # the reference of these two is the tape
SIGMA_TAPE_MIN = 1.0


def read_hand_table(path):
    """Page 4 (手测记录) of the measurement table -> {(subject, side): {code: dict(values, n, mean, sd, range, retake, sigma_ref)}}.  Cells that are empty or not numbers are skipped; the mean, SD and
    range are computed here (the sheet's own columns are formulas)."""
    import openpyxl
    ws = openpyxl.load_workbook(path, data_only=True)['4_手测记录']
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        pid, side, code = row[0], row[1], row[2]
        if not pid or not side or not code:
            continue
        vals = []
        for x in row[4:7]:
            try:
                vals.append(float(x))
            except (TypeError, ValueError):
                pass
        if not vals:
            continue
        v = np.array(vals)
        rec = dict(values=vals, n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else float('nan'), range=float(v.max() - v.min()) if len(v) > 1 else 0.0)
        rec['retake'] = bool(rec['range'] > RANGE_LIMIT.get(code, 2.0))
        if code in TAPE_ITEMS:
            rec['sigma_ref'] = float(max(rec['sd'] if np.isfinite(rec['sd']) else 0.0, SIGMA_TAPE_MIN))
        out.setdefault((str(pid), str(side)), {})[str(code)] = rec
    return out


def read_caliper_sheet(path):
    """Page 7 (标定纸核对): {label: dict(design, mean)} for the lines with readings (mean of the two readings)."""
    import openpyxl
    ws = openpyxl.load_workbook(path, data_only=True)['7_标定纸核对']
    out = {}
    for row in ws.iter_rows(min_row=12, max_row=40, values_only=True):
        label, design, r1, r2 = row[0], row[1], row[2], row[3]
        vals = []
        for x in (r1, r2):
            try:
                vals.append(float(x))
            except (TypeError, ValueError):
                pass
        if label and vals:
            try:
                d = float(design)
            except (TypeError, ValueError):
                d = float('nan')
            out[str(label)] = dict(design=d, mean=float(np.mean(vals)), n=len(vals))
    return out


def spacing_from_sheet(sheet):
    """(horizontal, vertical) block spacing in mm from the steel-ruler lines of the sheet (design 150 / 237 when a line is missing)."""
    sx = next((v['mean'] for k, v in sheet.items() if '左上方块左边缘' in k), 150.0)
    sy = next((v['mean'] for k, v in sheet.items() if '左上方块上边缘' in k), 237.0)
    return sx, sy


def scale_check(registration, spacing=(150.0, 237.0)):
    """Block spacing of the scan (distances between the centroids of the detected landmarks of the four blocks, in the scan's own scale) against the steel-ruler values: deviation in mm of each direction.
    Needs the colour tier with the four blocks.  A deviation above SCALE_FLAG_MM is flagged (acceptance analysis plan, section 3, item 4)."""
    b = (registration or {}).get('blocks') or {}
    if len(b) < 4:
        return dict(ok=False, reason='fewer than four blocks detected')
    c = {k: np.array(v['centroid_scan']) for k, v in b.items()}
    dx = np.mean([np.linalg.norm(c['TR'] - c['TL']), np.linalg.norm(c['BR'] - c['BL'])])
    dy = np.mean([np.linalg.norm(c['BL'] - c['TL']), np.linalg.norm(c['BR'] - c['TR'])])
    dev = (float(dx - spacing[0]), float(dy - spacing[1]))
    return dict(ok=True, scan_mm=(float(dx), float(dy)), ruler_mm=tuple(spacing), dev_mm=dev, flag=bool(max(abs(dev[0]), abs(dev[1])) > SCALE_FLAG_MM))
