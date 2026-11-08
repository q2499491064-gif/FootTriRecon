"""Registration of the scans of one foot to the photo world (S1) by the paper sheet, for the edge bias b (acceptance analysis plan, section 5 item 4): `measurement.sheet_registration`.

    python scripts/s1_from_sheet.py --subject P01 --side L --scans a.obj b.obj c.obj --cameras cameras.json --out <dir> [--foot-axis X Y [--foot-axis-alongside X Y] [--axis-frame sheet|board] | --axis-json foot_axis_s1.json --axis-set set1] [--reference-mesh chain.obj [--reference-mesh-units mm]] [--footprint photo.jpg --intrinsics intr.json] [--ring NEAR FAR] [--complete-with photo|nominal]
    python scripts/s1_from_sheet.py ... --locked-group people2/leftfoot/leftfoot2 --data <FootTriRecon-data>          # cameras of a development group from the locked B2 products

cameras.json: {"views": [{"image": "<photo path>", "K": [[...]], "dist": [k1, k2, p1, p2], "rvec": [...], "tvec": [...]}, ...]}, the B2 camera of each photo in the board frame (x right, y down, z away from the
camera; rvec / tvec board -> camera, mm), the image the pose belongs to.  Without cameras the page layout of the PDF is used (1 mm of print offset counted).

Per scan (ring mode, `scan_ring.process_scan_ring`): the paper rectangle of the scan, the paper rectangle of the photos, the rigid motion scan frame -> S1 (p_S1 = R p + t), the ink alignment alongside when a
footprint photo is given, their disagreement over the foot, and whether there is a b (False when the sheet gate fails and there is no ink, when the end of the sheet cannot be decided, or when sheet and ink are more
than 3 mm apart), how a side missing in the scan was completed (default: the sheet length measured in the photos, the nominal A4 length alongside as the comparison; nominal where the photos give no length) and the
SD of the registration over the foot (statistical part from the residuals of the fitted sides and the completion difference, in quadrature with the 0.5 mm systematic floor).  The end of the sheet: the ink alignment when there is one, else --foot-axis (unit vector heel to toe as the photos see it: the heel-to-toe of the fitted mesh, the primary value; within 60 degrees of
one of the two candidate ends, else no registration).  Frames: S1 of the registration is X right, **Y up the page** (origin top left); the cameras and `foot_axis_s1.json` are in the board frame, x right, **y down**.  --axis-json
turns the vectors of the file into S1 ((x, y) -> (x, -y); a set that says `"frame": "sheet"` is taken as it is); --foot-axis / --foot-axis-alongside are S1 as given unless `--axis-frame board` (then turned the same way).  --foot-axis-alongside (the B4 landmark vector) never decides: a scan whose end it contradicts carries `foot_axis_alongside_disagrees` and is listed apart.
--axis-json / --axis-set read both from the `foot_axis_s1.json` of a photo comparison (`heel_to_toe_S1`, `heel_to_toe_S1_from_b4_landmarks` of one set; --foot-axis overrides).  --reference-b4 (the record of the group from `scripts/b4_reference_foot.py`: the B4 visual hull of the same photos, the area centroid and principal axis of its footprint) and --reference-mesh (the selected chain mesh of the same
photos, A4-centre world, mm or m) switch on the plausibility check of every registration.  Against the B4 hull (scan and hull described the same way, area centroid and principal axis of the footprint below 30 mm): the centroid of the registered scan within 6.7 mm across and 20.9 mm along the
reference axis and its principal axis within 5 degrees, all three (the limits are measured on Foot3D, `scripts/hull_centroid_offset.py`); the chain mesh is used only where the hull is not reliable (or its axis is more than 90 degrees from the mesh), within 20 mm and 30 degrees; with neither usable the check
cannot be made and fails.  A registration that fails is rejected (`registration_implausible_vs_reference`, no b; `plausibility` and `rejected` say why).  A sheet registration whose SD
is above 1.5 mm has `b_allowed` False (`registration_sd_gt_1_5mm`).  This script sees one photo group: whether the foot has b is decided over all its groups by `scripts/b_foot_decision.py` (any group failed, or no group passed against the B4 hull: no b).  Writes <out>/<subject>_<side>_registration.json; no
size is computed into it or printed.  Sealed subjects (P03) write to <out>/sealed_phase2/.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from measurement import scan_reference as sref  # noqa: E402
from measurement import sheet_registration as shr  # noqa: E402
import scan_reference as cli  # noqa: E402
import photo_sheet_edges_check as pse  # noqa: E402


def load_views(cameras_json):
    spec = json.load(open(cameras_json))
    views = []
    for v in spec['views']:
        im = cv2.imread(v['image'], cv2.IMREAD_COLOR)
        if im is None:
            raise SystemExit(f"photo {v['image']} cannot be read")
        views.append(dict(image=im, K=np.array(v['K'], float), dist=np.array(v['dist'], float), rvec=np.array(v['rvec'], float), tvec=np.array(v['tvec'], float)))
    return views


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def to_sheet_axis(v, frame):
    """A heel-to-toe vector given in `frame` ('board': x right, y down, as the cameras and `foot_axis_s1.json`; 'sheet': S1 of the registration, X right, Y up) as a unit vector in S1."""
    if frame not in ('board', 'sheet'):
        raise SystemExit(f"axis frame {frame!r}: 'board' or 'sheet'")
    v = unit(v)
    return unit(shr.board_to_sheet_direction(v)) if frame == 'board' else v


def load_axes(path, name):
    """(primary, alongside) unit vectors heel to toe **in S1 of the registration (X right, Y up)** of one set of a `foot_axis_s1.json`: the fitted mesh (`heel_to_toe_S1`) and the B4 landmark vector (None where the file has
    none).  The vectors of that file are in the board frame of the cameras (x right, y down; README of the photo comparison) and are turned into S1 here, unless the set says `"frame": "sheet"`."""
    spec = json.load(open(path, encoding='utf-8'))
    if name not in spec:
        raise SystemExit(f'{path} has no set {name!r} (it has {sorted(spec)})')
    e = spec[name]
    frame = e.get('frame', 'board')
    alongside = e.get('heel_to_toe_S1_from_b4_landmarks')
    return to_sheet_axis(e['heel_to_toe_S1'], frame), (None if alongside is None else to_sheet_axis(alongside, frame))


def load_reference_foot(path, side, units='mm'):
    """The reference foot of the plausibility check (`measurement.sheet_registration.reference_foot_from_mesh`) from a chain mesh OBJ in the A4-centre world."""
    from measurement.b4_axis_check import prepare_mesh
    from measurement.objio import load_obj
    V, F = load_obj(path)
    return shr.reference_foot_from_mesh(prepare_mesh(V, units), F, side)


def load_reference_b4(path):
    """The B4 hull reference (`scripts/b4_reference_foot.py`, schema `b4_reference_foot/1`) of one group: dict(kind 'b4_hull', centroid, heel_to_toe in S1, reliable, reasons, ...)."""
    rec = json.load(open(path, encoding='utf-8'))
    if rec.get('schema') != 'b4_reference_foot/1':
        raise SystemExit(f"{path} is not a b4_reference_foot/1 record (scripts/b4_reference_foot.py)")
    return rec


def run(subject, side, scans, views=None, foot_axis=None, footprint_photo=None, intrinsics=None, ring=None, complete_with='photo', foot_axis_alongside=None, reference_foot=None):
    from reconstruction.marked_a4_v2.board import load_board_spec
    spec = load_board_spec()
    fp, _, finfo = cli.footprint_and_markers(footprint_photo, spec, intrinsics, (), None)
    photo = shr.detect_photo_sheet(views) if views else None
    out = dict(subject=subject, side=side, footprint=dict(ok=finfo['ok'], reason=finfo.get('reason')), photo_sheet=None, scans=[],
               foot_axis=dict(primary=None if foot_axis is None else [float(x) for x in foot_axis], alongside=None if foot_axis_alongside is None else [float(x) for x in foot_axis_alongside], frame='S1: X right, Y up'),
               reference_foot=reference_foot)
    if photo is not None:
        out['photo_sheet'] = dict(ok=photo['ok'], n_edges=photo['n_edges'], residual_mm=photo['residual_mm'], per_side=photo['per_side'], centre=[float(x) for x in photo['pose']['centre']] if photo['ok'] else None,
                                  lengths_mm=({k: (None if v is None else float(v)) for k, v in photo['pose']['lengths_mm'].items()} if photo['ok'] else None))
    for p in scans:
        r = sref.process_scan(p, side, footprint=fp, mode='ring', ring=ring)
        row = dict(file=Path(p).name, ok=bool(r.get('ok')), reason=r.get('reason'), flags=sorted(set(r.get('flags') or [])))
        pc = r.get('paper_check') or {}
        row['sheet_check'] = {k: pc.get(k) for k in ('ok', 'rect_mm', 'dev_mm', 'sides_mm', 'corner_deg', 'n_edges', 'residual_mm', 'gate') if k in pc}
        if r.get('ok') or r.get('paper_check'):
            if r.get('ok'):
                reg = shr.register_scan(r, photo_sheet=photo, foot_axis_s1=foot_axis, complete_with=complete_with, foot_axis_alongside_s1=foot_axis_alongside, reference_foot_s1=reference_foot)
                row['registration'] = {k: reg[k] for k in ('ok', 'method', 'R', 't', 'b_allowed', 'reasons', 'flags', 'sheet', 'ink', 'disagreement', 'completion', 'registration_sd', 'print_offset_mm', 'plausibility', 'rejected') if k in reg}
        out['scans'].append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--subject', required=True)
    ap.add_argument('--side', required=True, choices=['L', 'R'])
    ap.add_argument('--scans', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cameras')
    ap.add_argument('--locked-group')
    ap.add_argument('--data')
    ap.add_argument('--foot-axis', nargs=2, type=float, metavar=('X', 'Y'))
    ap.add_argument('--foot-axis-alongside', nargs=2, type=float, metavar=('X', 'Y'))
    ap.add_argument('--axis-frame', choices=['sheet', 'board'], default='sheet', help="frame of --foot-axis / --foot-axis-alongside: 'sheet' = S1 of the registration, X right, Y up the page (default); 'board' = x right, y down (the cameras, foot_axis_s1.json)")
    ap.add_argument('--axis-json', help='foot_axis_s1.json of a photo comparison: its vectors are in the board frame (x right, y down) and are turned into S1 (a set with "frame": "sheet" is taken as it is)')
    ap.add_argument('--axis-set')
    ap.add_argument('--reference-b4', help='record of the group from scripts/b4_reference_foot.py (B4 visual hull of the same photos): plausibility check of every registration (footprint centroid within 6.7 mm across and 20.9 mm along the footprint axis, principal axes within 5 degrees; `scripts/b_foot_decision.py` then decides per foot)')
    ap.add_argument('--reference-mesh', help='selected chain mesh (OBJ, A4-centre world of the chain) of the same photos: the reference where the B4 hull is not reliable (centroid within 20 mm, heel-to-toe within 30 degrees)')
    ap.add_argument('--reference-mesh-units', choices=['mm', 'm'], default='mm')
    ap.add_argument('--footprint')
    ap.add_argument('--intrinsics')
    ap.add_argument('--ring', nargs=2, type=float, metavar=('NEAR', 'FAR'))
    ap.add_argument('--complete-with', choices=['photo', 'nominal'], default='photo')
    a = ap.parse_args(argv)
    views = None
    if a.cameras:
        views = load_views(a.cameras)
    elif a.locked_group:
        cams, _ = pse.load_cameras(a.data, a.locked_group)
        views = list(pse.group_views(a.data, a.locked_group, cams).values())
    axis, alongside = None, None
    if a.axis_json:
        if not a.axis_set:
            raise SystemExit('--axis-json needs --axis-set')
        axis, alongside = load_axes(a.axis_json, a.axis_set)
    if a.foot_axis:
        axis = to_sheet_axis(a.foot_axis, a.axis_frame)
    if a.foot_axis_alongside:
        alongside = to_sheet_axis(a.foot_axis_alongside, a.axis_frame)
    mesh_ref = load_reference_foot(a.reference_mesh, a.side, a.reference_mesh_units) if a.reference_mesh else None
    b4_ref = load_reference_b4(a.reference_b4) if a.reference_b4 else None
    reference = shr.choose_reference(b4_ref, mesh_ref) if (b4_ref is not None or mesh_ref is not None) else None
    res = run(a.subject, a.side, a.scans, views, axis, a.footprint, cli.load_intrinsics(a.intrinsics), a.ring, a.complete_with, alongside, reference)
    sealed = a.subject.lower() in [x.lower() for x in cli.SEALED_SUBJECTS]
    out = Path(a.out) / cli.SEALED_DIR if sealed else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(cli.jsonable(res), indent=1, ensure_ascii=False)
    (out / f'{a.subject}_{a.side}_registration.json').write_text(text, encoding='utf-8')
    print(text)
    return res


if __name__ == '__main__':
    main()
