"""A2 on the rigid objects: relocate the edge of the SAM masks in a +-3 mm band from the image gradient of the rectified photo (0.21-0.27 mm per pixel), then read the edge offset delta of the known solids
(the same function as `sam_native_eval.py --set rigid`, poses fixed at the poses fitted to the base SAM masks).  CPU.

Variants per view:  base  the SAM mask of the 480 x 640 frame (the number of the earlier report: -0.74 mm per side with reading A)
                    base_rect  the same mask brought into the rectified frame (evaluation check: must give the same delta)
                    a2  the band relocation (linear RGB) started from the base mask;  a2_lab  the same read in Lab;  a2_dil / a2_ero  started from the mask dilated / eroded by `--start-mm` (convergence from either side of the edge);  a2_480  the a2 mask brought back to the 480 x 640 frame of the chain
                    (soft mask, 0.5 level: the form the chain can use as it is)
Delta in mm per side, negative = mask thin.  Summaries over the usable views (the base masks that took >= 1 % of the area outside the model are the shadow failures of the earlier report).

    python scripts/a2_rigid_eval.py --data <FootTriRecon-data> --out <dir> [--half-band-mm 3] [--start-mm 1.5] [--overlays]
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from b4_run_c5 import camera_from_entry  # noqa: E402
from direct_measure.edge_relocate import relocate_edge, shifted_start  # noqa: E402
from direct_measure.exact_edge import ExactEdge  # noqa: E402
from rigid_b4_eval import Sil, kind_of, offsets_at  # noqa: E402
from sam_native_frames import affine, camera_of_frame, photos_rigid, rectified, rotate_back, to_480  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
NAMES = ('base', 'base_rect', 'a2_lab', 'a2', 'a2_dil', 'a2_ero', 'a2_480')


class ExactSil(ExactEdge):
    """The `Sil` interface of `offsets_at` (signed_distance, mask) with the exact distance to the mask boundary instead of the distance transform between pixel centres."""


def mask_zip(path, key):
    return cv2.imdecode(np.frombuffer(zipfile.ZipFile(path).read(f'{key}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0


def to_rect(mask480, m480, size_wh):
    """The 480 x 640 mask in the rectified image (linear interpolation of the soft mask, 0.5 level)."""
    inv = np.linalg.inv(m480)
    return cv2.warpAffine(mask480.astype(np.float32), inv[:2], size_wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) >= 0.5


def add(sils, name, mask, pad):
    sils[name].append(Sil(mask, pad=pad))
    sils[name + '|exact'].append(ExactSil(mask))


def summary(rows, usable, names):
    out = {}
    for n in names:
        d = np.array([rows[k][n]['delta_mm'] for k in usable], float)
        lr = np.array([rows[k][n]['lr'] if rows[k][n]['lr'] is not None else np.nan for k in usable], float)
        tb = np.array([rows[k][n]['tb'] if rows[k][n]['tb'] is not None else np.nan for k in usable], float)
        out[n] = dict(n=int(len(d)), mean=float(d.mean()), median=float(np.median(d)), sd=float(d.std(ddof=1)), min=float(d.min()), max=float(d.max()), abs_median=float(np.median(np.abs(d))),
                      within_0p2=int((np.abs(d) <= 0.2).sum()), lr=float(np.nanmean(lr)), tb=float(np.nanmean(tb)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--half-band-mm', type=float, default=3.0)
    ap.add_argument('--start-mm', type=float, default=1.5)
    ap.add_argument('--prior-mm', type=float, default=1.0, help='SD of the Gaussian weight on the position of the transition (0 = none)')
    ap.add_argument('--overlays', action='store_true')
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = data / 'derived/rigid/b4_inputs'
    cams480 = json.loads((inputs / 'cameras.json').read_text())['cameras']
    info = json.loads((inputs / 'groups.json').read_text())
    fit = json.loads((data / 'derived/rigid/eval/rigid_eval_sam.json').read_text())['groups']
    photos = photos_rigid(data)
    masks_zip = data / 'derived/rigid/sam/masks_sam.zip'
    rows = {}
    for g in sorted(cams480):
        kind = kind_of(g)
        pose = fit[g]['fit']['pose']
        p = (pose[0], pose[1], np.radians(pose[2]))
        frame = info[g]['frame']
        m480 = np.array(frame['resize']['matrix'], float)
        cams_rect, sils = [], {f'{n}{c}': [] for n in NAMES for c in ('', '|exact')}
        diag = {}
        for v in VIEWS:
            img = cv2.imdecode(np.fromfile(str(photos[g][v]), np.uint8), cv2.IMREAD_COLOR)
            img = rotate_back(img, g, v, info[g].get('portrait_hypothesis'))
            rect = rectified(img, frame)
            h, w = rect.shape[:2]
            cam = camera_of_frame(cams480[g][v], m480, affine(1.0, 1.0))
            cam['width'], cam['height'] = int(w), int(h)
            cams_rect.append(camera_from_entry(cam))
            base480 = mask_zip(masks_zip, f'{g}/{v}')
            base_rect = to_rect(base480, m480, (w, h))
            add(sils, 'base', base480, 700)
            add(sils, 'base_rect', base_rect, 2100)
            diag[v] = dict()
            # scale at the object (mm per pixel of the rectified image) from the camera: depth of the object centre / focal length
            c = camera_from_entry(cam)
            centre = np.array([pose[0], pose[1], 30.0])
            mm_px = float((c.R @ centre + c.t)[2] / c.f)
            diag[v]['mm_per_px'] = mm_px
            for name, start_mm, space in (('a2_lab', 0.0, 'lab'), ('a2', 0.0, 'linear'), ('a2_dil', a.start_mm, 'linear'), ('a2_ero', -a.start_mm, 'linear')):
                start = shifted_start(base_rect, start_mm, mm_px)
                r = relocate_edge(rect, start, mm_px, half_band_mm=a.half_band_mm, space=space, prior_mm=a.prior_mm or None)
                if not r['ok']:
                    add(sils, name, start, 2100)
                    if name == 'a2':
                        add(sils, 'a2_480', base480, 700)
                    diag[v][name] = dict(ok=False, reason=r['reason'])
                    continue
                add(sils, name, r['mask'], 2100)
                sh = r['shift_px'] * mm_px
                diag[v][name] = dict(ok=True, n_ok_frac=r['n_ok'] / r['n_samples'], median_shift_mm=float(np.median(sh)), sd_shift_mm=float(np.std(sh)), contrast=r['contrast'])
                if name == 'a2':                                                    # the deployable form: the 480 x 640 frame of the chain (soft mask, 0.5 level)
                    add(sils, 'a2_480', to_480(r['mask'], frame['resize'], affine(1.0, 1.0), (0, 0, w, h), (w, h)) >= 0.5, 700)
                if a.overlays and name == 'a2':
                    ys, xs = np.nonzero(base_rect)
                    x0, x1, y0, y1 = max(xs.min() - 60, 0), min(xs.max() + 60, w), max(ys.min() - 60, 0), min(ys.max() + 60, h)
                    ov = rect[y0:y1, x0:x1].copy()
                    for m, col in ((base_rect, (0, 0, 255)), (r['mask'], (0, 255, 0))):
                        cs, _ = cv2.findContours(m[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        cv2.drawContours(ov, cs, -1, col, 1)
                    cv2.imwrite(str(out / f'overlay_{g}_{v}.png'), ov)
        res = {}
        for name in sils:
            cams = [camera_from_entry(cams480[g][v]) for v in VIEWS] if name.split('|')[0] in ('base', 'a2_480') else cams_rect
            res[name] = offsets_at(cams, sils[name], kind, p)['views']
        for v in VIEWS:
            k = f'{g}/{v}'
            rows[k] = {n: dict(delta_mm=res[n][v]['delta_mm'], spread_px=res[n][v]['spread_px'], extra_area_frac=res[n][v]['extra_area_frac'], mm_per_px=res[n][v]['mm_per_px'],
                               lr=res[n][v]['by_edge']['lr_edges']['delta_mm'], tb=res[n][v]['by_edge']['tb_edges']['delta_mm']) for n in res}
            rows[k]['diag'] = diag[v]
            rows[k]['kind'] = kind
        print(g, ' '.join(f"{n} {np.mean([res[n][v]['delta_mm'] for v in VIEWS]):+.2f}" for n in res), flush=True)
    usable = [k for k, r in rows.items() if r['base']['extra_area_frac'] < 0.01]
    names = list(sils)
    summ = dict(n_all=len(rows), n_usable=len(usable), failures=[k for k in rows if k not in usable], half_band_mm=a.half_band_mm, start_mm=a.start_mm, all_views=summary(rows, list(rows), names),
                usable=summary(rows, usable, names), by_kind={kd: summary(rows, [k for k in usable if rows[k]['kind'] == kd], names) for kd in sorted({r['kind'] for r in rows.values()})})
    (out / 'a2_rigid_eval.json').write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    L = [f'# A2 on the rigid objects: edge relocation in a +-{a.half_band_mm:g} mm band', '', f"{summ['n_usable']} / {summ['n_all']} usable views (failures: {', '.join(summ['failures'])}).  delta in mm per side, negative = mask thin.", '']
    for conv, title in (('', 'Reading A: the distance transform of the chain (`Silhouette`: distance between pixel centres, reads the distance + 0.3 - 0.5 px away from the boundary; the number of the earlier reports)'),
                        ('|exact', 'Reading B: exact distance to the mask boundary (marching squares)')):
        L += [f'**{title}**', '', '| masks | mean | median | SD | min..max | views within +-0.2 mm | left-right edges | top-bottom edges |', '|---|---|---|---|---|---|---|---|']
        for n in NAMES:
            s = summ['usable'][n + conv]
            L.append(f"| {n} | {s['mean']:+.2f} | {s['median']:+.2f} | {s['sd']:.2f} | {s['min']:+.2f}..{s['max']:+.2f} | {s['within_0p2']} / {s['n']} | {s['lr']:+.2f} | {s['tb']:+.2f} |")
        L += ['', 'By object (usable views):', '', '| object | n | ' + ' | '.join(NAMES) + ' |', '|---|---|' + '---|' * len(NAMES)]
        for kd, d in summ['by_kind'].items():
            L.append(f"| {kd} | {d['base']['n']} | " + ' | '.join(f"{d[n + conv]['mean']:+.2f}" for n in NAMES) + ' |')
        L.append('')
    (out / 'a2_rigid_eval.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
