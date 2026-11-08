"""Information-free control for `sam_native_eval.py`: the current SAM masks of the 480 x 640 frame carried into the new frame by linear interpolation of the mask (level 0.5) instead of a new SAM run.

It has the folder layout of `segment_sam_native.py` (`masks_hi.zip`, `masks_480.zip`, `frames_hi.json`, `cameras_hi.json`), so `sam_native_eval.py` runs on it unchanged.  Whatever the evaluation
shows on this control (edge offset, B4 FL / FW changes) is the effect of the new frame, camera and mask representation alone: no new information about the edge.  A real SAM run has to
be judged against this floor, not against zero.

    python scripts/sam_native_control.py --data <FootTriRecon-data> --set rigid|c5 --mode native|crop --output <dir>
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sam_native_frames as snf  # noqa: E402


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--set', choices=sorted(snf.DEFAULTS), required=True)
    ap.add_argument('--mode', choices=('native', 'crop'), default='native')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--inputs', default=None)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    inputs = a.data / (a.inputs or snf.DEFAULTS[a.set]['inputs'])
    base = zipfile.ZipFile(a.data / 'derived/rigid/sam/masks_sam.zip') if a.set == 'rigid' else zipfile.ZipFile(inputs / 'masks_sam_leg.zip')
    zhi = zipfile.ZipFile(a.output / 'masks_hi.zip', 'w', zipfile.ZIP_DEFLATED)
    z480 = zipfile.ZipFile(a.output / 'masks_480.zip', 'w', zipfile.ZIP_DEFLATED)
    info, cams = {}, {}
    for r in snf.iterate(a.data, a.set, a.mode, a.inputs):
        g, v = r['group'], r['view']
        m = snf.read_mask(base, f'{g}/{v}.png').astype(np.float32)
        size = (r['frame'].shape[1], r['frame'].shape[0])
        new = cv2.warpAffine(m, (r['A'] @ np.linalg.inv(r['m480']))[:2], size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) >= 0.5
        soft = snf.to_480(new, r['resize'], r['A'], r['window'], r['rect_wh'])
        zhi.writestr(f'{g}/{v}.png', cv2.imencode('.png', new.astype(np.uint8) * 255)[1].tobytes())
        z480.writestr(f'{g}/{v}.png', cv2.imencode('.png', (soft >= 0.5).astype(np.uint8) * 255)[1].tobytes())
        cams.setdefault(g, {})[v] = r['camera']
        info[f'{g}/{v}'] = dict(size_wh=list(size), A=r['A'].tolist(), window=list(r['window']), rect_wh=list(r['rect_wh']), score=None, control=True)
    zhi.close()
    z480.close()
    (a.output / 'frames_hi.json').write_text(json.dumps(info, indent=1))
    (a.output / 'cameras_hi.json').write_text(json.dumps(dict(convention='OpenCV; K of the new frame', cameras=cams)))


if __name__ == '__main__':
    main()
