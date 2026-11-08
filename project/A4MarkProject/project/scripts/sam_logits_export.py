"""SAM logits of the candidate that became the mask, for `sam_threshold_calibrate.py`.  Needs the GPU and the SAM 2.1 checkpoint (local machine).

The foot chain's SAM step (`segment_sam_leg.segment_leg`) is run unchanged - same prompts, same candidate rule, same `clean`, same paper filter - with the predictor wrapped by `LogitsRecorder`, which asks SAM for the
logits (`predict(..., return_logits=True)`), hands the thresholded masks (`logit > 0`, SAM's own rule) to the chain and keeps the logits.  After each view the logits of the selected candidate go to the output:

    logits_480.zip   <group>/<view>.npy   float16, the frame SAM saw (480 x 640 for the foot sets and the rigid objects), the selected candidate, before `clean` and the paper filter
    selected.json    {<group>/<view>: {index, score}}
    masks_check.zip  the masks this run exported (same files as `masks_sam_leg.zip` / `masks_sam.zip`): compare with the stored masks; they must be identical (the run is deterministic on one machine),
                     otherwise the calibration would work on other masks than the chain used (`sam_threshold_calibrate.py check` also compares `logit > 0` with the stored masks)

    python scripts/sam_logits_export.py c5    --b4-inputs <data>/derived/<set>/b4_inputs --runs <chain runs of the set> --output <dir> [--box-margin 0.5]      # C5, P01, P02: as `segment_sam_leg.py c5`
    python scripts/sam_logits_export.py rigid --prep <data>/derived/rigid/b4_inputs --coarse <folder of masks_coarse.zip> --output <dir>                       # as `rigid_b4_masks.py sam`

The two commands copy the loops of `segment_sam_leg.run_c5` and `rigid_b4_masks.run_sam` (check them against the version that made the stored masks: same `--box-margin`, same `MIN_COVERAGE` for the rigid objects).
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

VIEWS = ('top', 'medial', 'lateral')


class LogitsRecorder:
    """Wraps a SAM image predictor: `predict` returns the thresholded masks as before and keeps the logits of the last call in `last` (n candidates x H x W, float32)."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.last = None

    def __getattr__(self, name):
        return getattr(self.predictor, name)

    def predict(self, *args, **kwargs):
        kwargs['return_logits'] = True
        logits, scores, low_res = self.predictor.predict(*args, **kwargs)
        self.last = np.asarray(logits, np.float32)
        return self.last > getattr(self.predictor, 'mask_threshold', 0.0), scores, low_res


class LogitsSink:
    def __init__(self, folder, mask_zip_name):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.logits = zipfile.ZipFile(self.folder / 'logits_480.zip', 'w', zipfile.ZIP_STORED)
        self.masks = zipfile.ZipFile(self.folder / 'masks_check.zip', 'w', zipfile.ZIP_DEFLATED)
        self.selected = {}
        self.mask_zip_name = mask_zip_name

    def add(self, key, recorder, info, exported):
        if recorder.last is not None and info is not None and 'index' in info:
            buf = io.BytesIO()
            np.save(buf, recorder.last[info['index']].astype(np.float16))
            self.logits.writestr(f'{key}.npy', buf.getvalue())
            self.selected[key] = dict(index=int(info['index']), score=float(info['score']))
        recorder.last = None
        self.masks.writestr(f'{key}.png', cv2.imencode('.png', exported.astype(np.uint8) * 255)[1].tobytes())

    def close(self):
        self.logits.close()
        self.masks.close()
        (self.folder / 'selected.json').write_text(json.dumps(self.selected, indent=1))


def run_c5(a):
    import segment_sam_leg as ssl
    from reconstruction.foot_seg.sam_wrapper import load_sam2
    groups = json.loads((a.b4_inputs / 'groups.json').read_text())
    cameras = json.loads((a.b4_inputs / 'cameras.json').read_text())['cameras']
    focus_zip = zipfile.ZipFile(a.b4_inputs / 'masks_focus.zip')
    predictor = LogitsRecorder(load_sam2(a.checkpoint or ssl.CHECKPOINT, device='cuda'))
    sink = LogitsSink(a.output, 'masks_sam_leg.zip')
    for group in sorted(groups):
        run = a.runs / group.replace('/', '__')
        for view in VIEWS:
            rgb = cv2.cvtColor(cv2.imread(str(run / 'base/focus_runtime/prediction' / view / 'rgb.png')), cv2.COLOR_BGR2RGB)
            focus = ssl.read_png_mask(focus_zip.read(f'{group}/{view}.png'))
            mask, info = ssl.segment_leg(predictor, rgb, focus, a.box_margin)
            if mask is not None:
                mask, _ = ssl.remove_paper(mask, focus, rgb, ssl.paper_polygon_mask(cameras[group][view], (focus.shape[1], focus.shape[0])))
            sink.add(f'{group}/{view}', predictor, info, np.zeros_like(focus) if mask is None else mask)
        print(group, flush=True)
    sink.close()


def run_rigid(a):
    import rigid_b4_masks as rbm
    import segment_sam_leg as ssl
    from reconstruction.foot_seg.sam_wrapper import load_sam2
    ssl.MIN_COVERAGE = rbm.MIN_COVERAGE
    coarse_zip = zipfile.ZipFile(a.coarse / 'masks_coarse.zip')
    predictor = LogitsRecorder(load_sam2(a.checkpoint or ssl.CHECKPOINT, device='cuda'))
    sink = LogitsSink(a.output, 'masks_sam.zip')
    for g, v, rgb, cam in rbm.load_frames(a.prep):
        coarse = cv2.imdecode(np.frombuffer(coarse_zip.read(f'{g}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        mask, info = ssl.segment_leg(predictor, rgb, coarse, a.box_margin)
        if mask is not None:
            mask, _ = ssl.remove_paper(mask, coarse, rgb, ssl.paper_polygon_mask(cam, (rgb.shape[1], rgb.shape[0])))
        sink.add(f'{g}/{v}', predictor, info, np.zeros_like(coarse) if mask is None else mask)
        print(g, v, flush=True)
    sink.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('c5', 'rigid'):
        p = sub.add_parser(name)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--checkpoint', type=Path, default=None)
        p.add_argument('--box-margin', type=float, default=0.5)
        if name == 'c5':
            p.add_argument('--b4-inputs', type=Path, required=True)
            p.add_argument('--runs', type=Path, required=True)
        else:
            p.add_argument('--prep', type=Path, required=True)
            p.add_argument('--coarse', type=Path, required=True)
    a = ap.parse_args()
    {'c5': run_c5, 'rigid': run_rigid}[a.cmd](a)


if __name__ == '__main__':
    main()
