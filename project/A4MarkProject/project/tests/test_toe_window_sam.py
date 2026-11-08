"""Toe-window SAM of D12 v3 step 2 (scripts/topview/toe_window_sam.py) with a stand-in predictor: a base mask whose hallux - second toe cleft is filled is replaced in the toe zone by the
candidate that keeps the eroded base mask without leaking (the cleft opens, D12 comes back, nothing behind the toe zone changes); a leaking candidate with the higher score is passed over;
no admissible candidate keeps the base mask (`toe_window_fallback`); the Foot3D guard counts."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'topview'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import toe_window_sam as W  # noqa: E402
from test_acceptance_forefoot_items import FL, A, block_foot, top_camera  # noqa: E402


class Stand:
    """SAM stand-in: candidates [everything (leak, best score), the dark pixels of the crop (the foot), nothing]."""

    def __init__(self, good=True):
        self.good = good

    def set_image(self, rgb):
        self.rgb = rgb

    def predict(self, point_coords, point_labels, box, multimask_output):
        foot = self.rgb[..., 0] < 128
        cands = [np.ones_like(foot), foot if self.good else np.ones_like(foot), np.zeros_like(foot)]
        return np.array(cands), np.array([0.99, 0.9, 0.5]), None


def setting():
    cam = top_camera(6.0)
    true = A.render_mask(*block_foot(), cam) > 0
    filled = A.render_mask(*block_foot(merged=True), cam) > 0
    img = np.full(true.shape + (3,), 235, np.uint8)
    img[true] = 60
    frame = (np.array([0.0, 0.0]), np.array([0.0, 1.0]), FL)
    return cam, true, filled, img, frame


def test_the_window_opens_the_filled_cleft_and_keeps_the_rest():
    cam, true, filled, img, frame = setting()
    out, rec = W.toe_window(img, filled, cam, frame, 1, Stand(), 15.0)
    assert rec['flags'] == [] and rec['chosen'] == 1 and not rec['candidates'][0]['ok']                 # the leaking candidate with the higher score is passed over
    d_true = A.items_of_mask(true.astype(np.uint8) * 255, cam, frame, 15.0, 1)['D12']
    d_filled = A.items_of_mask(filled.astype(np.uint8) * 255, cam, frame, 15.0, 1)['D12']
    d_out = A.items_of_mask(out.astype(np.uint8) * 255, cam, frame, 15.0, 1)['D12']
    assert abs(d_out - d_true) < 0.3 and abs(d_filled - d_true) > 3.0                                    # the third toe no longer passes for the second
    ys, xs = np.nonzero(true | filled)
    s = W.s_of_pixels(np.c_[xs, ys], cam, frame, 1, 15.0)
    behind = np.zeros_like(true)
    behind[ys[s < W.MERGE_S0 * FL], xs[s < W.MERGE_S0 * FL]] = True
    assert (out[behind] == filled[behind]).all() and rec['removed_px'] > 0


def test_no_admissible_candidate_keeps_the_base_mask():
    cam, true, filled, img, frame = setting()
    out, rec = W.toe_window(img, filled, cam, frame, 1, Stand(good=False), 15.0)
    assert rec['flags'] == ['toe_window_fallback'] and (out == filled).all()


def test_guard_counts():
    def run(d12, tips):
        return dict(D12=d12, toe_peaks=[dict(t=10.0 * k, s=200.0 - k) for k in range(tips)], flags=[], outline=[])
    recs = [dict(sid=f'c{k}', truth=run(3.0, 2), runs={'gt_render|z15': run(3.0, 2), 'sam|z15': run(3.5, 2)}) for k in range(6)]
    recs += [dict(sid='nv', truth=run(3.0, 2), runs={'gt_render|z15': run(3.0, 2), 'sam|z15': run(float('nan'), 1)}),
             dict(sid='ns', truth=run(3.0, 1), runs={'gt_render|z15': run(float('nan'), 1), 'sam|z15': run(3.0, 2)}),
             dict(sid='0045', truth=run(3.0, 2), runs={'gt_render|z15': run(3.0, 2), 'sam|z15': run(30.0, 2)})]
    g = W.guard(recs, exclude=('0045',))
    assert g['scorable'] == 7 and g['within_2mm'] == 6 and g['no_value'] == 1 and g['misidentified'] == 0 and g['passed']


def test_pairs_driver_writes_masks_and_pairs_that_score(tmp_path):
    import argparse
    import json
    from test_acceptance_forefoot_items import write_group
    cam, true, filled, img, frame = setting()
    V, F = block_foot()
    g = write_group(tmp_path, 'g1', V, F, cam, photo_mask=filled.astype(np.uint8) * 255)
    (tmp_path / 'pairs.json').write_text(json.dumps(dict(groups=[g])))
    cv2.imwrite(str(tmp_path / 'g1_top.png'), img)
    (tmp_path / 'images.json').write_text(json.dumps({'g1': 'g1_top.png'}))
    a = argparse.Namespace(pairs=str(tmp_path / 'pairs.json'), out=str(tmp_path / 'tw'), images=str(tmp_path / 'images.json'), z0=15.0, overlays=True, checkpoint=None)
    recs = W.run_pairs(a, predictor=Stand())
    assert recs['g1']['chosen'] == 1 and (tmp_path / 'tw' / 'masks' / 'g1.png').exists() and (tmp_path / 'tw' / 'overlays' / 'g1.jpg').exists()
    p2 = json.loads((tmp_path / 'tw_pairs_toe_window.json').read_text())
    r = A.score_group(str(tmp_path), p2['groups'][0], 15.0, False)
    assert abs(r['errors']['D12']) < 0.3                                                          # scored against the scan: the cleft is back
    r0 = A.score_group(str(tmp_path), g, 15.0, False)
    assert r0['errors']['D12'] > 3.0                                                               # the base mask: the third toe for the second
