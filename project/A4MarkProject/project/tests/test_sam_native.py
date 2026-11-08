"""Higher-resolution frames for SAM (`scripts/sam_native_frames.py`, `scripts/segment_sam_native.py`): frame geometry, camera of the new frame, mask round trip, scaled paper filter, and the
segmentation loop with a stand-in predictor (no GPU, no SAM)."""
import contextlib
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sam_native_frames as snf  # noqa: E402

RESIZE = dict(resized_size_wh=[360, 640], padding_ltrb=[60, 0, 60, 0], matrix=[[1 / 3, 0, 59.666666666666664], [0, 1 / 3, -1 / 3], [0, 0, 1]])
K480 = np.array([[530.0, 0, 240.0], [0, 530.0, 320.0], [0, 0, 1.0]])


def synthetic_rect(w=1080, h=1920):
    rng = np.random.default_rng(1)
    img = np.full((h, w, 3), 200, np.uint8)
    cv2.ellipse(img, (540, 900), (200, 420), 20, 0, 360, (60, 90, 140), -1)
    cv2.rectangle(img, (100, 1500), (400, 1700), (20, 20, 20), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    return np.clip(img.astype(float) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize('mode', ['native', 'crop'])
def test_camera_of_new_frame_projects_to_the_same_point_as_the_480_camera(mode):
    rect = synthetic_rect()
    m480 = np.array(RESIZE['matrix'])
    prompt = np.zeros((640, 480), bool)
    prompt[200:420, 150:300] = True
    frame, a, window = snf.new_frame(rect, RESIZE, mode, prompt)
    cam480 = dict(K=K480.tolist(), R=np.eye(3).tolist(), t=[0, 0, 500.0])
    cam = snf.camera_of_frame(cam480, m480, a)
    k_new = np.array(cam['K'])
    for X in ([10.0, -20.0, 0.0], [-40.0, 33.0, 12.0]):
        x = np.array(X) + np.array([0, 0, 500.0])
        p480 = K480 @ x
        p480 = p480[:2] / p480[2]
        pn = k_new @ x
        pn = pn[:2] / pn[2]
        expect = (a @ np.linalg.inv(m480) @ np.append(p480, 1.0))[:2]
        assert np.allclose(pn, expect, atol=1e-9)
    # the same image point: the pixel of the rectified image under the 480 frame and under the new frame is the same physical pixel
    prect = np.linalg.inv(m480) @ np.array([240.0, 300.0, 1.0])
    pnew = a @ prect
    assert frame.shape[1] > pnew[0] > 0 and frame.shape[0] > pnew[1] > 0


def test_native_frame_is_576_by_1024_and_crop_never_exceeds_1024():
    rect = synthetic_rect()
    f, a, w = snf.new_frame(rect, RESIZE, 'native')
    assert f.shape[:2] == (1024, 576) and w == (0, 0, 1080, 1920)
    prompt = np.zeros((640, 480), bool)
    prompt[100:500, 100:380] = True
    f2, a2, w2 = snf.new_frame(rect, RESIZE, 'crop', prompt)
    assert max(f2.shape[:2]) <= 1024 and w2[0] >= 0 and w2[2] <= 1080 and w2[1] >= 0 and w2[3] <= 1920


@pytest.mark.parametrize('mode', ['native', 'crop'])
def test_mask_round_trip_through_the_new_frame_gives_the_480_mask(mode):
    rect = synthetic_rect()
    m480 = np.array(RESIZE['matrix'])
    prompt = np.zeros((640, 480), bool)
    cv2.ellipse(prompt.view(np.uint8), (240, 300), (60, 150), 15, 0, 360, 1, -1)
    frame, a, window = snf.new_frame(rect, RESIZE, mode, prompt)
    new = snf.prompt_to_frame(prompt, m480, a, (frame.shape[1], frame.shape[0]))
    back = snf.to_480(new, RESIZE, a, window, (1080, 1920)) >= 0.5
    inter, union = (back & prompt).sum(), (back | prompt).sum()
    assert inter / union > 0.97
    assert abs(float(back.sum()) - float(prompt.sum())) / prompt.sum() < 0.02          # no systematic growth or shrinkage


def test_frame_480_is_the_area_average_with_padding():
    rect = synthetic_rect()
    f = snf.frame_480(rect, RESIZE)
    assert f.shape[:2] == (640, 480) and (f[:, :60] == 0).all() and (f[:, 420:] == 0).all()


def test_crop_window_contains_the_prompt_and_stays_inside_the_image():
    prompt = np.zeros((640, 480), bool)
    prompt[10:60, 70:100] = True                                                    # near the corner: clamped
    x0, y0, x1, y1 = snf.crop_window(prompt, np.array(RESIZE['matrix']), (1080, 1920))
    assert x0 >= 0 and y0 >= 0 and x1 <= 1080 and y1 <= 1920
    m = np.array(RESIZE['matrix'])
    corner = np.linalg.inv(m) @ np.array([70.0, 10.0, 1.0])
    assert x0 <= corner[0] and y0 <= corner[1]


def test_scaled_paper_filter_equals_the_original_at_scale_one():
    import segment_sam_leg as ssl
    import segment_sam_native as sn
    h, w = 640, 480
    rgb = np.full((h, w, 3), 235, np.uint8)
    rgb[150:450, 150:330] = (170, 120, 100)
    mask = np.zeros((h, w), bool)
    mask[150:450, 150:330] = True
    mask[400:560, 150:330] = True                                                   # a sheet-coloured extension merged into the mask
    focus = np.zeros((h, w), bool)
    focus[200:420, 180:300] = True
    paper = np.ones((h, w), bool)
    k1, i1 = ssl.remove_paper(mask, focus, rgb, paper)
    k2, i2 = sn.remove_paper_scaled(mask, focus, rgb, paper, 1.0)
    assert (k1 == k2).all() and i1['paper_filter'] == i2['paper_filter']


class FakeTorch(types.ModuleType):
    def __init__(self):
        super().__init__('torch')
        self.bfloat16 = 'bf16'

    @staticmethod
    def inference_mode():
        return contextlib.nullcontext()

    @staticmethod
    def autocast(*a, **k):
        return contextlib.nullcontext()


class FakePredictor:
    """Returns three candidates: the dark region of the image grown by 0, 4 and 12 pixels, scores 0.9, 0.95, 0.5."""

    def set_image(self, rgb):
        self.rgb = rgb

    def predict(self, point_coords, point_labels, box, multimask_output):
        dark = (self.rgb.mean(axis=2) < 150).astype(np.uint8)
        outs = [cv2.dilate(dark, np.ones((2 * g + 1, 2 * g + 1), np.uint8)) > 0 if g else dark > 0 for g in (0, 4, 12)]
        return np.stack(outs), np.array([0.9, 0.95, 0.5]), None


def test_segment_view_with_a_stand_in_predictor(monkeypatch):
    import segment_sam_native as sn
    monkeypatch.setitem(sys.modules, 'torch', FakeTorch())
    rect = synthetic_rect()
    m480 = np.array(RESIZE['matrix'])
    prompt = np.zeros((640, 480), bool)
    cv2.ellipse(prompt.view(np.uint8), (240, 300), (50, 140), 20, 0, 360, 1, -1)
    frame, a, window = snf.new_frame(rect, RESIZE, 'native')
    cam = snf.camera_of_frame(dict(K=K480.tolist(), R=np.diag([1.0, -1.0, -1.0]).tolist(), t=[0, 0, 600.0]), m480, a)
    cam['width'], cam['height'] = frame.shape[1], frame.shape[0]
    r = dict(frame=frame, prompt480=prompt, prompt=snf.prompt_to_frame(prompt, m480, a, (frame.shape[1], frame.shape[0])), A=a, window=window, rect_wh=(1080, 1920), camera=cam)
    mask, rec = sn.segment_view(FakePredictor(), r, 'c5', 0.5)
    assert mask is not None and mask.shape == frame.shape[:2]
    assert rec['index'] == 1 and abs(rec['score'] - 0.95) < 1e-9                    # the best candidate that keeps 90 % of the prompt
    assert rec['paper_scale'] == pytest.approx(1.6, abs=1e-3)
    tiny = dict(r, prompt480=np.zeros((640, 480), bool))
    assert sn.segment_view(FakePredictor(), tiny, 'c5', 0.5)[0] is None            # below the coverage of the chain: no mask
