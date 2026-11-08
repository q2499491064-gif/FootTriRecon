"""The SAM logits recorder of `scripts/sam_logits_export.py`: the chain gets the thresholded masks, the logits of the selected candidate are kept and written as float16."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from sam_logits_export import LogitsRecorder, LogitsSink  # noqa: E402


class FakePredictor:
    mask_threshold = 0.0

    def __init__(self):
        rng = np.random.default_rng(0)
        self.logits = rng.normal(0, 3, (3, 12, 16)).astype(np.float32)

    def predict(self, point_coords=None, point_labels=None, box=None, multimask_output=True, return_logits=False):
        assert return_logits is True                                  # the recorder asks for the logits whatever the caller wants
        return self.logits, np.array([0.5, 0.9, 0.7]), np.zeros((3, 4, 4))

    def set_image(self, image):
        self.image = image


def test_masks_are_logit_above_zero_and_logits_are_kept(tmp_path):
    fake = FakePredictor()
    rec = LogitsRecorder(fake)
    rec.set_image(np.zeros((12, 16, 3), np.uint8))                    # attribute access reaches the wrapped predictor
    masks, scores, _ = rec.predict(point_coords=None, box=None, multimask_output=True)
    assert masks.dtype == bool and np.array_equal(masks, fake.logits > 0)
    sink = LogitsSink(tmp_path / 'out', 'masks_sam_leg.zip')
    sink.add('g/top', rec, dict(index=1, score=0.9), masks[1])
    sink.add('g/medial', rec, None, np.zeros((12, 16), bool))         # a skipped view: mask written, no logits
    sink.close()
    z = zipfile.ZipFile(tmp_path / 'out' / 'logits_480.zip')
    assert z.namelist() == ['g/top.npy']
    got = np.load(io.BytesIO(z.read('g/top.npy')))
    assert got.dtype == np.float16 and np.allclose(got, fake.logits[1], atol=0.01 * np.abs(fake.logits[1]).max())
    assert json.loads((tmp_path / 'out' / 'selected.json').read_text()) == {'g/top': dict(index=1, score=0.9)}
    assert sorted(zipfile.ZipFile(tmp_path / 'out' / 'masks_check.zip').namelist()) == ['g/medial.png', 'g/top.png']
