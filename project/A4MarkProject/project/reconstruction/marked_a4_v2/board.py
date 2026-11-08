"""Board specification loader (``board_spec.json`` is generated from marktable.pdf)."""
import json
from pathlib import Path

import numpy as np

SPEC_PATH = Path(__file__).with_name('board_spec.json')
CORNER_NAMES = ('TL', 'TR', 'BR', 'BL')   # OpenCV marker corner order for an upright marker


class BoardSpec:
    def __init__(self, raw):
        self.raw = raw
        self.dictionary = raw['dictionary']
        self.page_mm = tuple(raw['page_mm'])
        self.markers = {int(k): v for k, v in raw['markers'].items()}
        self.diamonds = raw['diamonds']
        self.marker_corners = {i: np.array(m['corners_mm'], float) for i, m in self.markers.items()}
        self.marker_diamond = {i: m['diamond'] for i, m in self.markers.items()}
        self.saddles = [(f'{name}:{tag}', name, np.array(xy, float))
                        for name, d in self.diamonds.items()
                        for tag, xy in d['saddle_points_mm'].items()]

    @property
    def marker_ids(self):
        return sorted(self.markers)

    def object_points(self, labels):
        """Board-plane coordinates (mm) for point labels produced by the detector."""
        lookup = {}
        for i, corners in self.marker_corners.items():
            for k, name in enumerate(CORNER_NAMES):
                lookup[f'm{i}:{name}'] = corners[k]
        for label, _, xy in self.saddles:
            lookup[f's:{label}'] = xy
        return np.array([lookup[l] for l in labels], float)


def load_board_spec(path=None):
    return BoardSpec(json.loads(Path(path or SPEC_PATH).read_text(encoding='utf-8')))
