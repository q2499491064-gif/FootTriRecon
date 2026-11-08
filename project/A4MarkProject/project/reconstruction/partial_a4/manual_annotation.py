"""Visible A4 line annotations in unmodified FOCUS RGB pixel coordinates.

No detector, corner inference, camera fitting or GUI event loop lives here.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import tempfile

import cv2
import numpy as np
from PIL import Image

from experiments.phase5_non_metric_reconstruction.non_metric_camera import sha256
from scale.metric_transform import write_strict_json

VIEWS = ('top', 'medial', 'lateral')
COORDINATE_ERROR = 'Manual annotation image coordinates do not match FOCUS rgb coordinates.'
LINE_COLOR = (0, 235, 70)  # OpenCV BGR, applied only to QA copies
ENDPOINT_COLOR = (0, 220, 255)
PENDING_COLOR = (255, 0, 255)
LINE_WIDTH = 2
POINT_RADIUS = 3


@dataclass(frozen=True)
class FocusImage:
    view: str
    path: Path
    width: int
    height: int
    sha256: str


def resolve_focus_images(non_metric_run):
    """Cross-check named manifest entries against the pipeline's actual paths."""
    run = Path(non_metric_run).resolve()
    manifest_path = run / 'focus_runtime/artifact_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'success':
        raise ValueError('A completed FOCUS runtime artifact is required')
    cameras = json.loads((run / 'camera_non_metric.json').read_text(encoding='utf-8'))
    if set(cameras.get('views', {})) != set(VIEWS):
        raise ValueError('Camera metadata must name top, medial and lateral')
    def resolve(value):
        path = Path(value)
        return (path if path.is_absolute() else manifest_path.parent / path).resolve()
    expected_root = (run / 'focus_runtime/prediction').resolve()
    if resolve(manifest['prediction_dir']) != expected_root:
        raise ValueError('Manifest prediction_dir differs from the metric pipeline RGB directory')
    toc_by_view = {}
    for value in manifest['toc_paths']:
        toc = resolve(value)
        name = toc.parent.name
        if name in toc_by_view or name not in VIEWS or toc != expected_root / name / 'toc.png':
            raise ValueError('Ambiguous or inconsistent named FOCUS view mapping')
        toc_by_view[name] = toc
    if set(toc_by_view) != set(VIEWS):
        raise ValueError('Manifest must name all three FOCUS views')
    images = {}
    for view in VIEWS:
        camera = cameras['views'][view]
        if Path(camera['pth']).stem != view:
            raise ValueError('Camera image name does not match its view')
        path = expected_root / view / 'rgb.png'
        with Image.open(path) as image:
            width, height = image.size
        local = json.loads((path.parent / 'colmap.json').read_text(encoding='utf-8'))
        if (width, height) != (camera['width'], camera['height']) or (width, height) != (local['width'], local['height']):
            raise ValueError(COORDINATE_ERROR)
        images[view] = FocusImage(view, path, width, height, sha256(path))
    return images


def validate_segments(value, width, height):
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[1:] != (2, 2) or array.dtype.kind not in 'fiu':
        raise ValueError('Manual A4 lines require a numeric array with shape (N, 2, 2)')
    array = array.astype(np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError('Manual A4 lines contain NaN or Inf')
    if (np.any(array[..., 0] < 0) or np.any(array[..., 0] >= width)
            or np.any(array[..., 1] < 0) or np.any(array[..., 1] >= height)):
        raise ValueError('Manual A4 line endpoints are outside FOCUS RGB bounds')
    if len(array) and np.any(np.linalg.norm(array[:, 1] - array[:, 0], axis=1) < 1e-6):
        raise ValueError('A visible line needs two distinct endpoints')
    return array


@dataclass(frozen=True)
class DisplayMapping:
    width: int
    height: int
    display_width: int
    display_height: int
    offset_x: int = 0
    offset_y: int = 0

    def __post_init__(self):
        if min(self.width, self.height, self.display_width, self.display_height) <= 0:
            raise ValueError('Image/display dimensions must be positive')

    @property
    def scale_x(self):
        return self.display_width / self.width

    @property
    def scale_y(self):
        return self.display_height / self.height

    def original_point(self, x, y):
        x, y = x - self.offset_x, y - self.offset_y
        if not np.isfinite([x, y]).all() or not (0 <= x < self.display_width and 0 <= y < self.display_height):
            return None
        return (x / self.scale_x, y / self.scale_y)


class AnnotationModel:
    def __init__(self, width, height, segments=None):
        self.width, self.height = width, height
        empty = np.empty((0, 2, 2), dtype=np.float64)
        self.segments = validate_segments(empty if segments is None else segments, width, height)
        self.pending = None
        self._saved = self.segments.copy()

    @property
    def dirty(self):
        return self.pending is not None or not np.array_equal(self.segments, self._saved)

    def click(self, x, y):
        if not np.isfinite([x, y]).all() or not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError('Click outside FOCUS RGB bounds')
        point = np.array([x, y], dtype=np.float64)
        if self.pending is None:
            self.pending = point
            return False
        segment = validate_segments(np.array([[self.pending, point]]), self.width, self.height)
        self.segments = np.concatenate([self.segments, segment])
        self.pending = None
        return True

    def undo(self):
        if len(self.segments):
            self.segments = self.segments[:-1].copy()

    def cancel(self):
        self.pending = None

    def clear(self):
        self.segments = np.empty((0, 2, 2), dtype=np.float64)
        self.pending = None

    def mark_saved(self):
        self._saved = self.segments.copy()


def draw_annotation(rgb, segments, view, pending=None):
    """Full-resolution QA copy. Never mutate RGB or annotation arrays."""
    rgb = np.asarray(rgb)
    array = validate_segments(segments, rgb.shape[1], rgb.shape[0])
    canvas = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    for number, segment in enumerate(array, 1):
        p1, p2 = np.rint(segment).astype(int)
        cv2.line(canvas, tuple(p1), tuple(p2), LINE_COLOR, LINE_WIDTH, cv2.LINE_AA)
        for point in (p1, p2):
            cv2.circle(canvas, tuple(point), POINT_RADIUS, ENDPOINT_COLOR, -1, cv2.LINE_AA)
        middle = np.rint(segment.mean(0)).astype(int)
        cv2.putText(canvas, str(number), tuple(middle + [5, -5]), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, str(number), tuple(middle + [5, -5]), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, LINE_COLOR, 1, cv2.LINE_AA)
    if pending is not None:
        cv2.drawMarker(canvas, tuple(np.rint(pending).astype(int)), PENDING_COLOR,
                       cv2.MARKER_CROSS, 15, 2)
    cv2.putText(canvas, f'{view.upper()} - visible edges only - QA preview', (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .4, ENDPOINT_COLOR, 1, cv2.LINE_AA)
    return canvas


class AnnotationStore:
    def __init__(self, non_metric_run, output_dir):
        self.run = Path(non_metric_run).resolve()
        self.output = Path(output_dir).resolve()
        # Keep annotation writes outside every source reconstruction/data image.
        if self.output == self.run or self.run in self.output.parents:
            raise ValueError('Annotations cannot be written into a non-metric run')
        self.images = resolve_focus_images(self.run)
        for image in self.images.values():
            if self.output == image.path.parent or image.path.parent in self.output.parents:
                raise ValueError('Annotations cannot be written into FOCUS runtime')
        self.metadata_path = self.output / 'annotation_metadata.json'
        self.metadata = {'format_version': 1, 'source_non_metric_run': str(self.run),
                         'coordinate_frame': 'FOCUS rgb.png pixels', 'views': {}}
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding='utf-8'))
            if self.metadata.get('format_version') != 1 or self.metadata.get('coordinate_frame') != 'FOCUS rgb.png pixels':
                raise ValueError('Unsupported manual annotation metadata')
            if Path(self.metadata['source_non_metric_run']).resolve() != self.run:
                raise ValueError('Annotation belongs to a different non-metric run')
        elif any((self.output / f'{view}.npy').exists() for view in VIEWS):
            raise ValueError('Existing annotations have no coordinate metadata; refusing to guess their image frame')
        for view in self.metadata['views']:
            if view not in self.images:
                raise ValueError('Unknown annotation view')
            self.load(view)

    def load(self, view):
        image = self.images[view]
        entry = self.metadata['views'].get(view)
        path = self.output / f'{view}.npy'
        if entry is None:
            if path.exists():
                raise ValueError('Annotation file exists without matching metadata')
            return AnnotationModel(image.width, image.height)
        if (entry.get('width'), entry.get('height')) != (image.width, image.height):
            raise ValueError(COORDINATE_ERROR)
        if (entry.get('source_sha256') != image.sha256
                or Path(entry['source_image']).resolve() != image.path):
            raise ValueError('Annotation source image differs from current FOCUS rgb.png')
        if entry.get('npy_filename') != path.name or sha256(path) != entry.get('annotation_sha256'):
            raise ValueError('Annotation hash/filename mismatch; reopen the verified annotation files')
        array = validate_segments(np.load(path, allow_pickle=False), image.width, image.height)
        if len(array) != entry.get('segment_count'):
            raise ValueError('Annotation segment count differs from metadata')
        return AnnotationModel(image.width, image.height, array)

    def save(self, view, model, *, overwrite_confirmed=False, display_mapping=None):
        image = self.images[view]
        if (model.width, model.height) != (image.width, image.height):
            raise ValueError(COORDINATE_ERROR)
        if model.pending is not None:
            raise ValueError('Finish the second endpoint or press C before saving')
        array = validate_segments(model.segments, image.width, image.height)
        path = self.output / f'{view}.npy'
        if path.exists() and not overwrite_confirmed:
            raise FileExistsError('Annotation exists. Confirm replacement before saving.')
        if sha256(image.path) != image.sha256:
            raise ValueError('FOCUS image changed while annotation was open')
        # Detect another tool/editor modifying the session; never overwrite silently.
        if self.metadata_path.exists():
            current = json.loads(self.metadata_path.read_text(encoding='utf-8'))
            if current != self.metadata:
                raise ValueError('Annotation changed in another session; reopen before saving')
        if view in self.metadata['views']:
            self.load(view)
        with Image.open(image.path) as opened:
            rgb = np.asarray(opened.convert('RGB'))
        if (rgb.shape[1], rgb.shape[0]) != (image.width, image.height):
            raise ValueError(COORDINATE_ERROR)
        self.output.mkdir(parents=True, exist_ok=True)
        previews = self.output / 'previews'
        previews.mkdir(exist_ok=True)
        # Stage all files; metadata is published last. Interrupted writes fail hash
        # validation instead of being mistaken for a consistent completed annotation.
        with tempfile.TemporaryDirectory(prefix='.annotation-', dir=self.output) as temporary:
            staged = Path(temporary)
            np.save(staged / path.name, array, allow_pickle=False)
            preview = draw_annotation(rgb, array, view)
            preview_name = f'{view}_annotated.png'
            # imencode/tofile supports Unicode Windows paths.
            ok, encoded = cv2.imencode('.png', preview)
            if not ok:
                raise RuntimeError('Could not encode annotation preview')
            encoded.tofile(staged / preview_name)
            metadata = json.loads(json.dumps(self.metadata))
            metadata['views'][view] = {
                'source_image': str(image.path), 'source_sha256': image.sha256,
                'width': image.width, 'height': image.height, 'segment_count': len(array),
                'npy_filename': path.name, 'dtype': str(array.dtype),
                'annotation_sha256': sha256(staged / path.name),
                'preview': 'previews/' + preview_name, 'preview_role': 'QA_ONLY',
                'annotation_source': 'human_visible_edge_clicks',
                'updated_at_utc': datetime.now(timezone.utc).isoformat(),
                'display_scale': {'x': display_mapping.scale_x if display_mapping else 1.,
                                  'y': display_mapping.scale_y if display_mapping else 1.},
            }
            write_strict_json(staged / self.metadata_path.name, metadata)
            os.replace(staged / path.name, path)
            os.replace(staged / preview_name, previews / preview_name)
            os.replace(staged / self.metadata_path.name, self.metadata_path)
        self.metadata = metadata
        model.mark_saved()
        return path


def load_manual_lines(directory, run, view, rgb_path, size_wh):
    store = AnnotationStore(run, directory)
    image = store.images[view]
    if (image.width, image.height) != tuple(size_wh) or image.path != Path(rgb_path).resolve():
        raise ValueError(COORDINATE_ERROR)
    if view not in store.metadata['views']:
        raise ValueError(f'Manual annotation is incomplete: save {view} first')
    return store.load(view).segments
