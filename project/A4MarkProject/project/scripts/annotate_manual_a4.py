"""Click visible physical A4 edges on the exact FOCUS RGB images."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image
from reconstruction.partial_a4.manual_annotation import (
    VIEWS, AnnotationStore, DisplayMapping, draw_annotation,
)

WINDOW_NAME = 'Manual A4 - FOCUS pixels'
HEADER_HEIGHT = 125
TEXT_COLOR = (235, 235, 235)
WARNING_COLOR = (0, 210, 255)


class AnnotationUI:
    """Small event controller. Models and save/load remain usable without a GUI."""
    def __init__(self, store, max_width=1200, max_height=900):
        self.store = store
        self.models = {view: store.load(view) for view in VIEWS}
        self.images = {}
        for view in VIEWS:
            with Image.open(store.images[view].path) as image:
                self.images[view] = np.asarray(image.convert('RGB'))
        self.index = 0
        self.max_width, self.max_height = max_width, max_height
        self.message = 'Only REAL visible paper outer edges. Never bridge a foot or hidden corner.'
        self.confirm = None
        self.running = True
        self.completed = False

    @property
    def view(self):
        return VIEWS[self.index]

    @property
    def model(self):
        return self.models[self.view]

    def mapping(self):
        image = self.store.images[self.view]
        scale = min(1., self.max_width / image.width,
                    (self.max_height - HEADER_HEIGHT) / image.height)
        return DisplayMapping(image.width, image.height, max(1, int(image.width * scale)),
                              max(1, int(image.height * scale)), offset_y=HEADER_HEIGHT)

    def mouse(self, event, x, y, _flags=None, _param=None):
        if event != cv2.EVENT_LBUTTONDOWN or self.confirm is not None:
            return
        point = self.mapping().original_point(x, y)
        if point is None:
            return
        try:
            complete = self.model.click(*point)
            self.message = 'Segment added. Select another visible fragment.' if complete else 'Select second endpoint'
        except ValueError as error:
            self.message = str(error)

    def _next(self):
        if self.index < len(VIEWS) - 1:
            self.index += 1
            self.message = 'Next view. Only mark visible physical paper boundaries.'
        else:
            unsaved = [v for v in VIEWS if self.models[v].dirty or v not in self.store.metadata['views']]
            if unsaved:
                self.index = VIEWS.index(unsaved[0])
                self.message = 'This view still needs saving.'
            else:
                self.completed = True
                self.running = False

    def _save(self, advance=False, confirmed=False):
        if self.model.pending is not None:
            self.message = 'Finish the second endpoint or press C before saving.'
            return
        existing = (self.store.output / f'{self.view}.npy').exists()
        if existing and not self.model.dirty:
            self.message = 'Already saved; no files changed.'
            if advance:
                self._next()
            return
        if existing and not confirmed:
            self.confirm = ('overwrite', advance)
            self.message = 'Replace this existing annotation? Y: confirm | any other key: cancel'
            return
        try:
            self.store.save(self.view, self.model, overwrite_confirmed=confirmed,
                            display_mapping=self.mapping())
            self.message = f'Saved {self.view}.npy ({len(self.model.segments)} segments)'
            print(self.message, flush=True)
            if advance:
                self._next()
        except (ValueError, OSError) as error:
            self.message = str(error)
            print(self.message, file=sys.stderr, flush=True)

    def key(self, key):
        if key < 0:
            return
        letter = chr(key & 0xff).lower()
        if self.confirm is not None:
            action, advance = self.confirm
            self.confirm = None
            if letter != 'y':
                self.message = 'Cancelled. Annotation kept.'
                return
            if action == 'clear':
                self.model.clear()
                self.message = 'Cleared current view. S/N to save; reload restores last saved lines.'
            elif action == 'overwrite':
                self._save(advance, confirmed=True)
            elif action == 'quit':
                self.running = False
            return
        if letter == 'u':
            self.model.undo()
            self.message = 'Removed last complete segment.'
        elif letter == 'c':
            self.model.cancel()
            self.message = 'Pending point cancelled.'
        elif letter == 'r':
            self.confirm = ('clear', False)
            self.message = 'Clear all lines in this view? Y: confirm | any other key: cancel'
        elif letter == 's':
            self._save()
        elif letter == 'n':
            self._save(advance=True)
        elif letter == 'p':
            self.index = max(0, self.index - 1)
            self.message = 'Previous view; unsaved edits in all views remain in memory.'
        elif letter == 'q' or key == 27:
            if any(model.dirty for model in self.models.values()):
                self.confirm = ('quit', False)
                self.message = 'Unsaved changes! Y: discard and quit | any other key: keep editing'
            else:
                self.running = False

    def frame(self):
        mapping = self.mapping()
        rendered = draw_annotation(self.images[self.view], self.model.segments, self.view, self.model.pending)
        if rendered.shape[:2] != (mapping.display_height, mapping.display_width):
            rendered = cv2.resize(rendered, (mapping.display_width, mapping.display_height), interpolation=cv2.INTER_AREA)
        canvas = np.full((HEADER_HEIGHT + mapping.display_height,
                          max(850, mapping.display_width), 3), 28, dtype=np.uint8)
        canvas[HEADER_HEIGHT:, :mapping.display_width] = rendered
        state = 'Select second endpoint' if self.model.pending is not None else 'Select first endpoint'
        saved = 'UNSAVED' if self.model.dirty else ('SAVED' if self.view in self.store.metadata['views'] else 'NEW')
        text = [f'View: {self.view.upper()} ({self.index + 1}/3) | Segments: {len(self.model.segments)} | {saved} | {state}',
                'LEFT CLICK: select two visible A4 edge endpoints. Split at occlusions.',
                'U: undo | C: cancel point | R: clear | S: save | N: save + next | P: previous | Q: quit',
                self.message]
        for i, line in enumerate(text):
            cv2.putText(canvas, line, (8, 22 + i * 27), cv2.FONT_HERSHEY_SIMPLEX,
                        .46, WARNING_COLOR if i == 3 else TEXT_COLOR, 1, cv2.LINE_AA)
        return canvas

    def run(self):
        if any('GUI:' in line and 'NONE' in line for line in cv2.getBuildInformation().splitlines()):
            raise RuntimeError('OpenCV has no GUI. Install opencv-python==4.10.0.84 instead of opencv-python-headless in this environment.')
        def open_window():
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(WINDOW_NAME, self.mouse)
        open_window()
        try:
            while self.running:
                cv2.imshow(WINDOW_NAME, self.frame())
                self.key(cv2.waitKeyEx(30))
                if not self.running:
                    break
                try:
                    visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    visible = False
                if not visible:
                    if any(model.dirty for model in self.models.values()):
                        open_window()
                        self.confirm = ('quit', False)
                        self.message = 'Unsaved changes! Y: discard and quit | any other key: keep editing'
                    else:
                        self.running = False
        finally:
            cv2.destroyAllWindows()
        return self.completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--non-metric-run', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--max-width', type=int, default=1200)
    parser.add_argument('--max-height', type=int, default=900)
    parser.add_argument('--check', action='store_true', help='Verify RGB mapping and existing annotations without opening a window')
    args = parser.parse_args(argv)
    if args.max_width < 100 or args.max_height < HEADER_HEIGHT + 100:
        parser.error('Display limits must leave at least 100 pixels for the image')
    try:
        store = AnnotationStore(args.non_metric_run, args.output_dir)
        for view, image in store.images.items():
            print(f'{view}: {image.path} ({image.width} x {image.height})', flush=True)
        print('Visible physical outer paper edges ONLY. Do not infer corners or bridge occlusions.', flush=True)
        if args.check:
            print('ANNOTATION_COORDINATES=VERIFIED', flush=True)
            return 0
        completed = AnnotationUI(store, args.max_width, args.max_height).run()
        print('ANNOTATION_STATUS=' + ('COMPLETE' if completed else 'PAUSED'), flush=True)
        return 0
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
