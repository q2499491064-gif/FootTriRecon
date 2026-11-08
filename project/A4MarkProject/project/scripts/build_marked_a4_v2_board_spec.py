"""Derive the new A4 board specification from the vector PDF (no hand-typed geometry).

The PDF is pure vector content: one white page rectangle, 20 black 10 mm chess
squares and 577 black 1 mm ArUco modules. This script reads those rectangles
with PyMuPDF, reconstructs every 7x7 marker grid, decodes its ArUco id with
OpenCV's predefined dictionary and writes ``board_spec.json``.

PyMuPDF is a build-time dependency only; the detector reads the JSON.

    python scripts/build_marked_a4_v2_board_spec.py \
        --pdf D:/LQQ/FootTriRecon/datasets/MarkTable/marktable.pdf \
        --output reconstruction/marked_a4_v2/board_spec.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf

PT_TO_MM = 25.4 / 72.0
DICTIONARY = 'DICT_5X5_50'
SLOTS = {'top': (0.0, -10.0), 'left': (-10.0, 0.0), 'right': (10.0, 0.0), 'bottom': (0.0, 10.0)}


def read_black_rects(page):
    page_rect = None
    black = []
    for item in page.get_drawings():
        r = item['rect']
        box = [r.x0 * PT_TO_MM, r.y0 * PT_TO_MM, r.x1 * PT_TO_MM, r.y1 * PT_TO_MM]
        fill = tuple(item.get('fill') or ())
        if fill == (1.0, 1.0, 1.0) and box[2] - box[0] > 100:
            page_rect = box
        elif fill == (0.0, 0.0, 0.0):
            black.append(box)
    return page_rect, np.array(black)


def build(pdf_path):
    document = pymupdf.open(str(pdf_path))
    if len(document) != 1:
        raise ValueError('expected a single-page PDF')
    page_rect, black = read_black_rects(document[0])
    width = np.round(black[:, 2] - black[:, 0], 3)
    height = np.round(black[:, 3] - black[:, 1], 3)
    squares = black[(width == 10.0) & (height == 10.0)]
    modules = black[(width == 1.0) & (height == 1.0)]
    if len(squares) != 20:
        raise ValueError(f'expected 20 chess squares, found {len(squares)}')
    module_set = {(round(m[0] * 2) / 2, round(m[1] * 2) / 2) for m in modules}

    # a diamond = 5 chess squares inside a 30 mm frame
    centers = []
    for group in _cluster_squares(squares):
        x0, y0 = group[:, 0].min(), group[:, 1].min()
        centers.append((round(x0 + 15.0, 3), round(y0 + 15.0, 3)))
    centers.sort(key=lambda c: (c[1], c[0]))
    names = ['TL', 'TR', 'BL', 'BR']
    if len(centers) != 4:
        raise ValueError(f'expected 4 diamonds, found {len(centers)}')

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    diamonds, markers = {}, {}
    for name, (cx, cy) in zip(names, centers):
        saddles = {tag: [cx + sx * 5.0, cy + sy * 5.0]
                   for tag, (sx, sy) in dict(NW=(-1, -1), NE=(1, -1), SW=(-1, 1), SE=(1, 1)).items()}
        diamonds[name] = dict(
            center_mm=[cx, cy],
            outer_frame_mm=[cx - 15.0, cy - 15.0, cx + 15.0, cy + 15.0],
            chess_square_mm=10.0,
            saddle_points_mm=saddles,
            marker_ids=[])
        for slot, (ox, oy) in SLOTS.items():
            mx, my = cx + ox, cy + oy
            x0, y0 = mx - 3.5, my - 3.5
            grid = np.ones((7, 7), np.uint8)
            for r in range(7):
                for c in range(7):
                    if (round((x0 + c) * 2) / 2, round((y0 + r) * 2) / 2) in module_set:
                        grid[r, c] = 0
            if grid[0].any() or grid[6].any() or grid[:, 0].any() or grid[:, 6].any():
                raise ValueError(f'marker border is not solid black: {name}/{slot}')
            found, marker_id, rotation = dictionary.identify(grid[1:6, 1:6].copy(), 0.0)
            if not found or rotation != 0:
                raise ValueError(f'cannot decode {name}/{slot}: found={found} rot={rotation}')
            markers[str(marker_id)] = dict(
                diamond=name, slot=slot, center_mm=[mx, my], side_mm=7.0, module_mm=1.0,
                # detector corner order = marker-local TL, TR, BR, BL; marker is printed upright (rot 0)
                corners_mm=[[x0, y0], [x0 + 7.0, y0], [x0 + 7.0, y0 + 7.0], [x0, y0 + 7.0]],
                bits=grid[1:6, 1:6].tolist())
            diamonds[name]['marker_ids'].append(int(marker_id))

    return dict(
        schema='marked_a4_v2_board_spec/1',
        source=dict(pdf=Path(pdf_path).name,
                    pdf_sha256=hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest(),
                    pdf_bytes=Path(pdf_path).stat().st_size,
                    extraction='pymupdf get_drawings(): black fills only; 1 pt = 25.4/72 mm'),
        frame='origin = top-left corner of the printed A4 page, x right, y down, z = 0, units mm; '
              'page is portrait 210 x 297 mm as printed',
        page_mm=[round(page_rect[2], 3), round(page_rect[3], 3)],
        dictionary=DICTIONARY,
        dictionary_note='ids 0..15 are identical in DICT_5X5_50/100/250/1000; 50 chosen for lowest false-positive rate',
        chess_square_mm=10.0, diamond_frame_mm=30.0, marker_side_mm=7.0, marker_module_mm=1.0,
        diamonds=diamonds,
        markers=markers,
        expected_point_counts=dict(saddles=16, marker_corners=64, total=80))


def _cluster_squares(squares):
    """Group the 20 squares into 4 diamonds: squares within 30 mm of each other."""
    remaining = list(range(len(squares)))
    groups = []
    while remaining:
        seed = remaining.pop(0)
        members = [seed]
        changed = True
        while changed:
            changed = False
            for idx in list(remaining):
                if any(abs(squares[idx][0] - squares[m][0]) <= 20.01 and
                       abs(squares[idx][1] - squares[m][1]) <= 20.01 for m in members):
                    members.append(idx)
                    remaining.remove(idx)
                    changed = True
        groups.append(squares[members])
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = build(args.pdf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(spec, indent=2), encoding='utf-8')
    print('wrote', args.output)
    for name, diamond in spec['diamonds'].items():
        print(name, diamond['center_mm'], 'marker ids', diamond['marker_ids'])


if __name__ == '__main__':
    main()
