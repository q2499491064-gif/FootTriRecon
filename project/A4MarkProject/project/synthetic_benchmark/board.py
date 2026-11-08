"""Virtual printed board for the synthetic A4 three-view benchmark (G tier).

World frame (mm): X along the paper short edge (0..210), Y along the long edge (0..297)
with Y = 297 - y_pdf, Z up; the paper lies on Z = 0.
Board design (from datasets/MarkTable/marktable.pdf, nominal): four 3x3 ChArUco diamonds,
10 mm chess squares, 30 mm outer frame, ArUco black frame 7 mm centred in the white squares.
Block centres in PDF coordinates (top-left origin, y down): TL(30,30) TR(180,30) BL(30,267) BR(180,267).
"""
import numpy as np

PAPER_W, PAPER_H = 210.0, 297.0
SQUARE = 10.0
MARKER = 7.0
BLOCK_CENTRES_PDF = {'TL': (30.0, 30.0), 'TR': (180.0, 30.0), 'BL': (30.0, 267.0), 'BR': (180.0, 267.0)}
BLOCKS = ('TL', 'TR', 'BL', 'BR')


def pdf_to_world(xy_pdf):
    xy = np.asarray(xy_pdf, float)
    return np.stack([xy[..., 0], PAPER_H - xy[..., 1]], -1)


def block_local_corners():
    """Corner coordinates in a block frame (mm, origin = block centre, world-aligned axes).

    Returns list of dicts: type ('saddle'|'aruco'), marker index (0..3 or -1), corner index, xy.
    Saddles are the 4 inner chess intersections at (+-5, +-5).
    The 4 markers sit in the white edge squares centred at (0,+10), (-10,0), (+10,0), (0,-10).
    """
    out = []
    for k, (sx, sy) in enumerate([(-5, 5), (5, 5), (5, -5), (-5, -5)]):
        out.append(dict(type='saddle', marker=-1, corner=k, xy=np.array([sx, sy], float)))
    half = MARKER / 2
    for m, (cx, cy) in enumerate([(0, 10), (-10, 0), (10, 0), (0, -10)]):
        for k, (dx, dy) in enumerate([(-half, half), (half, half), (half, -half), (-half, -half)]):
            out.append(dict(type='aruco', marker=m, corner=k, xy=np.array([cx + dx, cy + dy], float)))
    return out


def sample_true_board(rng, cfg):
    """Draw the physically printed board: per-block pose errors and printer scale.

    cfg keys (all optional): block_offset_mm (std, default 1.0, clipped at 3), block_rot_deg (std 0.5,
    clipped at 1.5), pattern_rot_deg (uniform max 3), pattern_offset_mm (uniform max 5),
    scale_iso (std 0.0) and scale_aniso (std 0.0) for the in-block print scale.
    """
    sd_t = cfg.get('block_offset_mm', 1.0)
    sd_r = cfg.get('block_rot_deg', 0.5)
    g_rot = np.radians(rng.uniform(-1, 1) * cfg.get('pattern_rot_deg', 3.0))
    g_off = rng.uniform(-1, 1, 2) * cfg.get('pattern_offset_mm', 5.0)
    s_iso = 1.0 + rng.normal(0, cfg.get('scale_iso', 0.0))
    a = rng.normal(0, cfg.get('scale_aniso', 0.0))
    sx, sy = s_iso * (1 + a / 2), s_iso * (1 - a / 2)
    centre = np.array([PAPER_W / 2, PAPER_H / 2])
    Rg = np.array([[np.cos(g_rot), -np.sin(g_rot)], [np.sin(g_rot), np.cos(g_rot)]])
    blocks = {}
    for b in BLOCKS:
        nominal = pdf_to_world(BLOCK_CENTRES_PDF[b])
        dt = np.clip(rng.normal(0, sd_t, 2), -3, 3)
        dth = np.radians(np.clip(rng.normal(0, sd_r), -1.5, 1.5))
        c = Rg @ (nominal - centre) + centre + g_off + dt
        blocks[b] = dict(nominal_xy=nominal.tolist(), xy=c.tolist(), theta=float(g_rot + dth))
    return dict(blocks=blocks, scale_xy=[float(sx), float(sy)], pattern_rot_rad=float(g_rot),
                pattern_offset_mm=g_off.tolist(), paper=[0.0, 0.0, PAPER_W, PAPER_H])


def board_corners_world(board):
    """All corners of the true printed board in world coordinates (Z=0)."""
    sx, sy = board['scale_xy']
    rows = []
    for b in BLOCKS:
        p = board['blocks'][b]
        th = p['theta']
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        for c in block_local_corners():
            local = c['xy'] * np.array([sx, sy])
            w = R @ local + np.asarray(p['xy'])
            rows.append(dict(block=b, type=c['type'], marker=c['marker'], corner=c['corner'],
                             local_xy_nominal=c['xy'].tolist(), world=[float(w[0]), float(w[1]), 0.0]))
    return rows


def block_squares_world(board):
    """Outer 30 mm squares of each block (for overlap tests), as 4x2 arrays."""
    sx, sy = board['scale_xy']
    out = {}
    for b in BLOCKS:
        p = board['blocks'][b]
        th = p['theta']
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        sq = np.array([[-15, -15], [15, -15], [15, 15], [-15, 15]], float) * np.array([sx, sy])
        out[b] = (sq @ R.T) + np.asarray(p['xy'])
    return out
