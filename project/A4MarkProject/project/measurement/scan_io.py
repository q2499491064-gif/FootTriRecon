"""Textured OBJ input / output for hand-held scans (CR-Scan export: .obj + .mtl + .png, mm).

`read_textured_obj` returns the mesh with the texture coordinates per face corner (an OBJ stores them per corner: a vertex has one uv per chart it belongs to) and the textures of the materials in
use.  Polygons are triangulated as a fan, negative indices are resolved, `v x y z r g b` colour columns are ignored.  `write_textured_obj` writes the three files (used by the synthetic scans of the
tests and of the dry runs of the reference pipeline).
"""
from pathlib import Path

import cv2
import numpy as np


def _index(token, n):
    i = int(token)
    return i - 1 if i > 0 else n + i


def read_mtl(path):
    """{material name: texture file name or None} of an .mtl file (map_Kd; the file name may contain spaces)."""
    out, cur = {}, None
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(errors='ignore').splitlines():
        s = line.strip()
        if s.startswith('newmtl'):
            cur = s.split(None, 1)[1].strip() if len(s.split(None, 1)) > 1 else ''
            out[cur] = None
        elif s.lower().startswith('map_kd') and cur is not None:
            parts = s.split(None, 1)
            rest = parts[1].strip() if len(parts) > 1 else ''
            if rest.startswith('-'):                                    # options before the file name (-s 1 1 1 file.png)
                rest = rest.split()[-1]
            out[cur] = rest or None
    return out


def read_textured_obj(path, load_textures=True):
    """-> dict(V (n, 3) float, F (m, 3) int, uv (m, 3, 2) float or None, mat (m,) int material index, materials [names], textures [BGR uint8 array or None per material], path)."""
    path = Path(path)
    v, vt = [], []
    fv, ft, fm = [], [], []
    mats, cur = [], -1
    mtllib = []
    has_uv = True
    with open(path, 'r', errors='ignore') as fh:
        for line in fh:
            if line.startswith('v '):
                v.append(line.split()[1:4])
            elif line.startswith('vt '):
                vt.append(line.split()[1:3])
            elif line.startswith('f '):
                tok = [t.split('/') for t in line.split()[1:]]
                a = [_index(t[0], len(v)) for t in tok]
                if len(tok[0]) > 1 and tok[0][1] != '':
                    b = [_index(t[1], len(vt)) for t in tok]
                else:
                    b = None
                    has_uv = False
                for k in range(1, len(a) - 1):
                    fv.append((a[0], a[k], a[k + 1]))
                    ft.append((b[0], b[k], b[k + 1]) if b else (-1, -1, -1))
                    fm.append(cur)
            elif line.startswith('usemtl'):
                name = line.split(None, 1)[1].strip() if len(line.split(None, 1)) > 1 else ''
                if name not in mats:
                    mats.append(name)
                cur = mats.index(name)
            elif line.startswith('mtllib'):
                mtllib.append(line.split(None, 1)[1].strip())
    V = np.array(v, float)
    F = np.array(fv, int)
    uv = None
    if has_uv and vt:
        T = np.array(vt, float)
        uv = T[np.array(ft, int)]
    mat = np.array(fm, int)
    if mat.size and mat.min() < 0:
        if not mats:
            mats = ['']
        mat[mat < 0] = 0
    table = {}
    for lib in mtllib:
        table.update(read_mtl(path.parent / lib))
    textures = []
    for name in mats:
        f = table.get(name)
        img = None
        if load_textures and f:
            tp = path.parent / f
            if tp.exists():
                img = cv2.imdecode(np.fromfile(str(tp), np.uint8), cv2.IMREAD_COLOR)
        textures.append(img)
    return dict(V=V, F=F, uv=uv, mat=mat, materials=mats, textures=textures, path=str(path))


def obj_has_texture(path):
    """Does the OBJ carry colour: a material library or texture coordinates before the first face (the header only is read).  A blue-light scan exported without colour has neither."""
    with open(path, 'r', errors='ignore') as fh:
        for line in fh:
            if line.startswith(('mtllib', 'vt ')):
                return True
            if line.startswith('f '):
                return False
    return False


def sample_texture(texture, uv):
    """BGR colours (n, 3) of the texture at uv (n, 2) (OBJ convention: v = 0 at the bottom row), bilinear."""
    h, w = texture.shape[:2]
    n = len(uv)
    cols = 2048                                                                  # cv2.remap needs both sides of the map below 32767
    rows = max(1, -(-n // cols))
    x = np.zeros(rows * cols, np.float32)
    y = np.zeros(rows * cols, np.float32)
    x[:n] = np.asarray(uv[:, 0], np.float32) * w - 0.5
    y[:n] = (1.0 - np.asarray(uv[:, 1], np.float32)) * h - 0.5
    out = cv2.remap(texture, x.reshape(rows, cols), y.reshape(rows, cols), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, 3)[:n]


def write_textured_obj(path, V, F, uv=None, texture=None, material='scan'):
    """Write path (.obj), the .mtl and, with a texture, the .png next to it; uv (m, 3, 2) per face corner."""
    path = Path(path)
    stem = path.stem
    lines = [f'mtllib {stem}.mtl', f'usemtl {material}'] if texture is not None else []
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    body = [f'v {x:.4f} {y:.4f} {z:.4f}' for x, y, z in V]
    if uv is not None:
        flat = np.asarray(uv, float).reshape(-1, 2)
        body += [f'vt {a:.6f} {b:.6f}' for a, b in flat]
        body += [f'f {f[0] + 1}/{3 * i + 1} {f[1] + 1}/{3 * i + 2} {f[2] + 1}/{3 * i + 3}' for i, f in enumerate(F)]
    else:
        body += [f'f {f[0] + 1} {f[1] + 1} {f[2] + 1}' for f in F]
    path.write_text('\n'.join(lines + body) + '\n')
    if texture is not None:
        (path.parent / f'{stem}.mtl').write_text(f'newmtl {material}\nKd 1 1 1\nmap_Kd {stem}.png\n')
        ok, buf = cv2.imencode('.png', texture)
        (path.parent / f'{stem}.png').write_bytes(buf.tobytes())
