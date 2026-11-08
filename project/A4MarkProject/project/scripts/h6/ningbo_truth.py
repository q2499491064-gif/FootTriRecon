"""H6 add-on check: spec-v2.4 sizes and section truths of the Ningbo 50 STL (Zenodo 10.5281/zenodo.13297928). Paths: NINGBO_DIR (folder of the STL), output ningbo_truth.json in the working directory."""
import sys, os, glob, json, traceback, numpy as np, trimesh
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..'))
from measurement.foot_measure import measure_foot
from measurement.section_truth import PLANES, plane_truths
out = []
fs = sorted(glob.glob(os.path.join(os.environ['NINGBO_DIR'], '*.stl')), key=lambda s: int(os.path.basename(s)[:-4]))
for f in fs:
    sid = 'nb%02d' % int(os.path.basename(f)[:-4])
    try:
        m = trimesh.load(f, process=True)
        V, F = np.asarray(m.vertices, float), np.asarray(m.faces, int)
        m0 = measure_foot(V, F, footedness='right')
        V[:, 2] -= float(m0['qc']['floor_offset'])
        mm = measure_foot(V, F, footedness='right')
        mf = measure_foot(V, F, footedness=None)
        tr = plane_truths(V, F, mm)
        out.append(dict(sid=sid, FL=mm['FL'], FW=mm['FW'], BW=mm['BW'], IH=mm['IH'], BH=mm['BH'], HPH=mm.get('HPH'), side_inferred='right' if mf['medial_sign'] > 0 else 'left',
                        flags=mm['qc']['flags'], planes={n: tr[n] for n in PLANES}))
        print(sid, round(mm['FL'], 1), round(mm['FW'], 1), out[-1]['side_inferred'], flush=True)
    except Exception:
        out.append(dict(sid=sid, error=traceback.format_exc())); print(sid, 'ERR', flush=True)
json.dump(dict(scans=out), open('ningbo_truth.json', 'w'), indent=1, default=float)
