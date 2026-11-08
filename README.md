# FootTriRecon

Smartphone-based 3D foot reconstruction and error-compensated shoe-cavity design.

Three phone photos of a standing foot (top, medial, lateral) are taken on a printed ChArUco A4 sheet. The sheet fixes camera poses and metric scale, foot length / width / girths are measured from the calibrated views, and a FOCUS-O shape fit is constrained to those dimensions to give a millimetre-scale 3D foot model. The second part turns the foot model and its measurement uncertainty into a personalised shoe cavity (digital last) by chance-constrained optimisation, and exports a printable shoe body.

The paper that describes the method is in preparation; citation details will be added after publication.

## Layout

| Path | Contents |
| --- | --- |
| `project/A4MarkProject/project/calibration/`, `reconstruction/`, `scale/` | Sheet detection, joint calibration of the three views, metric reconstruction (`reconstruction/marked_a4_v2/` is the current 10 mm ChArUco board) |
| `project/A4MarkProject/project/measurement/`, `direct_measure/` | Foot dimension definitions (FL, FW, BW, HW, BG, IG, IG_GB) and the regression / prior tables they use |
| `project/A4MarkProject/project/scripts/` | Pipelines and evaluation scripts (detection, calibration, constrained fitting, exports for part 2) |
| `project/A4MarkProject/project/synthetic_benchmark/` | Synthetic A4 three-view benchmark generator |
| `project/A4MarkProject/project/visualization/` | Local three.js viewer for meshes |
| `project/A4MarkProject/project/tests/` | Unit tests (synthetic data only) |
| `project/A4MarkProject/environment/` | Requirements, Windows install scripts, PyTorch3D build notes for RTX 50-series (sm_120) |
| `literature/notes/measurement_spec_prototype/` | Reference prototype of the dimension-measurement specification (spec v2.4); `reconstruction/mvp/soft_measure.py` and `tests/test_mvp_girth.py` import it |
| `project/shoe_cavity/` | Part 2: section-driven chance-constrained shoe cavity optimisation, wrap design, printable shoe body (`pip install -e project/shoe_cavity[test]`; exact versions in `requirements-lock.txt`) |
| `project/shoe_cavity/docs/M3_results.json`, `M3_foot3d_summary.json` | Stored part-2 results the C7/C8 tables and their tests read (four synthetic development feet; Foot3D aggregate statistics only) |
| `datasets/MarkTable/marktable.pdf` | The printed calibration sheet (print at 100 %, A4) |

## Not included

- Subject photographs, reference scans and all per-subject results.
- Public datasets: Foot3D / FIND, FOUND, FOCUS (get them from the upstream projects and place them under `datasets/`).
- Upstream source snapshots (`third_party/`: FOCUS, FIND, FOUND, DSINE; PyTorch3D 0.7.8) and pretrained weights (`pretrained/`).

## Quick start (CPU parts)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy==2.1.3 scipy==1.14.1 opencv-python==4.10.0.84 pillow pytest==9.1.1 scikit-image openpyxl matplotlib trimesh==4.5.2
cd project/A4MarkProject/project
python -m pytest tests/test_marked_a4_v2.py -q      # synthetic data, no photos needed

cd ../../shoe_cavity
pip install -e ".[test]"
python -m pytest tests -q
```

GPU parts (FOCUS prediction, FIND fitting) need CUDA and the upstream code; see `project/A4MarkProject/environment/`.

## Licence

Code: MIT (see `LICENSE`). The Open Run last lattices in `project/shoe_cavity/docs/` are derivative data of "Open Run" by Open Footwear and stay under CC BY-SA 4.0 (`project/shoe_cavity/docs/NOTICE.md`). `three.min.js` keeps its own MIT licence (`visualization/viewer/vendor/LICENSE`).
