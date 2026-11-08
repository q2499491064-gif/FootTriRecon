# Phase 3: FOCUS official demo reproduction

## Result

**Phase status: PASS. Phase 4 gate: OPEN.**

The unmodified official FOCUS pipeline was reproduced in the isolated
`a4scale-focus` environment. The formal run uses Foot3D Multiview sample `0037`:
24 RGB views and the matching dataset-supplied COLMAP cameras. Project-owned code
only converts the aggregate camera JSON into the per-view file layout read by FOCUS;
it does not transform, estimate, or fabricate camera parameters.

The official TOC predictor loaded the pinned checkpoint, produced all seven expected
files for every view, and completed in 4.135576 seconds. Official `FOCUS.run_focus`
then ran method `o` with its unchanged default hyperparameters (500 SGD steps plus
500 Adam steps) and produced a parameterized FIND mesh in 21.005864 seconds.

Automated acceptance reported:

- 24/24 predicted views present and readable at `640 x 480`
- 24/24 calibrated views accepted by official `FOCUS.data.dataset.load_views`
- checkpoint SHA256 verified
- no fabricated camera and no silent failure marker
- mesh: 44,395 vertices and 88,786 triangular faces
- mesh bounds: `[-0.0768555, -0.05587447, -0.00858874]` to
  `[0.18644854, 0.07305856, 0.12605472]`

The earlier public single-image predictor reproduction is retained as supporting
evidence. Its result matched the project-page TOC with foreground-mask IoU
`0.9785300957222433` and foreground RGB MAE `4.60484138388416` (uint8).

## Protected-code compliance

- `third_party/FOCUS`: unchanged
- `third_party/FIND`: unchanged
- official runtime source: FOCUS commit
  `b98f5699c9148434d3ee16c3dd4d436d2560b822`
- official runtime source has no tracked diff; runtime `__pycache__` files remain
  ignored/untracked in the audit clone
- no network structure, checkpoint, loss, optimizer, or training code was changed
- camera adaptation and validation live only under `experiments/focus_demo/`

## Formal evidence

Generated artifacts are ignored by Git and retained under
`outputs/focus_demo/multiview_0037/`:

- `input.png`: frozen copy of the first raw RGB view
- `prediction/<view>/`: official RGB, mask, TOC, normal, uncertainty, label, camera
- `toc/`: exported raw TOC images
- `camera/colmap.json` and `camera/status.json`: supplied camera evidence
- `focus_o/mesh.obj`: official FOCUS-O/FIND mesh
- `focus_o/metadata.json`, `hyperparameters.json`, and `loss.png`
- `log.txt`, `calibration_adapter.log`, `data_load_check.log`, and
  `focus_o_console.log`
- `run_manifest.json` and `acceptance.json`

The initial failed data-gate checks and the first debugging run are retained under
`outputs/focus_demo/` and `outputs/focus_demo/foot3d_0037/`; they are not the formal
accepted run and are not deleted or represented as successes.

## Re-run

Run the formal multiview commands in `command.txt` from the repository root. Run the
FOCUS-O module command from the frozen official source directory as shown there.
The adapter rejects image/camera/prediction key mismatches, and the acceptance tool
rejects missing outputs, malformed meshes, invalid indices, non-finite geometry,
fabricated cameras, view-count mismatches, or explicit failure markers.
