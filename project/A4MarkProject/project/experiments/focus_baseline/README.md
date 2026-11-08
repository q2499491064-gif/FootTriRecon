# Phase 8 FOCUS-FIND baseline

This experiment evaluates the accepted Phase 7 reconstruction for Foot3D
Multiview sample `0037` against that sample's ground-truth `mesh.obj`. Input
paths and SHA-256 digests are frozen in `config.yaml`; generated evidence is
written to the ignored directory `outputs/focus_baseline/0037_run_004`, while
the machine-readable summary is tracked as `results.json`.

## Evaluation contract

- Both meshes remain in their original calibrated Foot3D/FIND coordinates.
  There is no ICP, translation, rotation, reflection, or similarity/scale fit.
- Coordinates are interpreted as meters, consistent with the calibrated
  Foot3D camera/mesh data used by FOCUS-O. Values are also reported in
  millimetres using the fixed conversion `1 m = 1000 mm`. No RGB-only or A4
  scale inference is introduced. This follows the upstream FOCUS Foot3D
  evaluator's unit convention (`FOCUS/eval/eval.py` multiplies mesh distances
  by `1e3` and labels the result millimetres).
- Each mesh is sampled with 100,000 deterministic, triangle-area-weighted
  uniform barycentric points. The prediction uses seed `20260908`; the ground
  truth uses `20260909`.
- `Chamfer distance` is the average of the two directional mean nearest-point
  Euclidean distances. It is an unsquared Chamfer-L1-style distance.
- `Point distance` is the prediction-to-ground-truth mean nearest-point
  Euclidean distance. Directional 95th percentile and maximum distances are
  retained for diagnostics.
- Foot length and width are the full vertex bounding-box extents on the shared
  X and Y axes respectively. These are baseline axis extents, not anatomical
  landmark measurements.

The ground-truth scan extends farther up the ankle than the parametric FIND
mesh. This real representation mismatch is deliberately included in surface
distance. Metrics from this single sample are an integration baseline, not a
dataset-level performance claim.

## Reproduction

Run every command from the repository root with the existing
`a4scale-foot` environment. The evaluator refuses to overwrite a non-empty run
directory or an existing tracked result. Use a new output directory in a copied
config for a later run, preserving the original evidence.

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe experiments\focus_baseline\run_baseline.py --config experiments\focus_baseline\config.yaml --results experiments\focus_baseline\results.json --attempt-log outputs\focus_baseline\attempt_logs\0037_run_004.log
D:\Miniconda\envs\a4scale-foot\python.exe experiments\focus_baseline\verify_baseline.py --config experiments\focus_baseline\config.yaml --results experiments\focus_baseline\results.json
D:\Miniconda\envs\a4scale-foot\python.exe -m pytest -q tests/test_focus_baseline.py
```

`verify_baseline.py` parses the YAML/JSON records, verifies every recorded file
hash, independently reloads and resamples both meshes, recomputes all metrics,
checks log success markers, and writes deterministic acceptance evidence to
`outputs/focus_baseline/0037_run_004/acceptance.json`.

The original `0037_run_001` evidence was not overwritten. Its tracked-summary
bytes were archived as `results_pre_review.json` beside that run (SHA-256
`291622eaf1384fdd2d9f09cdf5e59f605c175bae1da871ef6d49464b48abf709`).
That attempt was superseded after independent review added stricter path,
semantic-contract, environment, and recovery-log verification. Attempt 002 is
also preserved; its tracked-summary bytes are archived as
`outputs/focus_baseline/0037_run_002/results_pre_outer_launcher.json` (SHA-256
`50f6fad4519a868c380aed43f25be4b6b1c920149190e19070e1dfed35ed5eb6`).
Attempt 003 introduced the real parent process but failed manifest validation
because Windows newline translation changed the persisted attempt-log bytes;
its summary is archived at
`outputs/focus_baseline/0037_run_003/results_pre_exact_log_bytes.json` (SHA-256
`08a098e9fe21b79f57e3c8a920ba7000d4746451e567fed4f00721ef4be8de3d`).
Attempt 004 is the accepted run and writes the pre-hashed log as exact UTF-8
bytes.
