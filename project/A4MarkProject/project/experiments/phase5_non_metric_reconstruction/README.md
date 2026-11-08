# Phase 5 non-metric reconstruction validation

This independent experiment attempts shape-only reconstruction from three
genuine phone views. It creates lossless clockwise derivatives, runs the
unchanged FOCUS predictor, estimates arbitrary cameras from TOC/native-FIND
correspondences, and then uses the unchanged FOCUS-O and FIND path. It never
calls A4 detection, A4 metric recovery, the Phase 5 metric reconstruction
pipeline, or measurement code.

The runner rejects every output path outside
`outputs/phase5_non_metric_reconstruction/`, preventing non-metric artifacts
from replacing metric results. Every attempt directory is write-once.

Run from the repository root:

```powershell
D:/Miniconda/envs/a4scale-foot/python.exe scripts/run_phase5_non_metric_reconstruction.py run `
  --config experiments/phase5_non_metric_reconstruction/config.yaml `
  --input-dir datasets/non_metric_reconstruction/subject_real_001 `
  --output-dir outputs/phase5_non_metric_reconstruction/subject_real_001_attempt_003
```

After inspecting the generated front, side, top, and perspective renders,
record the explicit anatomy gate:

```powershell
D:/Miniconda/envs/a4scale-foot/python.exe scripts/run_phase5_non_metric_reconstruction.py review `
  --output-dir outputs/phase5_non_metric_reconstruction/subject_real_001_attempt_003 `
  --visible yes `
  --reviewer project-owner `
  --notes "Foot and ankle anatomy is visible."
```

The `run` command remains `PENDING_HUMAN_REVIEW` until this explicit review.

```text
SCALE_STATUS = UNAVAILABLE
METRIC_MEASUREMENTS = DISABLED
```
