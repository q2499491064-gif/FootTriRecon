# Real A4 Validation Layer

This directory contains validation-only infrastructure for Stage 4 / Phase 5-B. It runs the frozen Phase 0-5 implementation without tuning, fallback, camera substitution, scale correction, or retry.

This is a retained historical validation protocol. Old preflight and baseline result JSON were removed on 2026-10-11; no current acceptance or environment readiness is asserted. Recheck the actual inputs, environment and frame contract before running this route.

## Preflight only

Preflight audits the immutable baseline, full regression, compileall, protected paths, dependencies, and byte identity of ignored runtime resources. It does not create or start a real run.

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe scripts\run_real_a4_smoke.py preflight `
  --repo D:\A4Scale-Foot-real-a4-validation `
  --source-workspace D:\A4Scale-Foot `
  --config D:\A4Scale-Foot-real-a4-validation\experiments\a4_metric_reconstruction\real_smoke\config.json `
  --output D:\A4Scale-Foot-real-a4-validation\experiments\a4_metric_reconstruction\real_smoke\preflight.json
```

Any failed resource hash, changed frozen config, changed protected/core file, failed regression, or failed compile check stops validation.

Read-only contract review found two frozen-core limitations; the validation runner intentionally does not work around either one:

- The official FOCUS predictor resize/pads every RGB image to 480x640. The current Phase 5 camera adapter preserves original image dimensions and does not provide the corresponding letterbox intrinsic transform. S7 therefore must stop with `PREDICTION_CAMERA_IMAGE_MISMATCH` rather than rewrite the camera in this validation task.
- When all three EXIF cameras are complete, the current camera recovery API does not run COLMAP, while the current FOCUS camera adapter still requires registered common-frame COLMAP poses. That path stops at S6 with `METRIC_FRAME_RELATION_UNPROVEN`.

## Required real-capture subject

Follow `datasets/a4foot/README.md`. Use the same real foot and physical A4 sheet in all three original, unedited phone files. The A4 sheet must lie flat with all four corners visible. Use the rear main camera at 1x without digital zoom. Preserve EXIF.

```text
<subject_id>/
  images/
    top.jpg
    medial.jpg
    lateral.jpg
  metadata.json
  scale.json
```

The existing `a4foot-1` metadata remains authoritative. The validation layer additionally requires this exact top-level attestation so test fixtures, synthetic data, and Foot3D cannot be presented as a real run:

```json
{
  "schema_version": "a4foot-1",
  "subject_id": "subject_real_001",
  "real_capture_attestation": {
    "input_type": "REAL_PHONE_A4",
    "same_real_foot": true,
    "same_physical_a4_sheet": true,
    "original_phone_files": true,
    "synthetic_or_foot3d": false,
    "image_editing_after_capture": false,
    "view_count": 3
  },
  "images": {
    "top": {
      "filename": "top.jpg",
      "declared_view": "top",
      "capture_evidence": {"label": "top", "confidence": 0.95}
    },
    "medial": {
      "filename": "medial.jpg",
      "declared_view": "medial",
      "capture_evidence": {"label": "medial", "confidence": 0.95}
    },
    "lateral": {
      "filename": "lateral.jpg",
      "declared_view": "lateral",
      "capture_evidence": {"label": "lateral", "confidence": 0.95}
    }
  }
}
```

`scale.json` must be a JSON object because the existing validator requires it. It is only a reserved input contract at capture time; S5 writes the actual A4-plane scale evidence and never applies planar `mm_per_pixel` to the 3D mesh.

## One-pass real run

After genuine images are supplied, use a never-before-used run ID:

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe scripts\run_real_a4_smoke.py run `
  --repo D:\A4Scale-Foot-real-a4-validation `
  --source-workspace D:\A4Scale-Foot `
  --config D:\A4Scale-Foot-real-a4-validation\experiments\a4_metric_reconstruction\real_smoke\config.json `
  --subject-dir <absolute-real-subject-directory> `
  --run-id <new-real-run-id>
```

Do not issue this command until the project owner explicitly clears the environment/core blockers above. Merely placing photos in a subject directory does not authorize the run.

The runner executes S0-S12 exactly once and stops at the first hard failure. All later stages remain `NOT_RUN`. Existing run directories are never overwritten. A recapture or repeat validation requires a new run ID.

S0-S12 are: baseline preflight, real capture gate, raw byte freeze, existing input validator, existing A4 detector, existing A4 rectification/scale, existing metric camera recovery, one fresh official FOCUS prediction, existing FOCUS-O/FIND path, existing metric reconstruction, existing export, existing viewer, and human package creation.

Successful automation stops with `human_gate = PENDING`. It never implies human acceptance.

## Human-only transitions

Manual foot length and optional width are post-hoc engineering sanity references only. They never enter camera recovery, FOCUS, FIND, MetricTransform, or scale calculation.

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe scripts\run_real_a4_smoke.py compare `
  --run-dir <absolute-run-directory> `
  --measurements <absolute-measurements-json>
```

Only the project owner's explicit review may finalize H1-H7. The review JSON is:

```json
{
  "owner_confirmed": true,
  "H1": true,
  "H2": true,
  "H3": true,
  "H4": true,
  "H5": true,
  "H6": true,
  "H7": true
}
```

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe scripts\run_real_a4_smoke.py finalize `
  --run-dir <absolute-run-directory> `
  --review <absolute-owner-review-json>
```

Finalization remains `PENDING` unless S0-S12 report `full_pipeline_status = PASS`, `owner_confirmed` is true, and every H1-H7 value is explicitly boolean. Any false H item produces a human `FAIL`; Codex does not infer a human `PASS`.

## Failure policy

A failed real run is permanent evidence. Only read-only root-cause analysis is allowed in this validation task. If a core change appears necessary, stop and request a separately authorized bug-fix task. Never tune the detector, thresholds, camera, preprocessing, FIND, scale, MetricTransform, orientation, reflection handling, crop, or resize to make the sample pass.
