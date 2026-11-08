# Real A4 Validation Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a validation-only, fail-closed orchestrator for a real three-view phone capture without changing the frozen Phase 5 implementation.

**Architecture:** A thin Python runner owns evidence freezing, immutable guards, ordered stage transitions, and terminal reporting. Stage handlers call existing Phase 0-5 public APIs or CLIs; the runner never substitutes cameras, scales geometry, tunes thresholds, retries failed stages, or approves the human gate.

**Tech Stack:** Python 3.10, pytest, existing Pillow/OpenCV/Open3D/PyYAML dependencies, Git CLI, existing FOCUS and FIND runtimes.

**Spec:** `C:/Users/kuromij/.codex/attachments/49aab43e-7d01-4aac-a4ff-b5dd55b9b0e0/pasted-text.txt` plus owner approval dated 2026-09-12.

## Global Constraints

- Phase 5 baseline is exactly `f9ee56e6e21c3c8bc505c4939b6db7e9a18942ce` and is immutable.
- Never modify `calibration/`, `scale/`, `reconstruction/`, `third_party/FOCUS/`, `third_party/FIND/`, or the existing Universal 3D Viewer.
- No dependency installation, algorithm fallback, threshold tuning, camera substitution, scale correction, automatic retry, or synthetic/Foot3D real-run input.
- Every runtime resource must have byte-identical source and validation SHA256 evidence.
- The first hard failure terminates the run and no later stage may execute.
- Existing run directories are immutable; every recapture or rerun requires a new run ID.
- Human measurements are post-hoc only and the human gate remains `PENDING` until the owner explicitly supplies H1-H7.
- With no real photos, `REAL_A4_E2E_SMOKE` remains `NOT_RUN`.

---

### Task 1: Freeze configuration and immutable preflight contracts

**Files:**
- Create: `experiments/a4_metric_reconstruction/real_smoke/config.json`
- Create: `experiments/a4_metric_reconstruction/real_smoke/phase5_baseline.json`
- Create: `tests/test_real_a4_smoke_workflow.py`
- Create: `scripts/run_real_a4_smoke.py`

**Interfaces:**
- Consumes: repository root, source workspace root, tracked config path, runtime resource declarations.
- Produces: `sha256_file(path) -> str`, `sha256_tree(path) -> str`, `freeze_config(config_path, run_dir) -> FrozenConfig`, `verify_runtime_assets(records) -> list[dict]`, and `verify_phase5_baseline(repo, baseline_commit) -> dict`.

- [x] **Step 1: Write failing tests** for byte-identical runtime assets, asset mismatch hard stop, frozen-config mutation hard stop, baseline mismatch, protected/core diff invalidation, and existing run refusal.
- [x] **Step 2: Run the focused tests** with `D:/Miniconda/envs/a4scale-foot/python.exe -m pytest -q tests/test_real_a4_smoke_workflow.py` and confirm failures are caused by the absent runner.
- [x] **Step 3: Implement minimal strict-JSON, hashing, config guard, asset audit, Git baseline audit, and no-overwrite functions.** Directory hashes are canonical hashes over sorted relative path, size, and per-file SHA256 records.
- [x] **Step 4: Re-run focused tests** and require all Task 1 cases to pass.

### Task 2: Implement fail-closed ordered stage execution

**Files:**
- Modify: `tests/test_real_a4_smoke_workflow.py`
- Modify: `scripts/run_real_a4_smoke.py`

**Interfaces:**
- Consumes: ordered `(stage_name, handler)` pairs and a `FrozenConfig` guard.
- Produces: `execute_stages(context, stages) -> dict`, `HardFailure(stage, code, evidence)`, `stage_status.json`, and `FAILURE_REPORT.md`.

- [x] **Step 1: Write failing tests** proving exact S0-S12 order, first hard failure persistence, zero calls to later stages, no retry, and unchanged `human_gate=PENDING`.
- [x] **Step 2: Run focused tests** and confirm the stage-machine tests fail for missing behavior.
- [x] **Step 3: Implement the minimal one-pass state machine.** Re-hash both source and frozen configuration before each stage, write one terminal failure record, and never catch a hard failure to continue.
- [x] **Step 4: Re-run focused tests** and require all state-machine cases to pass.

### Task 3: Bind real stages to existing Phase 0-5 APIs and CLIs

**Files:**
- Modify: `tests/test_real_a4_smoke_workflow.py`
- Modify: `scripts/run_real_a4_smoke.py`
- Create: `experiments/a4_metric_reconstruction/real_smoke/README.md`

**Interfaces:**
- Consumes: real `subject_dir` following `datasets/a4foot/README.md`, `run_id`, frozen configuration, existing calibration/scale/reconstruction/viewer APIs, existing FOCUS predictor CLI.
- Produces: source manifest, validator output, detector reports/overlays, rectified A4/scale reports, metric cameras/reprojection overlays, fresh prediction manifest, FOCUS-O/FIND artifact, metric exports, viewer images, and human package.

- [x] **Step 1: Write failing contract tests** using test-only injected stage boundaries; test fixtures must never be accepted as `REAL_PHONE_A4` CLI input.
- [x] **Step 2: Run focused tests** and confirm failures are for missing real-stage wiring and input gates.
- [x] **Step 3: Implement S1-S12 handlers** as checks and calls to existing public APIs/CLIs only. S7 invokes the existing official predictor CLI once; S8 consumes only that same-run prediction directory. Camera/prediction dimension mismatch is terminal `PREDICTION_CAMERA_IMAGE_MISMATCH` rather than an intrinsic rewrite.
- [x] **Step 4: Re-run focused tests** and require all workflow contracts to pass without executing FOCUS/COLMAP on synthetic fixtures.

### Task 4: Add human-only post-hoc evaluation and reporting

**Files:**
- Modify: `tests/test_real_a4_smoke_workflow.py`
- Modify: `scripts/run_real_a4_smoke.py`
- Create: `docs/PHASE5_REAL_A4_HUMAN_ACCEPTANCE_REPORT.md`

**Interfaces:**
- Consumes: completed S12 run, explicit H1-H7 owner decisions, manual length and optional width.
- Produces: `human_measurements_template.json`, `human_comparison.json`, and final decision evidence without modifying mesh/camera artifacts.

- [x] **Step 1: Write failing tests** proving missing human answers remain pending, measurement values never enter reconstruction inputs, and comparison output is marked engineering-sanity-only.
- [x] **Step 2: Run focused tests** and confirm the new human-contract tests fail.
- [x] **Step 3: Implement post-hoc comparison and explicit finalization subcommands** with no automatic PASS path.
- [x] **Step 4: Re-run focused tests** and require all human-contract cases to pass.

### Task 5: Verify the validation layer and frozen baseline

**Files:**
- Modify only if evidence requires correction: files listed in Tasks 1-4.

**Interfaces:**
- Consumes: complete validation-layer changes.
- Produces: fresh test, compile, Git, protected-tree, resource-hash, and config-hash evidence.

- [x] **Step 1: Run focused workflow tests** with the required Python interpreter.
- [x] **Step 2: Run full regression** with `D:/Miniconda/envs/a4scale-foot/python.exe -m pytest -q`.
- [x] **Step 3: Run compileall** excluding `third_party`.
- [x] **Step 4: Run `git diff --check` and baseline diffs** for `calibration`, `scale`, `reconstruction`, `third_party/FOCUS`, and `third_party/FIND`.
- [x] **Step 5: Run the runner's preflight-only command** to emit runtime resource hashes and the frozen config hash without starting a real smoke run.
- [x] **Step 6: Confirm status remains** `REAL_A4_E2E_SMOKE=NOT_RUN` and report readiness for genuine top/medial/lateral images.

## Recorded TDD Evidence

- RED: initial focused test collection failed with `ImportError` because `scripts.run_real_a4_smoke` did not exist. GREEN: the first nine immutable/hash/state contracts passed.
- RED: five stage-machine tests failed for missing S0-S12 orchestration and human helpers. GREEN: fourteen focused tests passed.
- RED: three real-stage binding/config tests failed for unbound handlers and missing frozen configuration. GREEN: sixteen focused tests passed.
- RED: two CLI/runtime-path tests failed for missing parser and runtime-resource resolution. GREEN: eighteen focused tests passed.
- RED: runtime input identity, complete failure provenance, and automated-before-human gating produced three failures. GREEN: twenty-one focused tests passed.
- RED: byte-exact `scale.json` freezing, real-phone attestation, persisted preflight mismatch evidence, duplicate-field rejection, postflight regression, S12 finalization safety, and post-hoc no-overwrite each failed before their implementation was added.
- Final focused result: `28 passed`.
- Final full regression result: `370 passed in 55.89s`.
