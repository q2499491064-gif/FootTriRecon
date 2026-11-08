# Phase 7 RGB-to-3D baseline

This experiment freezes all 24 calibrated RGB views from Foot3D Multiview sample `0037` into the ignored output directory, then runs the official FOCUS predictor from those RGB files. It does not reuse Phase 3 predictions. The isolated FOCUS-O process emits TOC and optimized FIND parameters; `FocusFindPipeline` decodes them into the required parameterized mesh.

The Universal 3D Viewer loader converts and reloads `reconstruction.obj` as GLB. The real local Viewer server is exercised through its HTML, protected GLB, and config routes, with evidence in `viewer_ui_validation.json`. The existing fixed-view renderer, which shares the same loader, creates four views combined as `visualization.png`; the accepted mesh is also loaded in the interactive Viewer for manual inspection.

`prediction_manifest.json` records size and SHA256 for all eight required files in each of 24 fresh prediction directories. The outer `log.txt` tees real stdout/stderr, while `focus_subprocess.log` preserves the isolated process streams. Runtime paths, frozen camera/keypoint/RGB bytes, hashes, independently parsed topology, Viewer evidence, and logs are checked by `verify_end_to_end.py`.

Run both commands in `command.txt` from the repository root. Generated evidence is under `outputs/focus_find_demo/`; no generated model or dataset copy is committed.
