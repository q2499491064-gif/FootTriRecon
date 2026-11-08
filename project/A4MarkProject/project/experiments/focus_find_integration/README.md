# Phase 6 FOCUS-FIND Integration

This experiment validates the environment boundary and parameter connection,
not the Phase 7 end-to-end RGB baseline. It reuses the validated Phase 3
predictions for Foot3D Multiview sample `0037` and runs the unmodified official
FOCUS-O optimizer in `a4scale-focus`.

The project-owned isolated runtime captures the optimized FIND shape, pose, and
registration tensors without editing upstream code. The main `a4scale-foot`
process then applies the audited TOC-to-template affine and asks the existing
`FINDWrapper` to decode those exact parameters. Both the official FOCUS-O mesh
and the wrapper-decoded mesh are validated for finite geometry, topology,
watertightness, connectedness, and coordinate range.

All generated files and logs are kept under the ignored `outputs/` directory;
the tracked files here preserve the exact configuration, command, environment,
and acceptance summary.

Three rejected attempts are retained beside the accepted run: the first exposed
the runner import path, the second an incorrect input extension in the command,
and the third showed that pytest's path injection had hidden a missing
PyTorch3D module in the main process. The accepted implementation removes that
implicit dependency from parameter-only decoding with an equivalent pure-Torch
XYZ Euler transform, covered by both a clean-subprocess regression and the
existing PyTorch3D equivalence test.
