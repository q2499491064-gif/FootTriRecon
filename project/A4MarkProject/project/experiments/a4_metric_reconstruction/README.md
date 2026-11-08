# Phase 5 metric reconstruction experiments

Run `command.txt` from the project root. Use a new output directory on reruns;
existing runs are never overwritten. `config.yaml` documents fixed oracle
settings, not a user-supplied mesh scale. Scripts enforce the SI conversion.

- `route_decision/`: reserved location for newly generated route-decision evidence.
- `synthetic/`: nine deterministic mathematical checks, including the Route A
  solver recovering a known rigid relation with the declared unit scale.
- Generated result JSON, preflight records and route-decision evidence were removed on 2026-10-11. Scripts, configurations and protocols are retained.

The oracle uses the existing serialized official mesh and original FIND
parameters, compares topology and vertices against the Stage3 wrapper result,
transforms every camera together with the mesh, exports three formats, then
independently reloads/hashes/validates the run. No optimizer rerun, ICP,
best-fit scale, reflection, or metric accuracy improvement is claimed.

OBJ/STL numeric coordinates are mm (sidecars included); GLB coordinates are m,
with exactly one 0.001 export conversion. Canonical face indexing belongs to
OBJ. STL is triangle soup; GLB can reorder vertices without changing geometry.
The unchanged viewer presents numeric coordinates; interpret bounds with the
artifact metadata, not as an anthropometric report.

The historical Foot3D `k` is retained as provenance; original FOCUS projects
with its pinhole model. The oracle verifies invariance of that actual model,
not distortion accuracy and **not A4 validation**.

This retained historical protocol contains no current run acceptance; it cannot
justify millimetre accuracy, a dataset-level result, or a Stage4 release tag.
