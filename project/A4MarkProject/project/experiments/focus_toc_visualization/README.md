# FOCUS TOC Visualization

Phase 5 visualizes one validated FOCUS prediction without changing its stored
orientation or values. The frozen sample is Foot3D Multiview `0037`, view
`IMG_6342`.

The output sheet uses a shared pixel grid:

1. original RGB, raw RGB-encoded TOC, and its foreground mask;
2. the raw X/red, Y/green, and Z/blue channels.

The standalone `toc_heatmap.png` is a lossless re-encoding of the decoded raw
TOC pixels, not a corrected or recolored prediction. Visual review found no
suspected flip, transpose, crop, or channel swap. The first run was retained as
`IMG_6342_attempt_001_runpy_warning`; it was rejected because package startup
emitted a warning. The warning-free rerun is the accepted artifact.

Generated artifacts remain under the ignored `outputs/` tree. Their paths,
hashes, contract, and review result are frozen in `results.json`.
