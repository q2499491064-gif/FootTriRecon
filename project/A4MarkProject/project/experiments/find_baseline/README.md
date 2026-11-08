# FIND Foot3D baseline

**Status: PASS.** This project-owned record preserves the completed Phase D evaluation: frozen FIND parametric-foot fitting on the real Foot3D `0015-A` sample (Left, T-Pose). It is a reproducibility record, not a new fit, training run, or model change.

## Input and output

The immutable source is `third_party/Foot3D/Meshes/drive-download-20260901T070059Z-1-001/Meshes_sliced/0015/A/0015-A.obj`; its project raw copy is `datasets/Foot3D/raw/0015-A/0015-A.obj`, and the Phase D processed input is `datasets/Foot3D/processed/0015-A/input.obj`. The ignored Phase D outputs are under `outputs/find_foot3d/`: `input.obj`, `fitted.obj`, `parameters.npy`, `metadata.json`, `log.txt`, and `visualization.png`.

This record’s [configuration](config.yaml) and [results](results.json) use repository-relative paths. The original Phase D report is [docs/FIND_FOOT3D_RESULT.md](../../docs/FIND_FOOT3D_RESULT.md); environment provenance is [docs/FIND_ENVIRONMENT.md](../../docs/FIND_ENVIRONMENT.md).

## Reproduce through the project wrapper

Run this from the repository root with the Phase D interpreter. The nested `wrapper_config` deliberately contains only the schema accepted by `reconstruction.find.FINDConfig`; the surrounding fields are experiment provenance.

```powershell
@'
from pathlib import Path
import yaml
from reconstruction.find import FINDWrapper

record = yaml.safe_load(Path("experiments/find_baseline/config.yaml").read_text(encoding="utf-8"))
wrapper = FINDWrapper()
wrapper.initialize(record["wrapper_config"])
result = wrapper.fit(record["input"]["processed_obj"])
print(result["output_mesh_path"])
'@ | D:\Miniconda\envs\find-env\python.exe -
```

The wrapper preprocesses its input and exports its own deterministic wrapper-named OBJ beneath `output_dir`; the recorded Phase D artifacts above are retained as the historical evaluation evidence. The original evaluation used seed `20260905`, 150 iterations, 2,048 sampled points, shape/pose LR `2e-3`, and registration LR `1e-3`.

## Frozen boundary and interpretation

The checkpoint `third_party/FOCUS/FOCUS-main/data/find/model.pth` is SHA-256 `d53ecea1be9a5976815cfce8211d566bcb40f6a130450aee2c98c0518339ef76`. Its weights, Fourier encoding, and template remain frozen; only the 100D shape, 100D pose, and 9D registration latents are fitted. No FIND training occurs.

Phase D reduced the sampled Chamfer from `0.0005303181824274361 m²` to `0.00009985773067455739 m²` (81.17022308805696%); the independent 8,192-point check was `0.0000847475 m²`. This is a one-sample, 150-step baseline: it demonstrates aligned fixed-topology output, but local contour error remains and it is not a claim of population-level accuracy or network training quality.
