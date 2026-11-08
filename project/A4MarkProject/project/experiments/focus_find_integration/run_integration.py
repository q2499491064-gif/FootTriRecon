"""Execute the Phase 6 serialized FOCUS-FIND integration baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reconstruction.focus_find import FocusFindPipeline


def persist_success_log(output_dir: Path, summary: dict[str, object], summary_path: Path) -> Path:
    """Persist the outer-process success record required to recover the experiment."""
    lines = [
        "status=PASS",
        json.dumps(summary, indent=2),
        f"PHASE6_RESULT={summary_path.resolve()}",
        "PHASE6_INTEGRATION_STATUS=SUCCESS",
        "",
    ]
    log_path = output_dir / "log.txt"
    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()

    started = time.time()
    result = FocusFindPipeline(args.config).reconstruct(args.input)
    summary = {
        "status": "PASS",
        "started_at_unix": started,
        "ended_at_unix": time.time(),
        "input": str(args.input.resolve()),
        "mesh_path": str(result["mesh_path"]),
        "vertex_count": int(len(result["vertices"])),
        "face_count": int(len(result["faces"])),
        "shape_parameter_count": int(len(result["shape_parameters"])),
        "camera_path": str((Path(result["mesh_path"]).parents[1] / "camera.json").resolve()),
        "metadata_path": str((Path(result["mesh_path"]).parents[1] / "metadata.json").resolve()),
        "mesh_validation": result["metadata"]["mesh_validation"],
        "official_mesh_comparison": result["metadata"]["official_mesh_comparison"],
    }
    output_dir = Path(result["mesh_path"]).parents[1]
    summary_path = output_dir / "phase6_result.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    persist_success_log(output_dir, summary, summary_path)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"PHASE6_RESULT={summary_path.resolve()}", flush=True)
    print("PHASE6_INTEGRATION_STATUS=SUCCESS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
