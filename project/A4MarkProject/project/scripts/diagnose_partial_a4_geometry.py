"""Probe existing partial-A4 rectangle initialization by view subset."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')


from pathlib import Path
import argparse
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--non-metric-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--template",
        type=Path,
        default=PROJECT_ROOT / "third_party/FOCUS/FOCUS-main/data/find/model.pth",
    )
    parser.add_argument(
        "--sole-faces",
        type=Path,
        default=PROJECT_ROOT
        / "third_party/FOCUS/FOCUS-main/data/find/templ_sole_faces.npy",
    )
    lines = parser.add_mutually_exclusive_group()
    lines.add_argument("--external-lines", type=Path)
    lines.add_argument("--manual-a4-lines", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; choose a new diagnostic file")

    from reconstruction.partial_a4.geometry_diagnostics import diagnose_geometry
    from reconstruction.partial_a4.pipeline import load_run

    views, _, _, plane, _, source = load_run(
        args.non_metric_run,
        args.template,
        args.sole_faces,
        external_lines=args.external_lines,
        manual_a4_lines=args.manual_a4_lines,
    )
    report = diagnose_geometry(views, plane)
    report.update(
        non_metric_run=str(args.non_metric_run.resolve()),
        line_source=source["line_source"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
