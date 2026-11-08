"""Blank A4 + three phone views -> frozen FIND -> joint metric registration."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

from pathlib import Path
import argparse
import json
import sys

PROJECT_ROOT=Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0,str(PROJECT_ROOT))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--non-metric-run',type=Path,help='Reuse a corrected native FOCUS/FIND run')
    source.add_argument('--input-dir',type=Path,help='Three-view source with the existing non-metric input contract')
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--config',type=Path,default=PROJECT_ROOT/'experiments/phase5_non_metric_reconstruction/config.yaml')
    parser.add_argument('--template',type=Path,default=PROJECT_ROOT/'third_party/FOCUS/FOCUS-main/data/find/model.pth',help='Exact FIND checkpoint (preferred) or topology-aligned OBJ')
    parser.add_argument('--sole-faces',type=Path,default=PROJECT_ROOT/'third_party/FOCUS/FOCUS-main/data/find/templ_sole_faces.npy')
    lines=parser.add_mutually_exclusive_group()
    lines.add_argument('--external-lines',type=Path,help='Existing external detector output; mask and appearance filters apply')
    lines.add_argument('--manual-a4-lines',type=Path,help='Verified visible-edge annotations with metadata; no detector/mask/appearance filtering')
    args=parser.parse_args(argv)
    if args.manual_a4_lines is not None and args.input_dir is not None:
        parser.error('manual-a4-lines requires --non-metric-run matching the annotation metadata')
    if args.output_dir.exists(): parser.error('Output directory already exists; choose a new run')
    from reconstruction.partial_a4.pipeline import run_partial_a4
    run=args.non_metric_run
    if args.input_dir:
        from scripts.run_phase5_non_metric_reconstruction import run_validation
        run=PROJECT_ROOT/'outputs/phase5_non_metric_reconstruction'/(args.output_dir.name+'_native')
        print('Running native FOCUS/TOC-PnP/FIND reconstruction...',flush=True)
        run_validation(input_dir=args.input_dir,output_dir=run,config=args.config)
    print('Fitting partial A4 lines and joint Sim(3)...',flush=True)
    try:
        result=run_partial_a4(run,args.output_dir,template_path=args.template,
                             sole_faces_path=args.sole_faces,external_lines=args.external_lines,
                             manual_a4_lines=args.manual_a4_lines)
    except (ValueError,FileNotFoundError) as error:
        print(json.dumps({'status':'INPUT_ERROR','reason':str(error)},ensure_ascii=False),file=sys.stderr)
        return 1
    print(json.dumps({'SCALE_STATUS':result.diagnostics['SCALE_STATUS'],
                      'reasons':result.diagnostics['reasons'],'output':str(args.output_dir.resolve())},indent=2))
    return 0 if result.accepted else 2


if __name__=='__main__': raise SystemExit(main())
