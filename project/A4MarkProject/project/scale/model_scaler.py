"""Phase5 command boundary; accepts camera evidence, never a manual scale."""
import argparse
import json
from pathlib import Path
from scale.metric_transform import read_strict_json, write_strict_json
from reconstruction.metric_reconstruction.pipeline import reconstruct_metric
from reconstruction.metric_reconstruction.exporter import export_metric_result
from reconstruction.metric_reconstruction.validator import validate_exported_run


def main(argv=None):
    parser=argparse.ArgumentParser(description='Convert a verified metric-camera FOCUS/FIND artifact to OBJ/GLB/STL.')
    parser.add_argument('--artifact',type=Path,required=True)
    parser.add_argument('--camera-metric',type=Path,required=True)
    parser.add_argument('--reference-cameras',type=Path)
    parser.add_argument('--provenance',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.output_dir.exists():raise FileExistsError('Output run already exists: '+str(args.output_dir))
    try:
        result=reconstruct_metric(args.artifact,read_strict_json(args.camera_metric),read_strict_json(args.provenance),
                    reference_cameras=read_strict_json(args.reference_cameras) if args.reference_cameras else None)
        folder=export_metric_result(result,args.output_dir)
        acceptance=validate_exported_run(folder)
    except Exception as error:
        # Failure is recorded and re-raised, never converted into a successful mesh.
        write_strict_json(args.output_dir.with_name(args.output_dir.name+'.failure.json'),
                          {'status':'FAIL','error':str(error),'exception_type':type(error).__name__,
                           'confidence':0.,'output_dir':str(args.output_dir)})
        raise
    print(json.dumps({'status':acceptance['status'],'output_dir':str(folder),
                      'projection_max_error_px':acceptance['projection_max_error_px']},allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
