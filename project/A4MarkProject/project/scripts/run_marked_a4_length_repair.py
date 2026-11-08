"""Fresh full replay of the image-only length repair; preserves all old runs."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path(sys.executable)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--capture-confirmed',action='store_true')
    args=p.parse_args()
    if not args.capture_confirmed:p.error('Confirmed common phone/lens/zoom/framing required for this calibration entry')
    out=args.output_dir.resolve()
    if out.exists():p.error('Fresh output required; no cached geometry or predictions')
    out.mkdir(parents=True);stages={}
    def run(name,script,arguments):
        command=[str(PYTHON),'-B',str(ROOT/'scripts'/script),*map(str,arguments)]
        print('STAGE',name,flush=True)
        with (out/(name+'.log')).open('w',encoding='utf-8') as stream:
            done=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        stages[name]=dict(command=command,exit_code=done.returncode)
        (out/'stages.json').write_text(json.dumps(stages,indent=2),encoding='utf-8')
        if done.returncode:raise RuntimeError(f'{name} failed: {out/(name+".log")}')
    # The old pipeline is explicitly an initialization, not an accepted result.
    run('initialization_chain','run_marked_a4_full_pipeline.py',[
        '--input-dir',args.input_dir,'--output-dir',out/'delivery','--capture-confirmed','--iterations',1000])
    run('lossless_prediction','predict_marked_a4_float.py',['--run-dir',out/'delivery','--output-dir',out/'length_float_predictions'])
    run('lossless_baseline','run_marked_a4_float_baseline.py',[
        '--run-dir',out/'delivery','--float-dir',out/'length_float_predictions','--output-dir',out/'length_float_baseline'])
    candidate=out/'length_surface_repair_v2'
    run('surface_repair','refit_marked_a4_surface.py',['--run-dir',out/'delivery','--float-dir',out/'length_float_predictions',
        '--output-dir',candidate,'--blocks',24,'--steps',50,'--view-poses'])
    run('read_only_comparison','audit_marked_a4_length.py',['--root',out,'--output-dir',out/'comparison'])
    run('render','visualize_mesh.py',[candidate/'candidate_mm.obj','--width',900,'--height',650])
    comparison=json.loads((out/'comparison/comparison.json').read_text())['candidates']['length_surface_repair_v2']
    record=dict(chain_status='FRESH_FULL_REPAIR_CHAIN_COMPLETED',selected_candidate=str(candidate),
        model_measurements=json.loads((candidate/'result.json').read_text())['model_measurements'],
        geometry=dict(physical_contact_qc=comparison['physical_contact_qc'],watertight=comparison['watertight'],
            outward=comparison['outward'],components=comparison['components'],glb_roundtrip_max_mm=comparison['glb_roundtrip_max_mm']),
        formal_measurements='DISABLED',accuracy='UNVERIFIED',metric_acceptance='NOT_ACCEPTED_FOR_MILLIMETRE_ACCURACY',
        length_endpoint_validation='UNVERIFIED',reference_dimensions_used=False,
        geometry_is_not_an_accuracy_certificate=True,source_input_hashes={v:sha(args.input_dir/(v+'.jpg')) for v in ('top','medial','lateral')},
        output_sha256={str(path.relative_to(out)):sha(path) for folder in (candidate,out/'length_float_predictions',out/'comparison')
            for path in sorted(folder.rglob('*')) if path.is_file()},
        source_sha256={str(path.relative_to(ROOT)):sha(path) for folder in (ROOT/'reconstruction/marked_a4',ROOT/'tests')
            for path in sorted(folder.glob('*marked_a4*.py') if folder.name=='tests' else folder.glob('*.py'))},
        script_sha256={str(path.relative_to(ROOT)):sha(path) for path in sorted((ROOT/'scripts').glob('*marked_a4*.py'))},
        checkpoint_sha256={str(path):sha(path) for path in (
            (Path(__file__).resolve().parents[1] / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth'),
            (Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime/data/find/model.pth'))})
    (out/'repair_frozen.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps({key:record[key] for key in ('chain_status','selected_candidate','model_measurements','geometry','metric_acceptance')},indent=2))


if __name__=='__main__':main()
