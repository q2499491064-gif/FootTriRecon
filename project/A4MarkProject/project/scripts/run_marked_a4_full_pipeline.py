"""Fresh, hashed end-to-end marked-A4 experiment without foot GT inputs."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path(sys.executable)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--capture-confirmed',action='store_true')
    p.add_argument('--iterations',type=int,default=1000);args=p.parse_args()
    if not args.capture_confirmed:
        p.error('Confirm same phone, lens, zoom and framing before enabling shared calibration')
    out=args.output_dir.resolve()
    if out.exists():p.error('Choose a new output directory')
    out.mkdir(parents=True);frozen=out/'frozen_input';frozen.mkdir()
    inputs={}
    for view in ('top','medial','lateral'):
        original=args.input_dir/(view+'.jpg');copy=frozen/original.name
        shutil.copy2(original,copy)
        if sha(original)!=sha(copy):raise RuntimeError('Byte-exact input freezing failed')
        inputs[view]=dict(source=str(original.resolve()),frozen=str(copy),sha256=sha(copy))
    (out/'input_manifest.json').write_text(json.dumps(inputs,indent=2),encoding='utf-8')
    stages={}
    def execute(name,script,arguments):
        command=[str(PYTHON),'-B',str(ROOT/'scripts'/script),*map(str,arguments)]
        print('STAGE',name,flush=True)
        (out/(name+'_command.txt')).write_text(subprocess.list2cmdline(command),encoding='utf-8')
        with (out/(name+'.log')).open('w',encoding='utf-8') as log:
            done=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        stages[name]=dict(exit_code=done.returncode,log=str(out/(name+'.log')))
        (out/'stages.json').write_text(json.dumps(stages,indent=2),encoding='utf-8')
        if done.returncode:raise RuntimeError(f'{name} failed; see {out/(name+".log")}')
    execute('calibration','calibrate_marked_a4.py',['--input-dir',frozen,'--output-dir',out/'calibration'])
    calibration=out/'calibration/calibration_hypotheses.json'
    execute('base','run_marked_a4_reconstruction.py',['--input-dir',frozen,'--calibration',calibration,
        '--output-dir',out/'base','--capture-confirmed'])
    execute('contact','refine_marked_a4_contact.py',['--run-dir',out/'base','--output-dir',out/'contact'])
    execute('find_refit','refit_marked_a4_find.py',['--base-run',out/'base','--contact-run',out/'contact',
        '--output-dir',out/'final','--iterations',args.iterations])
    execute('qc','audit_marked_a4_reconstruction.py',[out/'final'])
    execute('sensitivity','check_marked_a4_calibration_sensitivity.py',[calibration,out/'final',out/'calibration_sensitivity.json'])
    execute('render','visualize_mesh.py',[out/'final/candidate_mm.obj','--width','900','--height','650'])
    frozen_files={}
    for folder in (out/'frozen_input',out/'calibration',out/'final'):
        for file in folder.rglob('*'):
            if file.is_file():frozen_files[str(file.relative_to(out))]=sha(file)
    for file in (out/'base/camera_estimate.json',out/'calibration_sensitivity.json'):
        frozen_files[str(file.relative_to(out))]=sha(file)
    record=dict(input=inputs,frozen_output_sha256=frozen_files,
        source_code_sha256={str(file.relative_to(ROOT)):sha(file)
            for file in [ROOT/'reconstruction/marked_a4/geometry.py',ROOT/'tests/test_marked_a4.py',*sorted((ROOT/'scripts').glob('*marked_a4*.py'))]},
        checkpoint_sha256={str(file):sha(file) for file in [
            (Path(__file__).resolve().parents[1] / 'pretrained/FOCUS_TOC/densedepth_toc_predictor.pth'),
            (Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime/data/find/model.pth')]},
        foot_GT_used=False,prediction_frozen_before_any_reference_comparison=True,
        accuracy_status='UNVERIFIED',capture_metadata_confirmed_by_user=True)
    (out/'prediction_frozen.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('FINAL_CANDIDATE',out/'final/candidate_mm.obj',flush=True)
    print('ACCURACY_UNVERIFIED; geometric QC is separate from measured accuracy',flush=True)


if __name__=='__main__':main()
