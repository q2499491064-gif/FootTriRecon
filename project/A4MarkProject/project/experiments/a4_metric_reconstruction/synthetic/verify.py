"""Nine deterministic engineering checks; not an A4 accuracy experiment."""
import argparse
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scale.metric_transform import MetricTransform, write_strict_json
from scale.metric_frame_alignment import solve_camera_frame
from reconstruction.metric_reconstruction.validator import project
from reconstruction.metric_reconstruction.pipeline import file_hash


def run_synthetic(directory):
    rng=np.random.default_rng(20260910);points=rng.uniform(-.1,.1,(100,3))
    R=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    t=np.array([20.,-40.,60.]);tests={}
    def transform(scale=1000.,rotation=R,translation=t,source_unit='m',target_unit='mm'):
        return MetricTransform('source','target',scale,rotation,translation,source_unit,target_unit,
                               'synthetic',{'source':'fixed analytic geometry'})
    def check(name,error,tolerance,**extra):
        if error>tolerance:raise AssertionError(name+': '+str(error))
        tests[name]={'status':'PASS','max_error':float(error),'tolerance':tolerance,**extra}
    identity=transform(1.,np.eye(3),np.zeros(3),'m','m')
    check('identity',np.max(np.abs(identity.apply_points(points)-points)),0.)
    known=transform();transformed=known.apply_points(points)
    centres=np.array([[0.,0.,-1.],[1.,0.,-1.],[0.,1.,-1.]])
    source={str(i):{'R':np.eye(3),'C':c} for i,c in enumerate(centres)}
    target={str(i):{'R':R.T,'C':1000*R@c+t} for i,c in enumerate(centres)}
    recovered=solve_camera_frame(source,target,source_frame='source',target_frame='target',source_unit='m',target_unit='mm')
    check('known_similarity',np.max(np.abs(recovered.apply_points(points)-transformed)),1e-10,
          scale_error=abs(recovered.scale-1000.),rotation_error=float(np.max(np.abs(recovered.rotation_3x3-R))),
          translation_error_mm=float(np.linalg.norm(recovered.translation-t)),
          note='Route A scale is the declared SI factor; arbitrary unknown-scale recovery is intentionally unsupported')
    check('inverse',np.max(np.abs(known.inverse().apply_points(transformed)-points)),1e-13)
    camera={'R':np.eye(3),'T':np.array([0.,0.,1.]),'cx':240.,'cy':320.,'f':500.}
    changed=dict(camera,R=R.T,T=1000*camera['T']-R.T@t)
    error=float(np.max(np.abs(project(points,camera)-project(transformed,changed))))
    check('projection',error,1e-8,max_error_px=error)
    for name,code,operation in [
        ('reflection','REFLECTION_DETECTED',lambda:transform(rotation=np.diag([-1.,1.,1.]))),
        ('negative_scale','NEGATIVE_SCALE',lambda:transform(scale=-1.)),
        ('degenerate_cameras','CAMERA_ALIGNMENT_DEGENERATE',lambda:solve_camera_frame(
            {str(i):{'R':np.eye(3),'C':[float(i),0.,0.]} for i in range(3)},target,
            source_frame='source',target_frame='target',source_unit='m',target_unit='mm'))]:
        try:operation()
        except ValueError as exc:
            if code not in str(exc):raise
            tests[name]={'status':'PASS','expected_error':code}
        else:raise AssertionError(name+' was not rejected')
    unit=transform(rotation=np.eye(3),translation=np.zeros(3))
    check('unit_roundtrip',np.max(np.abs(unit.inverse().apply_points(unit.apply_points(points))-points)),1e-14)
    with tempfile.TemporaryDirectory() as temporary:
        path=Path(temporary)/'atomic.json';write_strict_json(path,{'original':True});before=path.read_bytes()
        try:write_strict_json(path,{'value':float('nan')})
        except ValueError:pass
        else:raise AssertionError('NaN was accepted')
        assert path.read_bytes()==before
        tests['strict_json']={'status':'PASS','NaN_rejected':True,'original_file_preserved':True}
    result={'schema_version':'phase5-synthetic-1','label':'SYNTHETIC_ENGINEERING','seed':20260910,
            'command':'D:/Miniconda/envs/a4scale-foot/python.exe experiments/a4_metric_reconstruction/synthetic/verify.py',
            'script_sha256':file_hash(__file__),'status':'PASS','tests':tests}
    write_strict_json(Path(directory)/'results.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(Path(__file__).parent))
    args=parser.parse_args();result=run_synthetic(args.output)
    print('PASS: '+str(len(result['tests']))+' synthetic contracts')
