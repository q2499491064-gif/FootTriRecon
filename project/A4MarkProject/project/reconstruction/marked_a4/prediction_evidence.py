"""Lossless model evidence; visualization PNGs are not uncertainty storage."""
import numpy as np


def load_float_evidence(path):
    with np.load(path,allow_pickle=False) as source:
        fields={key:source[key].copy() for key in ('TOC','TOC_unc_log_var','hm','norm_rgb','rgb')}
        normal_kappa=source['norm_unc'].copy() if 'norm_unc' in source else None
    if not all(np.isfinite(value).all() for value in fields.values()):
        raise ValueError('Prediction fields must be finite')
    shape=fields['TOC'].shape
    if len(shape)!=3 or shape[0]!=3 or fields['TOC_unc_log_var'].shape!=shape:
        raise ValueError('Three aligned TOC/uncertainty channels required')
    if normal_kappa is not None and (normal_kappa.shape!=(1,*shape[1:]) or
            not np.isfinite(normal_kappa).all() or np.any(normal_kappa<0)):
        raise ValueError('Finite nonnegative aligned normal concentration required')
    std=np.exp(fields['TOC_unc_log_var']*.5).transpose(1,2,0)
    if not np.isfinite(std).all() or np.any(std<=0):raise ValueError('Finite positive uncertainty required')
    return dict(toc=fields['TOC'].transpose(1,2,0),toc_std=std,
                hm=fields['hm'][0],norm_rgb=fields['norm_rgb'].transpose(1,2,0),
                rgb=fields['rgb'].transpose(1,2,0),normal_kappa=normal_kappa)


def decode_float_toc(data,mask,minimum,maximum,max_points=3000):
    minimum=np.asarray(minimum,float);maximum=np.asarray(maximum,float)
    if minimum.shape!=(3,) or maximum.shape!=(3,) or not np.isfinite(minimum).all() or not np.isfinite(maximum).all() or np.any(maximum<=minimum):
        raise ValueError('Finite increasing template bounds required')
    if data['toc'].shape[:2]!=mask.shape:raise ValueError('Evidence/mask size mismatch')
    y,x=np.nonzero(mask)
    if len(x)==0:raise ValueError('No foreground')
    selected=np.linspace(0,len(x)-1,min(len(x),max_points)).astype(int);x=x[selected];y=y[selected]
    points=data['toc'][y,x]*(maximum-minimum)+minimum
    object_std=data['toc_std'][y,x]*(maximum-minimum)
    return points,np.column_stack([x,y]).astype(float),object_std
