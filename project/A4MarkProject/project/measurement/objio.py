import os

import numpy as np


def gt_root(P):
    """Foot3D Multiview GT directory under a data root: <P>/foot3d_mv or <P>/Foot3D/Multiview (FootTriRecon-data layout)."""
    for sub in ('foot3d_mv', 'Foot3D/Multiview'):
        if os.path.isdir(f'{P}/{sub}'):
            return f'{P}/{sub}'
    raise FileNotFoundError(f'no foot3d_mv/ or Foot3D/Multiview/ under {P}')


def load_obj(path):
    v=[]; f=[]
    with open(path,'r',errors='ignore') as fh:
        for line in fh:
            if line.startswith('v '):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                idx=[int(t.split('/')[0]) for t in line.split()[1:]]
                for k in range(1,len(idx)-1):
                    f.append([idx[0],idx[k],idx[k+1]])
    v=np.array(v); f=np.array(f)-1
    return v,f
