import numpy as np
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
