"""chk180.py: files and shapes gpu180.py's plan part needs, on the CPU; and state180's launches through the real compiler path"""
import os,torch,numpy as np,cmp191 as C,gdn126 as G
for e,c in(('E168_PLAN','E191_CMP'),('E194_PLANB','E194_CMPB')):
    p=torch.load(os.environ[e],map_location='cpu',weights_only=False)['plan'];z=np.load(C.coef_path(os.environ[c]));L=G.Lay(*p[0][:2],torch.device('cpu'));print(e,len(p),type(p[0]),len(p[0]),L.H,L.w.dtype,z['ah'].shape,float(z['kap']),float(z['tau']),[sorted({int(b) for b in p[j][0]}) for j in(0,11,23)])
