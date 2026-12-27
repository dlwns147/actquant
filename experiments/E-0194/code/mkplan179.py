"""mkplan179.py (container, CPU): E-0194/G79<cap>.pt = E-0189's DB7.pt with the widths of wid179g.json (sched179.py specs, arm G). Only widths differ. A file on disk is compared, never replaced"""
import json,os,copy,torch,numpy as np
A='/SSD/actquant_rloop/';H=os.path.dirname(os.path.abspath(__file__));L=lambda f:torch.load(f,map_location='cpu',weights_only=False);T=L(A+'E-0189/plans/DB7.pt');K=sorted(T['plan'],key=int);bits=lambda e:np.concatenate([np.asarray(e['plan'][k][0]) for k in K]).astype(int)
for n,w in json.load(open(H+'/wid179g.json')).items():
    f=A+f'E-0194/{n}.pt';w=np.array(w);e=copy.deepcopy(T)
    for i,k in enumerate(K): b,*r=e['plan'][k];e['plan'][k]=type(e['plan'][k])([torch.as_tensor(w[32*i:32*i+32]).to(b.dtype),*r])
    assert (bits(e)==w).all()
    if os.path.exists(f): assert (bits(L(f))==w).all(),(f,'other widths')
    else: torch.save(e,f)
    print(n,{int(v):int((w==v).sum()) for v in np.unique(w)},f)
