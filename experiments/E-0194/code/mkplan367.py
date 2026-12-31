"""mkplan367.py (container or host, CPU): plan files G79u8 u6 u4 u3 u2 = E-0189's DB7.pt with ONE width for all 768 heads (the engine takes widths and code sizes from it; its row weights are not used by the asymmetric code). A file on disk is compared, never replaced"""
import os,copy,torch,numpy as np
A=next(d for d in('/SSD/actquant_rloop/','/data-store1/leesangjun/SSD/SJ/actquant_rloop/') if os.path.exists(d+'E-0189/plans/DB7.pt'));L=lambda f:torch.load(f,map_location='cpu',weights_only=False);T=L(A+'E-0189/plans/DB7.pt');K=sorted(T['plan'],key=int);bits=lambda e:np.concatenate([np.asarray(e['plan'][k][0]) for k in K]).astype(int)
for w in(8,6,4,3,2):
    f=A+f'E-0194/G79u{w}.pt';e=copy.deepcopy(T)
    for k in K: b,*r=e['plan'][k];e['plan'][k]=type(e['plan'][k])([torch.full_like(torch.as_tensor(b),w),*r])
    assert bits(e).tolist()==[w]*768
    if os.path.exists(f): assert (bits(L(f))==w).all(),(f,'other widths')
    else: t=f+f'.{os.getpid()}';torch.save(e,t);os.replace(t,f)
    print(f,w)
