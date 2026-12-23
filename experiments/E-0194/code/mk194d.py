"""mk194d.py: step 4 (DRAFT until frozen in plan.md): DB7_u1 with part of its two-bit heads near exact (8 bit, constants 0): DB7N84 = DB7's own forgetting heads (list of mk194.py / prop194.py), DB7N407 = the other two-bit heads. As mk6.py"""
import torch,json,sys,numpy as np
A='/SSD/actquant_rloop/'; R=A+'work/rloop/experiments/E-0191/calls/coef/'; p=torch.load(A+'E-0189/plans/DB7.pt',map_location='cpu',weights_only=False); z=dict(np.load(R+'DB7_u1_cmp.npz')); w=np.array([p['plan'][k][0].numpy() for k in sorted(p['plan'])])
own=np.load(A+'E-0191/out/coef/LDo_lin.npz')['a']!=0; print('own heads',own.sum(),'two bit',(own&(w==2)).sum(),'two-bit heads',(w==2).sum())
for n,ch in (('DB7N84',own&(w==2)),('DB7N407',(w==2)&~own)):
    o=dict(p); o['plan']={k:(torch.where(torch.tensor(ch[i]),torch.full_like(p['plan'][k][0],8),p['plan'][k][0]),*p['plan'][k][1:]) for i,k in enumerate(sorted(p['plan']))}; torch.save(o,A+f'E-0191/{n}.pt'); y={k:(np.where(ch,0,z[k]) if k in ('ah','bh','ch') else z[k]) for k in z}; y['plan']=n; np.savez(R+f'{n}_cmp.npz',**y); print(n,int(ch.sum()))
    for k in (0,1):
        s=json.load(open(A+f'E-0191/specs/gDB7N8_{k}.json')); s['plan']=n; json.dump(s,open(A+f'E-0191/specs/g{n}_{k}.json','w'))
    s['rows']=s['rows'][:8]; [r.update(n_end=48) for r in s['rows']]; json.dump(s,open(A+f'E-0191/specs/g{n}_s.json','w'))
