"""mk6.py: step 6 plans DB7N8 (2 bit -> 8), DB7H8 (others -> 8), constants DB7_u1 with 0 in the heads made near exact, specs = DB7's (dDBR_k) with the plan name changed; smoke spec: 8 rows, 48 tokens"""
import torch,json,numpy as np
A='/SSD/actquant_rloop/'; R=A+'work/rloop/experiments/E-0191/calls/coef/'; p=torch.load(A+'E-0189/plans/DB7.pt',map_location='cpu',weights_only=False); z=dict(np.load(R+'DB7_u1_cmp.npz')); w=np.array([p['plan'][k][0].numpy() for k in sorted(p['plan'])])
for n,ch in (('DB7N8',w==2),('DB7H8',w>2)):
    q=dict(p); q['plan']={k:(torch.where(torch.tensor(ch[i]),torch.full_like(p['plan'][k][0],8),p['plan'][k][0]),*p['plan'][k][1:]) for i,k in enumerate(sorted(p['plan']))}; torch.save(q,A+f'E-0191/{n}.pt'); y={k:(np.where(ch,0,z[k]) if k in ('ah','bh','ch') else z[k]) for k in z}; y['plan']=n; np.savez(R+f'{n}_cmp.npz',**y); v=np.array([q['plan'][k][0].numpy() for k in sorted(q['plan'])]); print(n,{int(b):int((v==b).sum()) for b in np.unique(v)},'dtype',q['plan'][0][0].dtype,'heads corrected',int((abs(y['bh'])+abs(y['ch'])>0).sum()))
    for k in (0,1):
        s=json.load(open(A+f'E-0190/specs/dDBR_{k}.json')); print({x:s[x] for x in s if x!='rows'} if k==0 else ''); s['plan']=n; json.dump(s,open(A+f'E-0191/specs/g{n}_{k}.json','w'))
    s['rows']=s['rows'][:8]; [r.update(n_end=48) for r in s['rows']]; json.dump(s,open(A+f'E-0191/specs/g{n}_s.json','w'))
