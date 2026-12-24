"""mk194u.py: step 16 specs. The 44 maths prefixes x 4 samples of step 13 in the REAL codec: kR_DB7.json (528 rows = arms D0 unchanged, D22 = HX1017's own 22 heads get the extra old-content loss a(HX1017) - a(DB7), D22c = the same amounts moved to control heads) and kR_HX.json (HX1017 + rsr, 176 rows).
Control: same layer, nearest native memory (log), not one of the 22, DB7 gives it more than 2 bit and it keeps its content there (a > -.01); one to one. Chosen from memory alone; no effect estimate used. Also kR_s.json (smoke, 12 rows)"""
import json,copy,numpy as np
from scipy.optimize import linear_sum_assignment as LSA
import torch
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';a={n:np.load(C+n+'_lin.npz')['a'] for n in('HX1017','DB7','L22','S77')};P=torch.load(R+'E-0189/plans/DB7.pt',weights_only=False,map_location='cpu')['plan'];W=np.stack([np.asarray(P[k][0]) for k in sorted(P)]).astype(int)
g=np.load(R+'work/rloop/experiments/E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);mem=1/np.clip(-g[...,0,1]/g[...,0,0],1e-4,None);T=a['L22']!=0;assert T.sum()==22;X=np.where(T,np.minimum(a['HX1017']-a['DB7'],0),0);Y=np.zeros_like(X);n=0
for l in range(24):
    t=np.where(T[l])[0]
    if not len(t): continue
    c=np.where(~T[l]&(W[l]>2)&(a['DB7'][l]>-.01))[0];i,j=LSA(np.abs(np.log(mem[l][t])[:,None]-np.log(mem[l][c])[None]))
    for u,v in zip(t[i],c[j]): Y[l,v]=X[l,u];print(f'{l}.{u} memory {mem[l,u]:.0f} width {W[l,u]} loss {X[l,u]:+.3f} -> {l}.{v} memory {mem[l,v]:.0f} width {W[l,v]} own {a["DB7"][l,v]:+.3f} slowest77 {a["S77"][l,v]<-.01}');n+=1
assert n==22 and abs(X.sum()-Y.sum())<1e-6;s=lambda A:sum(1/(1/mem[A]+.0));print('widths of the 22 in DB7',W[T].tolist(),'median memory',np.median(mem[T]),np.median(mem[Y<0]));np.savez(C+'RES16.npz',D22=X,D22c=Y,mem=mem)
J=json.load(open(R+'E-0191/specs/k_EX.json'));F=lambda x,m:dict(x,rid=x['rid']+'_'+m,actions=[],sched=[[1,['rsr']]],meta=dict(x['meta'],res=m))
Q=dict(J,plan='DB7',rows=[F(x,m) for x in J['rows'] for m in('D0','D22','D22c')]);json.dump(Q,open(R+'E-0191/specs/kR_DB7.json','w'));json.dump(dict(J,rows=[F(x,'HX') for x in J['rows']]),open(R+'E-0191/specs/kR_HX.json','w'))
q=[dict(x,hist=x['hist'][:400],t_b=400,n_end=460) for x in Q['rows'][:12]];json.dump(dict(Q,rows=q),open(R+'E-0191/specs/kR_s.json','w'));print('rows',len(Q['rows']),len(J['rows']))
