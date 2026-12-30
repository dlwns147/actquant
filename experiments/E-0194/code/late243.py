"""late243.py (host, post hoc, p149): step 243's REAL gradual queues read by position between the first step (t) and the end (e): is the learned price N (or T) below X late, though worse in sum?"""
import json,numpy as np,os
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_s';I=json.load(open('../info243.json'));LIM=dict(N4=5120,N8=12288);M={}
for k in range(1,9):
    z=np.load(D+f'{k}.jsonl.sx.npz')
    for f in z.files:
        if '_243' in f:
            q,a=f[:-2].split('_243')
            if a!='R': e,t=I[f];M.setdefault(a,{})[q]=(z[f][:,2],t,min(e,LIM[a[1:3]]))
G=sorted(M['XN4_50'])
for c in('N4','N8'):
  for r in(50,60):
    for u in 'NT':
        o=[]
        for lo,hi in((0,.25),(.25,.5),(.5,.75),(.75,1),(.9,1)):
            x=[];y=[]
            for g in G:
                v,t,e=M[f'X{c}_{r}'][g];w,t2,e2=M[f'{u}{c}_{r}'][g];E=min(e,e2)
                if E-t<512: continue
                a,b=t+int(lo*(E-t)),t+int(hi*(E-t));x.append(v[a:b].sum());y.append(w[a:b].sum())
            x,y=np.array(x),np.array(y);ix=np.random.default_rng(0).integers(0,len(x),(10000,len(x)));q=y[ix].sum(1)/x[ix].sum(1);o.append(f'{lo}-{hi}: {y.sum()/x.sum():.2f} [{np.quantile(q,.025):.2f}, {np.quantile(q,.975):.2f}]')
        print(c,r,u,'/X n',len(x),' | '.join(o))
