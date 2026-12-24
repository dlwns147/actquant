"""read24.py (post hoc, step 24): E77 - S77 on prompts whose text gave E and on the other prompts; and what the earlier closing costs: samples exact had right that are lost"""
import json,glob,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/'
def L(a,k): return json.load(open(max(glob.glob(D+f'cache/{a}_{k}_*.json'),key=os.path.getmtime)))
V={a:[L(a,k) for k in(0,1)] for a in('EX','S77','E77','L22')};P=sorted(set.intersection(*[set(z) for v in V.values() for z in v]))
S={str(x).split('_')[0] for f in glob.glob(D+'r9_q*.npz') for x in np.load(f)['rid']};print('prompts',len(P),'that gave E',len(S&set(P)))
f=lambda a:np.array([[[np.nan if q is None else q for q in V[a][k][p]] for k in(0,1)] for p in P],float);M={a:f(a) for a in V};rg=np.random.default_rng(0)
for n,I in(('all',np.ones(len(P),bool)),('gave E',np.array([p in S for p in P])),('held out',np.array([p not in S for p in P]))):
    J=rg.integers(0,I.sum(),(4000,I.sum()));print('##',n,int(I.sum()),'maths',int((~np.isnan(M['EX'][I][:,0,1])).sum()))
    for a,b in(('E77','S77'),('E77','EX')):
        for i,m in((0,'closed'),(1,'right'),(2,'wrong finished')): d=(M[a]-M[b])[I][...,i].mean(1);print(f'  {a} - {b} {m} {np.nanmean(d):+.1f} [{np.nanpercentile(np.nanmean(d[J],1),2.5):.1f}, {np.nanpercentile(np.nanmean(d[J],1),97.5):.1f}]')
for a in('S77','E77','L22'):
    e=M['EX'][...,1];x=M[a][...,1];w=M[a][...,2];ok=~np.isnan(e);print(a,'samples exact right',int((e[ok]==100).sum()),'still right',int((x[ok]==100)[e[ok]==100].sum()),'now finished wrong',int((w[ok]==100)[e[ok]==100].sum()),'| right among finished %.1f'%(100*(x[ok]==100).sum()/((x[ok]==100)|(w[ok]==100)).sum()))
e=M['EX'];ok=~np.isnan(e[...,1]);print('EX right among finished %.1f'%(100*(e[ok][:,1]==100).sum()/(e[ok][:,0]==100).sum()))
