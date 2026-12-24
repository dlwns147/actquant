"""score69.py: step 69. HC with layers 8-15 (J1) / 16-23 (J2) freed of the error beyond the mean law, against the same in F1u (K1, K2); frozen reading of plan.md"""
import json,glob,numpy as np
A='/SSD/actquant_rloop/';C=248069;rg=np.random.default_rng(0)
def rd(p):
    o={}
    for f in sorted(glob.glob(A+p)):
        for r in map(json.loads,open(f)):
            if r['meta']['task']=='zebra': o[r['group']]=(100.*(C in r['gen'][:4096]),len(r['meta']['gold']['rows']))
    assert len(o)==546,(p,len(o));return o
V=dict(F1u=rd('E-0194/b/F1u_0[0-7].jsonl'),HC=rd('E-0194/b/HC_0[0-7].jsonl'),HU=rd('E-0191/out/f/t66_HU_[0-3].jsonl'),**{k:rd(f'E-0191/out/f/t68_{k}_[0-3].jsonl') for k in('K1','K2')},**{k:rd(f'E-0191/out/f/t69_{k}_[0-3].jsonl') for k in('J1','J2')})
I=sorted(V['HC']);h=np.array([V['HC'][k][1] for k in I]);X={a:np.array([V[a][k][0] for k in I]) for a in V}
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
for n,m in(('all',h>0),('2-4 houses',h<=4),('5-6 houses',h>=5)):
    print(n,int(m.sum()),' '.join('%s %.1f'%(a,X[a][m].mean()) for a in X))
    for b in '12':
        dk,dj=(X['K'+b]-X['F1u'])[m],(X['J'+b]-X['HC'])[m];i=c(dk-dj)
        print('  band',b,'in F1',q(c(dk)),'in HC',q(c(dj)),'difference',q(i),'| K - J',q(c((X['K'+b]-X['J'+b])[m])),('| FROZEN: '+('GENERAL' if dj.mean()>=dk.mean()/2 else 'F1-SPECIFIC' if i[1]>0 else 'OPEN')) if n=='all' else '')
