"""score78.py: step 78, frozen reading of plan.md: closed by 4,096 tokens on the 546 development puzzles, paired by puzzle. Host"""
import json,glob,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=248069;rg=np.random.default_rng(0)
def rd(p,n=546):
    o={}
    for f in sorted(glob.glob(A+p)):
        for r in map(json.loads,open(f)):
            if r['meta']['task']=='zebra': g=r['gen'];o[r['group']]=(100.*(C in g[:4096]),len(r['meta']['gold']['rows']),100.*(248046 in g[:4096] and C not in g[:g.index(248046)+1]))
    assert len(o)==n,(p,len(o));return o
V=dict(A2u=rd('E-0194/b/A2u_0[0-7].jsonl'),HC=rd('E-0194/b/HC_0[0-7].jsonl'),F1u=rd('E-0194/b/F1u_0[0-7].jsonl'),**{k:rd(f'E-0191/out/f/t78_{k}_[0-3].jsonl') for k in('A2H','A2F','A2P','HCF')})
I=sorted(V['HC']);h=np.array([V['HC'][k][1] for k in I]);X={a:np.array([V[a][k][0] for k in I]) for a in V};E={a:np.mean([V[a][k][2] for k in I]) for a in V}
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
print('end token inside the thinking, %:',{a:round(float(v),1) for a,v in E.items()})
for n,m in(('all',h>0),('2-4 houses',h<=4),('5-6 houses',h>=5)):
    print(n,int(m.sum()),' '.join('%s %.1f'%(a,X[a][m].mean()) for a in X));print('   over A2u:',' '.join(f'{k} {q(c((X[k]-X["A2u"])[m]))}' for k in('A2H','A2F','A2P')),'| over HC:',' '.join(f'{k} {q(c((X[k]-X["HC"])[m]))}' for k in('A2H','A2F','A2P','HCF')),'| A2F - A2P',q(c((X['A2F']-X['A2P'])[m])))
g=X['HC'].mean()-X['A2u'].mean();d=c(X['A2H']-X['A2u']);print('gap HC - A2u %.1f'%g,'| CAUSE:','FORGETTING IS WHAT A2 LACKS' if d[0]>=g/2 and d[1]>0 else 'REFUTED' if d[0]<g/4 else 'OPEN')
print('REMEDY:','CANDIDATE' if c(X['A2F']-X['HC'])[1]>0 else 'not above HC','| HEADS:','OURS' if c(X['A2F']-X['A2P'])[1]>0 else 'the published rule is as good')
