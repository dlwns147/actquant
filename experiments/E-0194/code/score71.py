"""score71.py: step 71. layers 8-15, per head: C1 = F1u with the 76 heads freed that F1 cuts, C2 = the other 180, G1 = HC with the same 76 freed; frozen reading of plan.md"""
import json,glob,numpy as np
A='/SSD/actquant_rloop/';C=248069;rg=np.random.default_rng(0)
def rd(p):
    o={}
    for f in sorted(glob.glob(A+p)):
        for r in map(json.loads,open(f)):
            if r['meta']['task']=='zebra': o[r['group']]=(100.*(C in r['gen'][:4096]),len(r['meta']['gold']['rows']))
    assert len(o)==546,(p,len(o));return o
V=dict(F1u=rd('E-0194/b/F1u_0[0-7].jsonl'),HC=rd('E-0194/b/HC_0[0-7].jsonl'),K1=rd('E-0191/out/f/t68_K1_[0-3].jsonl'),J1=rd('E-0191/out/f/t69_J1_[0-3].jsonl'),**{k:rd(f'E-0191/out/f/t71_{k}_[0-3].jsonl') for k in('C1','C2','G1')})
I=sorted(V['HC']);h=np.array([V['HC'][k][1] for k in I]);X={a:np.array([V[a][k][0] for k in I]) for a in V}
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
R={}
for n,m in(('all',h>0),('2-4 houses',h<=4),('5-6 houses',h>=5)):
    d=lambda a,b:(X[a]-X[b])[m];R[n]=dict(C1=c(d('C1','F1u')),C2=c(d('C2','F1u')),G1=c(d('G1','HC')),K1=c(d('K1','F1u')),dif=c(d('C1','F1u')-d('G1','HC')),left=c(d('C1','G1')))
    print(n,int(m.sum()),' '.join('%s %.1f'%(a,X[a][m].mean()) for a in X),'|',' '.join(f'{a} {q(v)}' for a,v in R[n].items()))
r=R['all'];hf=r['K1'][0]/2;ok=lambda t:t[0]>=hf and t[1]>0;gap=X['HC'].mean()-X['F1u'].mean();sh=r['dif'][0]/gap
v='CUT HEADS' if ok(r['C1']) and r['C2'][0]<hf else 'OTHERS' if ok(r['C2']) and r['C1'][0]<hf else 'SPREAD'
print('FROZEN:',v,'| share of the gap %.1f that the 76 explain: %.2f'%(gap,sh),'| CUTS EXPLAIN' if v=='CUT HEADS' and sh>=.5 and r['dif'][1]>0 else '| not CUTS EXPLAIN','| the 76 vulnerable under both plans' if r['G1'][0]>=r['C1'][0]/2 else '','| neither set reaches half: interaction' if r['C1'][0]<hf and r['C2'][0]<hf else '')
