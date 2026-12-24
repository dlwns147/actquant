"""int66.py: post hoc. The rest of the codec (rounding noise and all else beyond the mean law) = real codec - exact state + mean law, per map, same items and seeds (first seed); closed by 4,096"""
import json,glob,numpy as np
A='/SSD/actquant_rloop/';C=248069;rg=np.random.default_rng(0)
def rd(p):
    o={}
    for f in sorted(glob.glob(A+p)):
        for r in map(json.loads,open(f)):
            if r['meta']['task']=='zebra': o[r['group']]=(100.*(C in r['gen'][:4096]),len(r['meta']['gold']['rows']),r['gen'][:4096],r['gen'][:4096].index(C) if C in r['gen'][:4096] else 4096)
    assert len(o)==546,(p,len(o));return o
V=dict(HU=rd('E-0191/out/f/t66_HU_?.jsonl'),FU=rd('E-0191/out/f/t66_FU_?.jsonl'),HC=rd('E-0194/b/HC_0[0-7].jsonl'),F1u=rd('E-0194/b/F1u_0[0-7].jsonl'));ex={}
try: V['exact']=rd('E-0191/out/f/t66_EX_?.jsonl')
except AssertionError: pass
I=sorted(V['HU']);h=np.array([V['HU'][k][1] for k in I]);X={a:np.array([V[a][k][0] for k in I]) for a in V}
def q(d): j=rg.integers(0,len(d),(10000,len(d)));return '%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)))
for n,m in(('all',h>0),('2-3',h<=3),('4',h==4),('5-6',h>=5)): print(n,int(m.sum()),{a:round(X[a][m].mean(),1) for a in X},'| rest of the codec on HX widths',q((X['HC']-X['HU'])[m]),'| on F1',q((X['F1u']-X['FU'])[m]),'| difference',q((X['F1u']-X['FU']-X['HC']+X['HU'])[m]))
