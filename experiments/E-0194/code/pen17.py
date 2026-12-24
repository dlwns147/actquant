"""pen17.py ARM...: step 17, first seed set. unfinished (no </think>), right (maths), tokens, per task; paired with the W4 runs at penalty 0. Arms as y_WT_STATE_PEN; zero runs of W4 = E-0190/out/d/{EE,RSR,DBR}_0"""
import json,os,sys,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; A=sys.argv[1:]; sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
R='/SSD/actquant_rloop/';Z0=dict(w4_EX_0='EE',w4_HX_0='RSR',w4_DB_0='DBR')
def one(r):
    g=r['gen'];c=248069 in g;m=r['meta']['item'] in G;ok=c and m and r['stopped'] and right(T.decode(g,skip_special_tokens=False).split('</think>')[-1],G[r['meta']['item']]);return (100.*(not c),100.*ok if m else np.nan,100.*(c and not ok) if m else np.nan,float(len(g)),m,sum(ord(ch)>0x2e80 for ch in T.decode(g[-3000:]))>20)
def load(a):
    fs=[R+f'E-0190/out/d/{Z0[a]}_0.jsonl'] if a in Z0 else [R+f'E-0191/out/f/y_{a}_0{h}.jsonl' for h in 'ab'];return {r['group']:one(r) for f in fs for r in map(json.loads,open(f))}
D={a:load(a) for a in A};P=sorted(set.intersection(*[set(v) for v in D.values()]));mt=np.array([D[A[0]][p][4] for p in P]);M={a:np.array([D[a][p][:4] for p in P],float) for a in A};rg=np.random.default_rng(0);N=('unfinished','right','wrong finished','tokens');print('prompts',len(P),'maths',int(mt.sum()))
for t,s in(('maths',mt),('structured',~mt)):
    J=rg.integers(0,int(s.sum()),(4000,int(s.sum())))
    for a in A: print(t,f'{a:12s}',{n:round(float(np.nanmean(M[a][s][:,i])),1) for i,n in enumerate(N) if t=='maths' or i in(0,3)},'CJK text',sum(D[a][p][5] for p,q in zip(P,s) if q))
    for i,a in enumerate(A):
        for b in A[:i]:
            d=(M[a]-M[b])[s];print('  ',t,a,'-',b,{n:'%+.1f [%.1f, %.1f]'%(d[:,k].mean(),*np.percentile(d[J][:,:,k].mean(1),[2.5,97.5])) for k,n in enumerate(N) if t=='maths' or k in(0,3)})
