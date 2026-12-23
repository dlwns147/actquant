"""exit2.py: exit191 on whole runs from token 0 (160 maths prompts x 2 seeds): statements of a result per 1,000 tokens, exit (</think> within 1,024 tokens after the last statement) per statement
by its order, and the odds of exit per statement against EE, Mantel-Haenszel over item x order bin (item difficulty and progress held), 95 % by item bootstrap"""
import json,os,sys,re,numpy as np
from multiprocessing import Pool
X='/SSD/actquant_rloop/work/rloop/experiments'; s=open(X+'/E-0191/code/exit191.py').read(); sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
D=lambda g:T.decode(g,skip_special_tokens=False); exec(s[s.index('ST=re'):s.index('rng=np')].replace('toks=T.convert_ids_to_tokens(g)','pass'))
BN=[(0,2),(2,5),(5,10),(10,20),(20,40),(40,9999)]
def one(a):
    o=[]
    for k in (0,1):
        f=f'out/d/{a}_{k}.jsonl' if a in ('EE','RSR','DBR','W5S','HG7','W5E') else f'../E-0191/out/f/f{a}_{k}.jsonl'
        if not os.path.exists(f): continue
        for r in map(json.loads,open(f)):
            it=r['meta']['item']
            if it not in G: continue
            g=r['gen']; e=g.index(248069) if 248069 in g else None; b=g[:e] if e is not None else g; v=ev(b,ST); o.append((it,len(b),e is not None,v))
    return a,o
A=['EE','RSR','HG7','W5E','DBR','W5S','LH','LD','LW']
with Pool(5) as p: R=dict(p.map(one,A,chunksize=1))
json.dump(R,open('/tmp/exit2.json','w')); its=sorted({r[0] for r in R['EE']}); ix={i:n for n,i in enumerate(its)}; C={}
for a in A:
    if not R[a]: continue
    c=np.zeros((160,len(BN),2)); L=0; F=0
    for it,l,x,v in R[a]:
        L+=l; F+=x
        for j,t in enumerate(v):
            b=next(n for n,(lo,hi) in enumerate(BN) if lo<=j<hi); c[ix[it],b,0]+=1; c[ix[it],b,1]+= x and j==len(v)-1 and l-t<=1024
    C[a]=c; w=c.sum(0); print(a,'finished %',round(100*F/len(R[a]),1),'statements per 1,000 tokens',round(1000*w[:,0].sum()/L,2),'| exit % by order 1-2,3-5,6-10,11-20,21-40,41+:',[(int(n),round(100*e/max(n,1),1)) for n,e in w])
def mh(p,q,I):
    n=p[I,:,0].sum(0) if 0 else p[I][:,:,0]; e1=p[I][:,:,1]; m=q[I][:,:,0]; e0=q[I][:,:,1]; N=np.maximum(n+m,1); return np.log((e1*(m-e0)/N).sum()/max((e0*(n-e1)/N).sum(),1e-9))
rng=np.random.default_rng(0)
for a,b in (('RSR','EE'),('DBR','EE'),('W5S','EE'),('HG7','EE'),('W5E','EE'),('RSR','W5S'),('RSR','DBR'),('LH','LD'),('LH','LW')):
    if a in C and b in C:
        B=[mh(C[a],C[b],rng.integers(0,160,160)) for _ in range(1000)]; print(f'{a} against {b}: log odds of exit per statement {mh(C[a],C[b],np.arange(160)):.2f}',np.percentile(B,[2.5,97.5]).round(2).tolist())
