"""bias429.py (Slurm CPU job; step 429, after its reading): is there a SIGNED shift of the next-token distribution under each write rule, on the tokens a text shares with the exact state's text of the same seed (8K, nothing lowered; about 130 tokens a text)? W1 has about 10 times the squared read error of R1 and W9 (rec200) and is level in length; R1 is 10 % longer. Signed mean and mean size of: entropy, log q(chosen), log q(</think>); texts resampled by item. Control: Oz - Yw, same store, other slots (batch rounding alone)"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179u50';g=np.random.default_rng(0)
def rd(n,N=2000):
    o={}
    for l in open(D+n+'.jsonl'):
        q=json.loads(l)
        if q['rid'].startswith('c9r'): continue
        o[q['rid'].split('_')[0]]=(np.array(q['gen'][:N],np.int32),np.array([[0 if v is None else v for v in r] for r in q['st'][:N]],np.float32)[:,:4])
    return o
def cmp(P):
    R={}
    for a,b in P:
        x,y=rd(a),rd(b)
        for k in x:
            u,v=x[k],y[k];n=min(len(u[0]),len(v[0]));d=np.nonzero(u[0][:n]!=v[0][:n])[0];n=(d[0]+1 if len(d) else n);n=min(n,len(u[1]),len(v[1]))
            if n>24: R.setdefault(k,[]).append((u[1][8:n]-v[1][8:n],))
    return R
def tell(t,R):
    K=sorted(R);S=np.array([np.concatenate([np.array(r[0]) for r in R[k]]).sum(0) for k in K]);A=np.array([np.abs(np.concatenate([r[0] for r in R[k]])).sum(0) for k in K]);N=np.array([sum(len(r[0]) for r in R[k]) for k in K]);I=g.integers(len(K),size=(5000,len(K)));b=S[I].sum(1)/N[I].sum(1)[:,None];m=S.sum(0)/N.sum();a=A.sum(0)/N.sum()
    print(t,'texts',sum(map(len,R.values())),'tokens',N.sum(),'|',*(f"{w} {1e3*m[i]:+.2f} [{1e3*np.percentile(b[:,i],2.5):.2f}, {1e3*np.percentile(b[:,i],97.5):.2f}] size {1e3*a[i]:.1f} |" for w,i in(('entropy',3),('log q chosen',0),('log q </think>',1))),'(x 1e-3 nats)',flush=True)
for t,(a,b) in(('W1 - E',(('Yw','Yx'),('Ye','Yf'))),('R1 - E',(('Yr','Ys'),('Ye','Yf'))),('W9 - E',(('Yn','Yo'),('Ye','Yf'))),('R1 - W1',(('Yr','Ys'),('Yw','Yx'))),('control Oz - W1',(('Oz',),('Yw',)))):
    tell(t,cmp([(x+p,y+p) for x,y in zip(a,b) for p in '01']))
