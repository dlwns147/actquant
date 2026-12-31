"""read387.py (host): step 387: KL of GGA+PW's head order (rq387*) / ours (rq377*), nearest + PW code, every write (P/1) and once in 9 (P/9); same texts, KV exact"""
import json,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';g=np.random.default_rng(0)
def L(f):
    z=np.load(D+f+'.jsonl.kl.npz');a=json.loads(str(z['names'][0]));k=z['kl'][0].astype(float);return a,k,str(z['rids'][0]),float(np.nanmean(z['ref'][0]))
for t,n in(('L',8),('',16)):
    X=[]
    for i in range(n):
        if not os.path.exists(D+f'rq387{t}_{i}.jsonl.kl.npz'): print('missing',t,i);continue
        a,k,r,e=L(f'rq377{t}_{i}');b,q,s,f=L(f'rq387{t}_{i}');assert r==s;m=int(np.isfinite(k[a.index('P/1')]).sum());m=min(m,int(np.isfinite(q[b.index('P/1')]).sum()));X.append((r,m,{c:(k[a.index(c)][:m],q[b.index(c)][:m]) for c in('P/1','P/9')},abs(e-f)))
    print(f'\nset {t or "short"}:',len(X),'texts, tokens',[x[1] for x in X],'exact row on both cards apart by',round(max(x[3] for x in X),5))
    for c in('P/1','P/9'):
        for nm,cut in(('all',lambda m:slice(0,m)),('first half',lambda m:slice(0,m//2)),('third quarter',lambda m:slice(m//2,3*m//4)),('last quarter',lambda m:slice(3*m//4,m))):
            V=np.array([[x[2][c][j][cut(x[1])].sum() for j in(0,1)] for x in X]);B=V[g.integers(len(V),size=(20000,len(V)))].sum(1);R=B[:,1]/B[:,0]
            print(f' {c} {nm:13s} Og / Op {V[:,1].sum()/V[:,0].sum():.3f} [{np.percentile(R,2.5):.3f}, {np.percentile(R,97.5):.3f}]  nats a text {V.mean(0).round(2).tolist()}  by text',(V[:,1]/V[:,0]).round(2).tolist() if nm=='all' else '')
    print(' texts',[x[0] for x in X])
