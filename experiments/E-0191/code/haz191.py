"""haz191.py: overturning check asked by Codex (consult 1223-2230): exit hazard per 512-token window on whole runs, by elapsed tokens and by the number of statements so far THAT CONTAIN THE GOLD
(within 160 characters), all exits counted. (1) table; (2) plan against exact, Mantel-Haenszel over item x elapsed (2,048 bins) x count bin; (3) inside a plan: many (>=3) against few gold statements, over item x elapsed"""
import json,os,sys,re,numpy as np
from multiprocessing import Pool
X='/SSD/actquant_rloop/work/rloop/experiments'; s=open(X+'/E-0191/code/exit191.py').read(); sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
D=lambda g:T.decode(g,skip_special_tokens=False); exec(s[s.index('ST=re'):s.index('FM=re')]); W=512
sq=lambda t:re.sub(r'[\s$*]','',t.replace('\\dfrac','\\frac').replace('\\left','').replace('\\right',''))
def one(a):
    o=[]
    for k in (0,1):
        f=f'out/d/{a}_{k}.jsonl' if a in ('EE','RSR','DBR','W5S','HG7','W5E') else f'../E-0191/out/f/f{a}_{k}.jsonl'
        if not os.path.exists(f): continue
        for r in map(json.loads,open(f)):
            it=r['meta']['item']
            if it not in G: continue
            g=r['gen']; e=g.index(248069) if 248069 in g else None; b=g[:e] if e is not None else g; c=[0]; t=''
            for i in range(0,len(b),16): t+=D(b[i:i+16]); c.append(len(t))
            c=np.array(c); gd=sq(G[it]); P=[]; last=-999
            for m in ST.finditer(t):
                p=int(np.searchsorted(c,m.start(),'right')-1)*16
                if p-last>=64 and re.search(r'(?<![\d.])'+re.escape(gd)+r'(?!\d)',sq(t[max(0,m.start()-40):m.start()+160])): P.append(p); last=p
            P=np.array(P); n=-(-len(b)//W)
            for w in range(n):
                if w*W+W<=16384: o.append((it,w,int((P<w*W).sum()) if len(P) else 0,int(e is not None and w==n-1)))
    return a,o
A=['EE','RSR','HG7','W5E','DBR','W5S','LH','LD']
with Pool(4) as p: R=dict(p.map(one,A,chunksize=1))
its=sorted({r[0] for r in R['EE']}); ix={i:n for n,i in enumerate(its)}; cb=lambda n:0 if n==0 else 1 if n<3 else 2 if n<6 else 3; C={}
for a in A:
    c=np.zeros((160,8,4,2))
    for it,w,n,x in R[a]: c[ix[it],w//4,cb(n),0]+=1; c[ix[it],w//4,cb(n),1]+=x
    C[a]=c; f=lambda z:[f'{100*y/max(m,1):.1f}({int(m)})' for m,y in z]
    print(a,'exit % per 512 tokens (windows) by elapsed 2,048 bins',f(c.sum((0,2)))); print('    by gold statements so far 0,1-2,3-5,6+, up to 8,192:',f(c[:,:4].sum((0,1))),' after:',f(c[:,4:].sum((0,1))))
def mh(p,q): n,e1,m,e0=p[...,0],p[...,1],q[...,0],q[...,1]; N=np.maximum(n+m,1); return np.log(max((e1*(m-e0)/N).sum(),1e-9)/max((e0*(n-e1)/N).sum(),1e-9))
rng=np.random.default_rng(0); I=[rng.integers(0,160,160) for _ in range(1000)]
for a,b in (('RSR','EE'),('HG7','EE'),('DBR','EE'),('W5E','EE'),('W5S','EE'),('RSR','W5S'),('RSR','DBR'),('LH','LD')): print(f'{a} - {b}: log odds of exit per window {mh(C[a],C[b]):.2f}',np.percentile([mh(C[a][i],C[b][i]) for i in I],[2.5,97.5]).round(2).tolist(),'| only windows with 3+ gold statements',round(mh(C[a][:,:,2:],C[b][:,:,2:]),2),'with 0-2',round(mh(C[a][:,:,:2],C[b][:,:,:2]),2))
for a in A: g=lambda c:(c[:,:,2:].sum(2),c[:,:,:2].sum(2)); print(a,'3+ against 0-2 gold statements, item x elapsed held:',round(mh(*g(C[a])),2),np.percentile([mh(*g(C[a][i])) for i in I],[2.5,97.5]).round(2).tolist())
