"""read275.py (host, numpy; step 275, frozen in log.md before outputs): does X's queue change when 3 > 2 is priced with all KV at 3 or 2 bit? 4 > 3 stays at base 4."""
import sys;A=sys.argv[1:];sys.argv=sys.argv[:1]
import numpy as np,sched179 as S,price271 as P
KR=[int(a) for a in A] or [3,2]
x4,_=S.load(S.O+'p179h_k1');X={4:x4}
for k in KR:
    y,_=S.load(S.O+f'p275_r{k}');X[k]={**x4,**{q:np.concatenate([x4[q][...,:1],y[q][...,1:]],-1) for q in('kI','kS')}}
rk=lambda a:np.argsort(np.argsort(a));sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1];al=np.arange(32);p4=S.prices(x4,al)[1]
H=[np.random.default_rng(s).permutation(32) for s in range(20)]
print('halves under base 4: Spearman of 3>2',round(np.mean([sp(S.prices(x4,h[:16])[1][:,1],S.prices(x4,h[16:])[1][:,1]) for h in H]),3))
for k in KR:
    q=S.prices(X[k],al)[1];r=q[:,1]/p4[:,1];print(f'base {k}: 3>2 price over base 4: K median {np.median(r[:32]):.2f} [{np.quantile(r[:32],.1):.2f}, {np.quantile(r[:32],.9):.2f}], V {np.median(r[32:]):.2f} [{np.quantile(r[32:],.1):.2f}, {np.quantile(r[32:],.9):.2f}]; sum {q[:,1].sum()/p4[:,1].sum():.2f}; Spearman all units {sp(q[:,1],p4[:,1]):.3f}, same halves',round(np.mean([sp(S.prices(X[k],h[:16])[1][:,1],p) for h in H for p in [S.prices(x4,h[:16])[1][:,1]]]),3))
def kvset(E,end,p,T):      # KV bytes freed x tokens held, by unit and step
    v=np.zeros(128)
    for n,k,i,w in E:
        if k=='k': v[i+64*(3-w)]=S.SV[i]*(end-n)
    return v
share=lambda a,b:np.minimum(a,b).sum()/np.maximum(a.sum(),b.sum())
for c in('N8','N16'):
    T=S.LIM[c];p=S.prompts(c)[0][0]
    for r in(.5,.6):
        M=S.cap(r,c,p);C={}
        def sol(b,t):
            k=(b,tuple(t))
            if k not in C: E,e=S.solve('Q',M,p,T,*S.prices(X[b],t),P.m,0);C[k]=(E,e,kvset(E,e,p,T))
            return C[k]
        hh=[share(sol(4,h[:16])[2],sol(4,h[16:])[2]) for h in H]
        for k in KR:
            a=[];g=[]
            for h in H:
                for u,v in((h[:16],h[16:]),(h[16:],h[:16])):
                    o,n=sol(4,u),sol(k,u);a.append(share(o[2],n[2]));m=min(o[1],n[1])-p;d=[S.rates(z[0],p,T,*S.prices(X[k],v)).sum(0)[:m].sum() for z in(o,n)];g.append(1-d[1]/d[0])
            ok=np.mean(a)<np.mean(hh) and np.mean(g)>=.03
            print(f'{c} {r} base {k}: shared freed KV bytes with X {np.mean(a):.3f} (two halves, base 4: {np.mean(hh):.3f}); held-out damage below X {100*np.mean(g):.2f} % [{100*np.min(g):.2f}, {100*np.max(g):.2f}] {"ALIVE" if ok else "dead"}',flush=True)
