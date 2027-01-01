"""pool396.py (host): the frozen reading of mk397.py, written before any output. Whole right rate, .50, 8K + 16K; a side = mean over its samples; items resampled inside length x task, 95 %"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';g=np.random.default_rng(0)
def I(c,A):
    o={};t={}
    for a in A:
        r=json.load(open(B+f'side_q179{c}50{a}.json'))['rows'];assert len(r)==400
        for i,x in r.items(): k=i.split('#')[0];o.setdefault(k,[]).append(100*x['right']);t[k]=x['task']
    return {k:np.mean(v) for k,v in o.items()},t
def est(a,b,C='uv'):
    X=[]
    for c in C:
        (p,t),(q,_)=I(c,a),I(c,b);X+=[np.array([p[k]-q[k] for k in sorted(p) if t[k]==s]) for s in('math','zebra')]
    n=sum(map(len,X));d=[sum(x[g.integers(len(x),size=len(x))].sum() for x in X)/n for _ in range(10000)];return sum(x.sum() for x in X)/n,*np.percentile(d,[2.5,97.5]),np.mean(np.concatenate(X[::2])),np.mean(np.concatenate(X[1::2]))
f=lambda v:'%+.2f [%.1f, %.1f] (maths %+.1f, puzzles %+.1f)'%v
for c in'uv': print({'u':'8K','v':'16K'}[c],{a:round(float(np.mean(list(I(c,[a])[0].values()))),1) for a in('Og','Ov','Oy')})
A,O=['Og','Ov'],['Oy'];w=est(A,O);print('(Og + Ov) - Oy | 8K',f(est(A,O,'u')),'| 16K',f(est(A,O,'v')),'| POOLED',f(w))
R=lambda c,a:json.load(open(B+f'side_q179{c}50{a}.json'))['rows']
for t in('math','zebra'):
    P=[(x[i],y[i]) for c in'uv' for x,y in[(R(c,'Og'),R(c,'Oy'))] for i in x if x[i]['task']==t];E=[(p,q) for p,q in P if p['stopped'] and q['stopped']];d=lambda k,Z:sum(p[k]-q[k] for p,q in Z);print('Og - Oy',t,'right %+d ended %+d of %d; both ended %d: right %+d'%(d('right',P),d('stopped',P),len(P),len(E),d('right',E)))
print('VERDICT','HEAD RANKING EARNS IT' if w[0]>=3 and w[1]>0 else 'RANKING HEADS NOT NEEDED' if w[2]<3 else 'OPEN')
