"""pool391.py (host): the frozen reading of mk391.py: main tasks .50, 8K + 16K. Oa ran as Oc (mk391c.py). Og at 8K = mean of Og and Ov. Item means, items resampled inside length x task, 95 %. 'inside' = right and ended by H's own length limit of the item"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';g=np.random.default_rng(0);R=lambda c,a:json.load(open(B+f'E-0194/b/results/side_q179{c}50{a}.json'))['rows']
LI={}
for c in 'uv':
    for s in '01':
        for x in json.load(open(B+f'E-0191/specs/q179{c}50H{s}.json'))['rows']: p=len(x['prompt_ids']);LI[c,p]=min(p+x['n_end'],128*x['meta']['pmk']['nb']+127)-p+1
def T(c,A,inside):
    o={};t={}
    for a in A:
        r=R(c,a);assert len(r)==400
        for i,x in r.items(): k=i.split('#')[0];o.setdefault(k,[]).append(100*(x['right'] and (not inside or x['n']<=LI[c,x['p']])));t[k]=x['task']
    return {k:np.mean(v) for k,v in o.items()},t
ar=lambda c,a:['Og','Ov'] if (a,c)==('Og','u') else ['Oc'] if a=='Oa' else [a]
def est(a,b,ins,C='uv'):
    X=[]
    for c in C:
        (p,t),(q,_)=T(c,ar(c,a),ins),T(c,ar(c,b),ins)
        for s in('math','zebra'): X.append(np.array([p[k]-q[k] for k in sorted(p) if t[k]==s]))
    n=sum(map(len,X));b=[sum(x[g.integers(len(x),size=len(x))].sum() for x in X)/n for _ in range(10000)];return '%+.2f [%.1f, %.1f]'%(sum(x.sum() for x in X)/n,*np.percentile(b,[2.5,97.5]))
for a in('Og','Ob','Oa','H'): print(a,*('%s right %.1f inside %.1f |'%(c,np.mean(list(T(c,ar(c,a),0)[0].values())),np.mean(list(T(c,ar(c,a),1)[0].values()))) for c in 'uv'))
for a,b in(('Og','Ob'),('Oa','H'),('Og','Oa'),('Ob','Oa'),('Og','H')):
    for ins in(0,1): print(a,'-',b,'inside H limit' if ins else 'whole','| 8K',est(a,b,ins,'u'),'| 16K',est(a,b,ins,'v'),'| POOLED',est(a,b,ins))
