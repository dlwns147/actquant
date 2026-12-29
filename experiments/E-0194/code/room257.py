"""room257.py (host): step 257, no GPU: WHAT CAN STILL BE GAINED at .50 / .60 by lowering the KV more cleverly (by token blocks, any order)? A choice of order cannot move the token at which everything is at 2 bit and the memory is full (L); it can only lower the damage before it. Stand-in for 'hardly any damage': our arm X and PM-KVQ N at cap .80, same items and seeds; a text counts if it is right AND ended by L of the tight cap
L(item) = the length at which a row of the tight cap ended on full memory (largest over arms X, Y, Z, G: the all-2-bit reach); target length where no arm fills. An estimate, not a bound: .80 still lowers some, and forgetting can shorten texts below it"""
import json,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
def side(c,r,a):
    p=D+f'side_q179{c}{r}{a}.json';return json.load(open(p))['rows'] if os.path.exists(p) else None
I=np.random.default_rng(257).integers(0,200,(10000,200))
for c,n in zip('abc',('N4','N8','N16')):
    for r in(50,60):
        A={a:side(c,r,a) for a in 'XYZGN'};X=A['X'];L={}
        for a,v in A.items():
            if v and a!='N':
                for i,x in v.items():
                    if x['full']: L[i[:-2]]=max(L.get(i[:-2],0),x['n'])
        J=sorted({i[:-2] for i in X});m=lambda f:np.array([(f(j+'#1')+f(j+'#2'))/2 for j in J])*100
        x=m(lambda i:X[i]['right']);print(f'{n} .{r}: X {x.mean():.1f}, full memory {100*np.mean([v["full"]>0 for v in X.values()]):.1f}, other misses {100*np.mean([(not v["right"]) and not v["full"] for v in X.values()]):.1f}; reach known for {len(L)} of 200 items, median {np.median(list(L.values())) if L else 0:.0f}')
        for r2 in(70,80):
            for a in 'XN':
                Q=side(c,r2,a)
                if not Q: print('   no',r2,a);continue
                y=m(lambda i:Q[i]['right']*(Q[i]['n']<=L.get(i[:-2],10**9)));d=y-x;b=d[I].mean(1);print(f'   {a} at .{r2} right {100*np.mean([v["right"] for v in Q.values()]):.1f}, by the reach of .{r} {y.mean():.1f}: room {d.mean():+.1f} [{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}]')
