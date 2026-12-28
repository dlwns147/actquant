"""wall212.py CLASS CAP (step 212, review 1228-1545 D2): arm X at CAP against X at .50, split at the .50 length wall (X's own last token by the byte rule, reach207.py). First number = what a better method can win INSIDE the wall if everything lowered less were free. Items resampled, both seeds together"""
import json,sys,numpy as np,plan207 as P
S=P.S;c,r=sys.argv[1:3];k={'a':'N4','b':'N8','c':'N16'}[c];D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';V,X=[json.load(open(D+f'side_q179{c}{a}X.json'))['rows'] for a in(r,'50')];assert set(V)==set(X) and len(V)==400
d,kv,_=P.price(True);Q=P.paths(d);lim={p:P.solve(S.cap(.5,k,p),p,S.LIM[k],Q,kv)[1]-p for p in {x['p'] for x in V.values()}};e=max([x['n']-lim[x['p']] for x in X.values() if x['full']]);I=np.random.default_rng(0)
for t in('','math','zebra'):
    J=sorted({i[:-2] for i in V if V[i]['task'].startswith(t)});g=lambda f:np.array([(f(j+'#1')+f(j+'#2'))/2 for j in J])*100;v,x=g(lambda i:V[i]['right']),g(lambda i:X[i]['right']);b=g(lambda i:V[i]['right']*(V[i]['n']<=lim[V[i]['p']]+e));ii=I.integers(0,len(J),(10000,len(J)))
    print(k,'.'+r,t or 'all',f'right {v.mean():.1f} against {x.mean():.1f} at .50',*(f'| {n} {z.mean():+.1f} [{np.percentile(z[ii].mean(1),2.5):.1f}, {np.percentile(z[ii].mean(1),97.5):.1f}]' for n,z in(('inside the wall',b-x),('beyond',v-b))))
