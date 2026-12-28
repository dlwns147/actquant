"""reach207.py CLASS (step 207, p102 3): V - X at .50 split at X's own last token (byte rule, plan207.solve on X's path): at the same length | from longer reach. Items resampled, both seeds together"""
import json,sys,numpy as np,plan207 as P
S=P.S;c=sys.argv[1];k={'a':'N4','b':'N8','c':'N16'}[c];D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';V,X=[json.load(open(D+f'side_q179{c}50{a}.json'))['rows'] for a in 'VX'];assert set(V)==set(X) and len(V)==400
d,kv,_=P.price(True);Q=P.paths(d);lim={p:P.solve(S.cap(.5,k,p),p,S.LIM[k],Q,kv)[1]-p for p in {x['p'] for x in V.values()}};e={x['n']-lim[x['p']] for x in X.values() if x['full']};print('X texts cut by full memory: length - rule',sorted(e)[:5],len(e));e=max(e)
J=sorted({i[:-2] for i in V});g=lambda f:np.array([(f(j+'#1')+f(j+'#2'))/2 for j in J])*100;v,x=g(lambda i:V[i]['right']),g(lambda i:X[i]['right']);b=g(lambda i:V[i]['right']*(V[i]['n']<=lim[V[i]['p']]+e));I=np.random.default_rng(0).integers(0,200,(10000,200))
for n,z in(('V - X',v-x),("by X's last token",b-x),('beyond it',v-b)): q=z[I].mean(1);print(f'{k} {n:20s}{z.mean():+6.2f} [{np.percentile(q,2.5):.1f}, {np.percentile(q,97.5):.1f}]')
