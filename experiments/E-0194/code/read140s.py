"""read140s.py = read140.py on seed 1 only.  [a|b|c] (host): step 140, frozen reading of one class: right by the limit, items resampled over 2 seeds"""
import sys,json,os,random,re
import mk140 as M
c=sys.argv[1] if len(sys.argv)>1 else 'a';E=M.E;V={}
for a in 'SOPU':
    if all(os.path.exists(E+f'results/pu_d40{c}{a}1_{t}.jsonl') for t in('math','zebra')): V[a]={y['id']:(y['value'],not y['hit_cap'],y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(E+f'results/pu_d40{c}{a}1_{t}.jsonl'))}
K=sorted(next(iter(V.values())));assert all(sorted(v)==K for v in V.values());IT=sorted({k.split('#')[0] for k in K});random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(4000)]
def ci(f,I=IT):
    d={i:[f(i+'#1')] for i in I};s={i:sum(v) for i,v in d.items()};m=sum(s.values())/len(s)*100;I=set(I);q=sorted(sum(s[i] for i in b if i in I)/max(1,sum(i in I for i in b))*100 for b in B);return m,q[100],q[3899]
P=lambda t:f'{t[0]:+.1f} [{t[1]:.1f}, {t[2]:.1f}]'
for a,v in V.items(): z=lambda t:[k for k in K if t in(None,v[k][3])];print(a,*[f'{t or "all"}: right {100*sum(v[k][0] for k in z(t))/len(z(t)):.1f} ended {100*sum(v[k][1] for k in z(t))/len(z(t)):.1f} mean tokens {sum(v[k][2] for k in z(t))/len(z(t)):.0f} |' for t in(None,'math','zebra')])
D={}
for x,y in('OS','PS','OP','UO','UP','US'):
    if x in V and y in V:
        D[x+y]=ci(lambda k:V[x][k][0]-V[y][k][0]);b=[k for k in K if V[x][k][1] and V[y][k][1]];print(f'{x} - {y}: right',P(D[x+y]),'| ended',P(ci(lambda k:V[x][k][1]-V[y][k][1])),*[f'| {t} '+P(ci(lambda k:V[x][k][0]-V[y][k][0],[i for i in IT if V[x][i+"#1"][3]==t])) for t in('math','zebra')],f'| both ended {len(b)}: {sum(V[x][k][0] for k in b):.0f} / {sum(V[y][k][0] for k in b):.0f}')
if 'U' in V: u,w=D['UO'],D['UP'];print('FROZEN:','JOINT PAYS' if u[1]>0 and w[1]>0 else 'DEAD (this simple order)' if min(u[2],w[2])<1.5 else 'OPEN')
