"""read153.py [1] (host): steps 153 and 150, N8, frozen rules of plan.md (12-27 12:06). Arms: K = d40bK, JK = d44bJK, JKA = d49bJA, KA = d49bKA, KAr = d53bKr, KD = d53bKD. Statistics as read149.py (95 %, items resampled with both seeds together,
4,000 draws). 1 = seed 1 alone: no frozen label. A step whose arm is not graded is left out, told.
  153 PRIMARY JKA - KAr: JOINT USE STANDS if above 0; GONE if the upper end is below +3; else OPEN.  KAr - KA: worth of the correction; above 0 -> JKAr is due
  150 PRIMARY JK - KD: BEATS THE PUBLISHED PARTS if above 0; else NOT SHOWN BETTER.  JKA - KD and KD - K told"""
import sys,json,os,random
import mk144 as X
one='1' in sys.argv[1:];E=X.E;SD='1' if one else '12';N=dict(K='d40bK',JK='d44bJK',JKA='d49bJA',KA='d49bKA',KAr='d53bKr',KD='d53bKD');V={}
for a,n in N.items():
    for s in(['1',''] if one else ['']):
        f=[E+f'results/pu_{n}{s}_{t}.jsonl' for t in('math','zebra')]
        if all(map(os.path.exists,f)): V[a]={y['id']:(y['value'],not y['hit_cap'],y['n_gen'],t) for t,g in zip(('math','zebra'),f) for y in map(json.loads,open(g)) if y['id'][-1] in SD};break
miss=[a for a in N if a not in V]
if miss: print('NOT GRADED:',miss)
if not V: sys.exit(1)
Q=sorted(next(iter(V.values())));assert all(sorted(v)==Q for v in V.values()),'arms on other items';IT=sorted({k.split('#')[0] for k in Q});assert len(Q)==len(IT)*len(SD);random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(4000)]
def ci(f,I=IT):
    s={i:sum(f(i+'#'+q) for q in SD)/len(SD) for i in I};m=sum(s.values())/len(s)*100;q=sorted(sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b))*100 for b in B);return m,q[100],q[3899]
P=lambda t:f'{t[0]:+.1f} [{t[1]:.1f}, {t[2]:.1f}]'
print('N8',len(IT),'items, seeds',SD)
for a,v in V.items():
    g={}
    for f in sorted(X.glob.glob(E+N[a]+'_[0-9][0-9].jsonl.info.json')): w=json.load(open(f)).get('gpu','?');g[w]=g.get(w,0)+1
    z=lambda t:[k for k in Q if t in(None,v[k][3])];print(a,*[f'{t or "all"}: right {100*sum(v[k][0] for k in z(t))/len(z(t)):.1f} ended {100*sum(v[k][1] for k in z(t))/len(z(t)):.1f} mean tokens {sum(v[k][2] for k in z(t))/len(z(t)):.0f} |' for t in(None,'math','zebra')],'by seed',*[f'{sum(v[k][0] for k in Q if k[-1]==s)/len(IT)*100:.1f}' for s in SD],'| parts ran on',g)
D={}
for x,y in(('JKA','KAr'),('KAr','KA'),('JK','KD'),('JKA','KD'),('KD','K')):
    if x not in V or y not in V: continue
    D[x,y]=ci(lambda k:V[x][k][0]-V[y][k][0]);n=lambda a,b:[k for k in Q if V[x][k][1]==a and V[y][k][1]==b];m=lambda a,K:sum(V[a][k][2] for k in K)/max(1,len(K));r=lambda a,K:sum(V[a][k][0] for k in K);b,o,q,e=n(1,1),n(1,0),n(0,1),n(0,0)
    print(f'{x} - {y}: right',P(D[x,y]),'| ended',P(ci(lambda k:V[x][k][1]-V[y][k][1])),*[f'| {t} '+P(ci(lambda k:V[x][k][0]-V[y][k][0],[i for i in IT if V[x][i+"#"+SD[0]][3]==t])) for t in('math','zebra')],*[f'| seed {s} {100*sum(V[x][k][0]-V[y][k][0] for k in Q if k[-1]==s)/len(IT):+.1f}' for s in SD],
        f'\n     both ended {len(b)}: right {r(x,b):.0f} / {r(y,b):.0f}, mean tokens {m(x,b):.0f} / {m(y,b):.0f} | only {x} ended {len(o)}: right {r(x,o):.0f}, tokens {m(x,o):.0f} | only {y} ended {len(q)}: right {r(y,q):.0f}, tokens {m(y,q):.0f} | neither {len(e)}')
F=[]
if ('JKA','KAr') in D: a=D['JKA','KAr'];F.append(('FROZEN 153 (JKA as it is against the corrected fixed state, JKA - KAr)','JOINT USE STANDS' if a[1]>0 else 'GONE' if a[2]<3 else 'OPEN',a))
if ('KAr','KA') in D: a=D['KAr','KA'];F.append(('told: worth of the correction (KAr - KA)','above 0: JKAr is due' if a[1]>0 else '',a))
if ('JK','KD') in D: a=D['JK','KD'];F.append(('FROZEN 150 (JK - KD; KD is our assembly of published parts)','BEATS THE PUBLISHED PARTS' if a[1]>0 else 'NOT SHOWN BETTER',a))
if ('JKA','KD') in D: F.append(('told: JKA - KD','',D['JKA','KD']))
for n,w,v in F: print(n+':',w,P(v),'(seed 1 alone: not the frozen reading)' if one else '')
