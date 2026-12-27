"""read150.py [1] (host): step 150a, frozen rule of plan.md (3): JC = ceiling arm (state 8 bit with the held law throughout, KV schedule of K, 7,600,384 B OVER THE CAP, never an arm of the table), JK = step 144, K = arm H's specs run on L40S. N8. Intervals 95 %, items resampled with both seeds of an item together, 4,000 draws, as read144.py. 1 = seed 1 alone: no frozen label
  JC - JK: ROOM (for a later or finer state switch) if its interval is above 0 and the mean at least +3; NO QUEUE (JK is near the ceiling) if the upper end is under +3; else OPEN. JC - K is told. Forecast +1"""
import sys,json,os,random
import mk144 as X
c='b';one='1' in sys.argv[1:];E=X.E;SD='1' if one else '12';N=dict(K=f'd40{c}K',JK=f'd44{c}JK',JC=f'd50{c}JC');V={}
for a,n in N.items():
    for s in(['1',''] if one else ['']):
        f=[E+f'results/pu_{n}{s}_{t}.jsonl' for t in('math','zebra')]
        if all(map(os.path.exists,f)): V[a]={y['id']:(y['value'],not y['hit_cap'],y['n_gen'],t) for t,g in zip(('math','zebra'),f) for y in map(json.loads,open(g)) if y['id'][-1] in SD};break
if set(V)!=set(N): sys.exit(f'NOT COMPLETE: graded are {list(V)}')
Q=sorted(V['K']);assert all(sorted(v)==Q for v in V.values()),'arms on other items';IT=sorted({k.split('#')[0] for k in Q});assert len(Q)==len(IT)*len(SD);random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(4000)]
def ci(f,I=IT):
    s={i:sum(f(i+'#'+q) for q in SD)/len(SD) for i in I};m=sum(s.values())/len(s)*100;q=sorted(sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b))*100 for b in B);return m,q[100],q[3899]
P=lambda t:f'{t[0]:+.1f} [{t[1]:.1f}, {t[2]:.1f}]'
print('class',{'a':'N4','b':'N8'}[c],len(IT),'items, seeds',SD)
for a,n in N.items():
    g={}
    for f in sorted(X.glob.glob(E+n+'_[0-9][0-9].jsonl.info.json')): w=json.load(open(f)).get('gpu','?');g[w]=g.get(w,0)+1
    print('  ',a,'ran on',g,'(parts)')
for a,v in V.items(): z=lambda t:[k for k in Q if t in(None,v[k][3])];print(a,*[f'{t or "all"}: right {100*sum(v[k][0] for k in z(t))/len(z(t)):.1f} ended {100*sum(v[k][1] for k in z(t))/len(z(t)):.1f} mean tokens {sum(v[k][2] for k in z(t))/len(z(t)):.0f} |' for t in(None,'math','zebra')],'by seed',*[f'{sum(v[k][0] for k in Q if k[-1]==s)/len(IT)*100:.1f}' for s in SD])
D={}
for x,y in(('JC','JK'),('JC','K')):
    D[x+y]=ci(lambda k:V[x][k][0]-V[y][k][0]);n=lambda a,b:[k for k in Q if V[x][k][1]==a and V[y][k][1]==b];m=lambda a,K:sum(V[a][k][2] for k in K)/max(1,len(K));r=lambda a,K:sum(V[a][k][0] for k in K);b,o,q,e=n(1,1),n(1,0),n(0,1),n(0,0)
    print(f'{x} - {y}: right',P(D[x+y]),'| ended',P(ci(lambda k:V[x][k][1]-V[y][k][1])),*[f'| {t} '+P(ci(lambda k:V[x][k][0]-V[y][k][0],[i for i in IT if V[x][i+"#1"][3]==t])) for t in('math','zebra')],f'\n     both ended {len(b)}: right {r(x,b):.0f} / {r(y,b):.0f}, mean tokens {m(x,b):.0f} / {m(y,b):.0f} | only {x} ended {len(o)}: right {r(x,o):.0f}, tokens {m(x,o):.0f} | only {y} ended {len(q)}: right {r(y,q):.0f}, tokens {m(y,q):.0f} | neither {len(e)}')
v=D['JCJK'];q='(seed 1 alone: not the frozen reading)' if one else ''
print('FROZEN CEILING (JC - JK), JC over the cap by 7,600,384 B:','ROOM' if v[1]>0 and v[0]>=3 else 'NO QUEUE' if v[2]<3 else 'OPEN',P(v),q);print('told: JC - K',P(D['JCK']),q)
