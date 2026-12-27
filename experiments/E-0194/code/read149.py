"""read149.py [a|b] [1] (host): step 149, frozen rules of plan.md (12-27 09:10 and the addition of 09:13); K = arm H's specs run on L40S (pu_d40cK), JK = step 144, JA = arm JKA, KA = KV only at A2F's law. Intervals 95 %, items resampled with both seeds of an item together, 4,000 draws, as read144.py. 1 = seed 1 alone (files ..1 where they exist): no frozen label
  RECIPE EARNS IT: JKA - K has its interval above 0; KILLED: its upper end is under +1.5; else OPEN
  JOINT USE PAYS UNDER THE AUTOMATIC LAW: JKA - KA has its interval above 0. If only JKA - K is above 0, the gain is the forgetting. KA - K is told as the size of the forgetting; JKA - JK: not worse if its lower end is above -3"""
import sys,json,os,random
import mk144 as X
c=next((v for v in sys.argv[1:] if v in('a','b')),'b');one='1' in sys.argv[1:];E=X.E;SD='1' if one else '12';N=dict(K=f'd40{c}K',JK=f'd44{c}JK',JA=f'd49{c}JA',KA=f'd49{c}KA');V={}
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
for x,y in(('JA','K'),('JA','KA'),('KA','K'),('JA','JK')):
    D[x+y]=ci(lambda k:V[x][k][0]-V[y][k][0]);n=lambda a,b:[k for k in Q if V[x][k][1]==a and V[y][k][1]==b];m=lambda a,K:sum(V[a][k][2] for k in K)/max(1,len(K));r=lambda a,K:sum(V[a][k][0] for k in K);b,o,q,e=n(1,1),n(1,0),n(0,1),n(0,0)
    print(f'{x} - {y}: right',P(D[x+y]),'| ended',P(ci(lambda k:V[x][k][1]-V[y][k][1])),*[f'| {t} '+P(ci(lambda k:V[x][k][0]-V[y][k][0],[i for i in IT if V[x][i+"#1"][3]==t])) for t in('math','zebra')],f'\n     both ended {len(b)}: right {r(x,b):.0f} / {r(y,b):.0f}, mean tokens {m(x,b):.0f} / {m(y,b):.0f} | only {x} ended {len(o)}: right {r(x,o):.0f}, tokens {m(x,o):.0f} | only {y} ended {len(q)}: right {r(y,q):.0f}, tokens {m(y,q):.0f} | neither {len(e)}')
a,j,l=D['JAK'],D['JAKA'],D['JAJK'];F=[('RECIPE (JKA - K)','EARNS IT' if a[1]>0 else 'KILLED' if a[2]<1.5 else 'OPEN',a),('JOINT RECIPE AGAINST ITS KV-ONLY TWIN (JKA - KA; new writes differ in strength in 187 heads, p78: no proof of joint use)','PAYS' if j[1]>0 else 'NOT SHOWN'+('; the gain over K is the forgetting' if a[1]>0 else ''),j),('told: size of the forgetting (KA - K)','',D['KAK']),('told: JKA against JK, margin -3','not worse' if l[1]>-3 else 'not shown to be not worse',l)]
for n,w,v in F: print(('' if n[:4]=='told' else 'FROZEN ')+n+':',w,P(v),'(seed 1 alone: not the frozen reading)' if one else '')
