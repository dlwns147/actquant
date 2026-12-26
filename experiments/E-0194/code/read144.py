"""read144.py [a|b] [1] [K|H] (host; K, default = arm H's specs run again on L40S by track kv = the rival; H only if named or if K is not graded, told as OTHER CARD KIND; 1 = seed 1 alone, files ..1 where they exist, else the two-seed files): step 144, frozen rule of plan.md: JOINT PAYS if the interval of JS - K right by the limit is above 0; DEAD if its upper end < +1.5; else OPEN. Items resampled (4,000 draws, both seeds of an item together), as read140.py.
Told beside: JK - K, JK - JS; right answers finished by two times known before the run from the ledger formulas, text by text: arm H's first lowering, and the arm's conversion of the state; ended; both ended. Arm H = track kv's results/pu_d40cK* (or cH*)"""
import sys,json,os,random
import mk144 as X
c=next((v for v in sys.argv[1:] if v in('a','b')),'a');one='1' in sys.argv[1:];E=X.E;RQ='H' if 'H' in sys.argv[1:] else 'K';ex=lambda w:any(all(os.path.exists(E+f'results/pu_d40{c}{w}{s}_{t}.jsonl') for t in('math','zebra')) for s in(['1',''] if one else ['']));RV=RQ if ex(RQ) else 'H';OC='' if RV=='K' else ' [rival = arm H, OTHER CARD KIND: not the reading asked for]';N={RV:f'd40{c}{RV}'}|dict(JS=f'd44{c}JS',JK=f'd44{c}JK');V={};SD='1' if one else '12'
for a,n in N.items():
    for s in(['1',''] if one else ['']):
        f=[E+f'results/pu_{n}{s}_{t}.jsonl' for t in('math','zebra')]
        if all(map(os.path.exists,f)): V[a]={y['id']:(y['value'],not y['hit_cap'],y['n_gen'],t) for t,g in zip(('math','zebra'),f) for y in map(json.loads,open(g)) if y['id'][-1] in SD};break
if not {RV,'JS'}<=set(V): sys.exit(f'NOT COMPLETE: graded are {list(V)}')
K=sorted(V[RV]);assert all(sorted(v)==K for v in V.values());IT=sorted({k.split('#')[0] for k in K});assert len(K)==len(IT)*len(SD),(len(K),len(IT));random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(4000)]
F={};L0={}
for f in sorted(X.glob.glob(X.R+f'bd44{c}J[SK]_[0-9][0-9].json')):
    for x in json.load(open(f))['rows']:
        k=x['group']+'#'+x['rid'][-1];a=x['meta']['arm'][4:]
        if k not in V[RV]: continue
        p=len(x['prompt_ids']);S=X.simJ(x['meta']['j'],p,p+x['n_end'],x['meta']['M']);F[a,k]=(lambda s:s-p if s>0 else 1<<30)(X.sx(S))
        if a=='JS': L0[k]=next((n-p for n,v in S.items() if v[0][1]+v[0][2]),1<<30)      # widths of JS = arm H's
def ci(f,I=IT):
    s={i:sum(f(i+'#'+q) for q in SD)/len(SD) for i in I};m=sum(s.values())/len(s)*100;q=sorted(sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b))*100 for b in B);return m,q[100],q[3899]
P=lambda t:f'{t[0]:+.1f} [{t[1]:.1f}, {t[2]:.1f}]'
by=lambda a,k,t:V[a][k][0] if V[a][k][1] and V[a][k][2]<=t else 0
print('class',{'a':'N4','b':'N8'}[c],len(IT),'items, seeds',SD,'; rival',RV+OC)
for a,n in N.items():
    g={}
    for f in sorted(X.glob.glob(E+n+'_[0-9][0-9].jsonl.info.json')): w=json.load(open(f)).get('gpu','?');g[w]=g.get(w,0)+1
    print('  ',a,'ran on',g,'(parts)')
for a,v in V.items(): z=lambda t:[k for k in K if t in(None,v[k][3])];print(a,*[f'{t or "all"}: right {100*sum(v[k][0] for k in z(t))/len(z(t)):.1f} ended {100*sum(v[k][1] for k in z(t))/len(z(t)):.1f} mean tokens {sum(v[k][2] for k in z(t))/len(z(t)):.0f} |' for t in(None,'math','zebra')])
D={}
for x,y in(('JS',RV),('JK',RV),('JK','JS')):
    if x in V and y in V:
        D[x+y]=ci(lambda k:V[x][k][0]-V[y][k][0]);b=[k for k in K if V[x][k][1] and V[y][k][1]];print(f'{x} - {y}: right',P(D[x+y]),'| ended',P(ci(lambda k:V[x][k][1]-V[y][k][1])),*[f'| {t} '+P(ci(lambda k:V[x][k][0]-V[y][k][0],[i for i in IT if V[x][i+"#1"][3]==t])) for t in('math','zebra')],f'| both ended {len(b)}: right {sum(V[x][k][0] for k in b):.0f} / {sum(V[y][k][0] for k in b):.0f}, mean tokens {sum(V[x][k][2] for k in b)/max(1,len(b)):.0f} / {sum(V[y][k][2] for k in b)/max(1,len(b)):.0f}')
T=[("the rival's first lowering",L0)]+[(f'the conversion of {a}',{k:F[a,k] for k in K}) for a in('JS','JK') if a in V]
for w,t in T:
    u=sorted(t[k] for k in K);print(f'right and ended by {w} (median {u[len(u)//2]} written tokens):',*[f'{a} {sum(by(a,k,t[k]) for k in K):.0f}' for a in V],'of',len(K),*[f'| {x} - {y} '+P(ci(lambda k:by(x,k,t[k])-by(y,k,t[k]))) for x,y in(('JS',RV),('JK',RV),('JK','JS')) if x in V and y in V],'| still running then',*[f'{a} {sum(V[a][k][2]>t[k] for k in K)}' for a in V])
v=D['JS'+RV];print(f'FROZEN (JS - {RV}){OC}:','JOINT PAYS' if v[1]>0 else 'DEAD' if v[2]<1.5 else 'OPEN',P(v),'' if not one else '(seed 1 alone: not the frozen reading of N4)' if c=='a' else '')
