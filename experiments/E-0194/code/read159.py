"""read159.py [test] (host): step 159, N8, two seeds, rule frozen in plan.md before any output: GRAD (bG: state heads and KV blocks both go down one by one, exact plan on the fork prices) and JLg (bL: gradual, state last) against JK and JL.
Right = graded right and ended. Paired, the 200 items resampled (10,000 draws). FROZEN words: BETTER if the 95 % interval is above 0; NOT BETTER THAN +3 if its upper end is below +3; else OPEN; for GRAD - JK and GRAD - JLg only
First lowering of an arm = first entry of its table (JK, JL: first block that does not fit at 4 bit beside the 8-bit state). Texts that ended before it cannot differ between arms on one card kind.  by value: grader of regrade153.py
Halves (25 rows, mk159.py split): both arms of an item ran in the same split; against JK and JL (batches of 50) their texts are other draws from the first tokens on, told apart below
test = JL and JS in the places of GRAD and JLg (JL - JK must be step 152's +1.0)"""
import json,random,sys,os
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import regrade153 as RG,mk159 as Q
T=sys.argv[1:]==['test'];F=dict(GRAD='d52bJL',JLg='d44bJS',JK='d44bJK',JL='d52bJL') if T else dict(GRAD='d59bG',JLg='d59bL',JK='d44bJK',JL='d52bJL');R=RG.R;V={};W={};X={}
for a,n in F.items():
    V[a]={y['id']:(float(y['value']>0 and not y['hit_cap']),float(not y['hit_cap']),y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(f'{R}pu_{n}_{t}.jsonl'))};W[a]={k:v[1] for k,v in RG.load(n,False).items()}
K=sorted(V['JK']);IT=sorted({k[:-2] for k in K});assert len(K)==400 and len(IT)==200 and all(sorted(V[a])==K==sorted(W[a]) for a in F),{a:len(V[a]) for a in F}
SP={r['part']:r['tags'] for r in map(json.loads,open(R+'split_d59b.jsonl'))} if not T else {f'{i:02d}':[f'{i:02d}'] for i in range(8)};assert len(SP)==8
for i in range(8):
    for x in Q.rd(f'bd44bJK_{i:02d}')['rows']: k=x['group']+'#'+x['rid'][-1];p=len(x['prompt_ids']);X[k]=dict(p=p,half=len(SP[f'{i:02d}'])>1,JK=Q.first(p,x['meta']['M'])-p);X[k]['JL']=X[k]['JK']
    for a in('GRAD','JLg'):
        for x in Q.rd(f'b{F[a]}_{i:02d}')['rows']: X[x['group']+'#'+x['rid'][-1]][a]=(min(n for n,_ in x['meta']['tab'])-len(x['prompt_ids'])) if not T else X[x['group']+'#'+x['rid'][-1]]['JK']
random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(10000)];KIND={i:V['JK'][i+'#1'][3] for i in IT}
def ci(f,t=None,I=None):
    s={i:(f(i+'#1')+f(i+'#2'))/2 for i in I or IT if t in(None,KIND[i])};q=sorted(100*sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b)) for b in B);return 100*sum(s.values())/len(s),q[250],q[9749]
HF={h:[i for i in IT if all(X[i+s]['half']==h for s in('#1','#2'))] for h in(False,True)};print('parts',SP,'| items with both seeds in whole parts',len(HF[False]),', in halves',len(HF[True]))
p=lambda v:f'{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]';n=lambda k,a,b:min(X[k][a],X[k][b])
for a in V:
    for t in(None,'math','zebra'): k=[q for q in K if t in(None,V['JK'][q][3])];m=lambda i:sum(V[a][q][i] for q in k)/len(k);print(f"{a:5} {t or 'all':5} {len(k)} right {100*m(0):.1f} ended {100*m(1):.1f} mean tokens {m(2):.0f} by value {100*sum(W[a][q] for q in k)/len(k):.1f} by seed",[round(200*sum(V[a][q][0] for q in k if q[-1]==s)/len(k),1) for s in '12'])
for a,b in(('GRAD','JK'),('GRAD','JLg'),('JLg','JL'),('GRAD','JL')):
    d=lambda i:lambda k:V[a][k][i]-V[b][k][i];m=ci(d(0));both=[k for k in K if V[a][k][1] and V[b][k][1]];early=lambda q,k:V[q][k][0]*(V[q][k][2]<=n(k,a,b));late=[k for k in K if V[a][k][2]>n(k,a,b) and V[b][k][2]>n(k,a,b)]
    print(f'{a} - {b} right {p(m)}'+(f" FROZEN: {'BETTER' if m[1]>0 else 'NOT BETTER THAN +3' if m[2]<3 else 'OPEN'}{' (and below 0)' if m[2]<0 else ''}" if (a,b) in(('GRAD','JK'),('GRAD','JLg')) else '')+f" | by value {p(ci(lambda k:W[a][k]-W[b][k]))} | ended {p(ci(d(1)))} | "+' | '.join(f'{t} {p(ci(d(0),t))}' for t in('math','zebra')))
    print(f"   both ended {len(both)}: right {int(sum(V[a][k][0] for k in both))} / {int(sum(V[b][k][0] for k in both))}, mean tokens {sum(V[a][k][2] for k in both)/len(both):.0f} / {sum(V[b][k][2] for k in both)/len(both):.0f}; only {a} ended {sum(V[a][k][1]>V[b][k][1] for k in K)}, only {b} {sum(V[a][k][1]<V[b][k][1] for k in K)}; right in one arm only {sum(V[a][k][0]>V[b][k][0] for k in K)} / {sum(V[a][k][0]<V[b][k][0] for k in K)}")
    print(f"   right before the first lowering {p(ci(lambda k:early(a,k)-early(b,k)))} (0 on one card kind and one batch size); texts that ran past it in both arms {len(late)}: right {int(sum(V[a][k][0] for k in late))} / {int(sum(V[b][k][0] for k in late))}; first lowering, written tokens, median {sorted(X[k][a] for k in K)[200]} / {sorted(X[k][b] for k in K)[200]}")
    if HF[True]: print('   by split: '+' | '.join(f"{w} {len(HF[h])} items {p(ci(d(0),None,HF[h]))}" for h,w in((False,'whole'),(True,'halves')) if HF[h]))
