"""read161.py [test] (host): step 161 main, N8, 200 items x 2 seeds, reading frozen in plan.md ('#### Step 161 main') before any output: GRAD-A (d61bG: our automatic last widths A2, order and times by the exact search) and JLg-A (d61bL: same widths, gradual, state last) against JKA (d49bJA: same widths, state once, hand order).
Right = graded right and ended. Paired, items resampled 10,000 times. FROZEN words, for GRAD-A - JKA and GRAD-A - JLg-A only: BETTER if the 95 % interval is above 0; NOT BETTER THAN +3 if its upper end is below +3; else OPEN. GRAD-A - GRAD (d59bG, last widths HX1017) is told, no verdict; left out, told, while it is not graded
First lowering = first entry of an arm's table (JKA: first block that does not fit at 4 bit beside the 8-bit state); texts that ended before it cannot differ between arms on one card kind and one batch size.  by value: grader of regrade153.py
Halves (25 rows, as161.py mk159 split): GRAD-A and JLg-A of an item ran in the same split; against JKA (batches of 50), and against GRAD where the split differs, the texts are other draws from the first tokens on
read() is used by the reader of the arm with middle widths too.   test = arms on file in the places: JL (d52bJL) for GRAD-A, KA (d49bKA) for JLg-A, JK (d44bJK) for GRAD; JKA must be 89.8"""
import json,random,sys,os
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import as161,regrade153 as RG
R=RG.R;PARTS=[f'{i:02d}' for i in range(8)]
def split(f):
    if f is None: return {n:[n] for n in PARTS}
    S={r['part']:r['tags'] for r in map(json.loads,open(R+f))};assert sorted(S)==PARTS,(f,sorted(S));return S
def read(F,SPL,REF,FROZEN,TOLD,test=False,may=(),OTHER=('GRAD',)):
    """F arm -> graded name; SPL arm -> split file (absent: whole parts); REF: arm whose first lowering is by rule, not by table; may: arms that may be missing"""
    Q=as161.load('mk159');V={};W={};X={};F=dict(F)
    for a in may:
        if a in F and not all(os.path.exists(f'{R}pu_{F[a]}_{t}.jsonl') for t in('math','zebra')): print(f'{a} ({F[a]}) is not graded yet: left out');del F[a]
    FROZEN,TOLD=([(a,b) for a,b in P if a in F and b in F] for P in(FROZEN,TOLD))
    for a,n in F.items():
        V[a]={y['id']:(float(y['value']>0 and not y['hit_cap']),float(not y['hit_cap']),y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(f'{R}pu_{n}_{t}.jsonl'))};W[a]={k:v[1] for k,v in RG.load(n,False).items()}
    K=sorted(V[REF]);IT=sorted({k[:-2] for k in K});assert len(K)==400 and len(IT)==200 and all(sorted(V[a])==K==sorted(W[a]) for a in F),{a:len(V[a]) for a in F}
    SP={a:split(SPL.get(a)) for a in F};H={}
    for i in PARTS:
        for x in Q.rd(f'b{F[REF]}_{i}')['rows']:
            k=x['group']+'#'+x['rid'][-1];p=len(x['prompt_ids']);X[k]={'p':p,'M':x['meta']['M'],REF:Q.first(p,x['meta']['M'])-p}
            for a in F: H[a,k]=len(SP[a][i])>1
        for a,n in F.items():
            if a==REF: continue
            for x in Q.rd(f'b{n}_{i}')['rows']:
                k=x['group']+'#'+x['rid'][-1];p=len(x['prompt_ids']);assert X[k]['p']==p and X[k]['M']==x['meta']['M'],(a,k,'another prompt or cap than',REF);T=x['meta'].get('tab');assert T or test,(a,k,'has no table');X[k][a]=min(e[0] for e in T)-p if T else X[k][REF]
    assert sorted(X)==K and all(a in v for v in X.values() for a in F)
    random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(10000)];KIND={i:V[REF][i+'#1'][3] for i in IT}
    def ci(f,t=None,I=None):
        s={i:(f(i+'#1')+f(i+'#2'))/2 for i in I or IT if t in(None,KIND[i])};q=sorted(100*sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b)) for b in B);return 100*sum(s.values())/len(s),q[250],q[9749]
    p=lambda v:f'{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]';w=max(map(len,F))
    if test: print('TEST: arms on file in the places of',{a:n for a,n in F.items()},'- the words below mean nothing')
    print('equal prompts and caps in every arm; parts in halves:',{a:[k for k,v in SP[a].items() if len(v)>1] for a in F})
    for a in V:
        for t in(None,'math','zebra'): k=[q for q in K if t in(None,V[REF][q][3])];m=lambda i:sum(V[a][q][i] for q in k)/len(k);print(f"{a:{w}} {t or 'all':5} {len(k)} right {100*m(0):.1f} ended {100*m(1):.1f} mean tokens {m(2):.0f} by value {100*sum(W[a][q] for q in k)/len(k):.1f} by seed",[round(200*sum(V[a][q][0] for q in k if q[-1]==s)/len(k),1) for s in '12'])
    for a,b in FROZEN+TOLD:
        d=lambda i:lambda k:V[a][k][i]-V[b][k][i];n=lambda k:min(X[k][a],X[k][b]);m=ci(d(0));both=[k for k in K if V[a][k][1] and V[b][k][1]];early=lambda q,k:V[q][k][0]*(V[q][k][2]<=n(k));late=[k for k in K if V[a][k][2]>n(k) and V[b][k][2]>n(k)];z=max(1,len(both))
        print(f'{a} - {b} right {p(m)}'+(f" FROZEN: {'BETTER' if m[1]>0 else 'NOT BETTER THAN +3' if m[2]<3 else 'OPEN'}{' (and below 0)' if m[2]<0 else ''}" if (a,b) in FROZEN else ' (told, no verdict)')+f" | by value {p(ci(lambda k:W[a][k]-W[b][k]))} | ended {p(ci(d(1)))} | "+' | '.join(f'{t} {p(ci(d(0),t))}' for t in('math','zebra')))
        print(f"   both ended {len(both)}: right {int(sum(V[a][k][0] for k in both))} / {int(sum(V[b][k][0] for k in both))}, mean tokens {sum(V[a][k][2] for k in both)/z:.0f} / {sum(V[b][k][2] for k in both)/z:.0f}; only {a} ended {sum(V[a][k][1]>V[b][k][1] for k in K)}, only {b} {sum(V[a][k][1]<V[b][k][1] for k in K)}; right in one arm only {sum(V[a][k][0]>V[b][k][0] for k in K)} / {sum(V[a][k][0]<V[b][k][0] for k in K)}")
        print(f"   right before the first lowering {p(ci(lambda k:early(a,k)-early(b,k)))} ({'other first-stage constants: other texts from the start' if {a,b}&set(OTHER) else '0 on one card kind and one batch size'}); texts that ran past it in both arms {len(late)}: right {int(sum(V[a][k][0] for k in late))} / {int(sum(V[b][k][0] for k in late))}; first lowering, written tokens, median {sorted(X[k][a] for k in K)[200]} / {sorted(X[k][b] for k in K)[200]}")
        same=lambda i:all(H[a,i+s]==H[b,i+s] for s in('#1','#2'));hf=lambda i:any(H[q,i+s] for q in(a,b) for s in('#1','#2'));G=[(l,[i for i in IT if f(i)]) for l,f in(('same split, whole parts',lambda i:same(i) and not hf(i)),('same split, halves',lambda i:same(i) and hf(i)),('other split',lambda i:not same(i)))];G=[g for g in G if g[1]]
        if len(G)>1: print('   by split: '+' | '.join(f'{l} {len(I)} items {p(ci(d(0),None,I))}' for l,I in G))
        elif G[0][0]=='other split': print('   all items ran in another split in the two arms')
if __name__=='__main__':
    T=sys.argv[1:]==['test'];assert T or not sys.argv[1:],__doc__
    F={'GRAD-A':'d52bJL','JLg-A':'d49bKA','JKA':'d49bJA','GRAD':'d44bJK'} if T else {'GRAD-A':'d61bG','JLg-A':'d61bL','JKA':'d49bJA','GRAD':'d59bG'}
    read(F,{} if T else {'GRAD-A':'split_d61b.jsonl','JLg-A':'split_d61b.jsonl','GRAD':'split_d59b.jsonl'},'JKA',[('GRAD-A','JKA'),('GRAD-A','JLg-A')],[('GRAD-A','GRAD'),('JLg-A','JKA')],T,('GRAD',))
