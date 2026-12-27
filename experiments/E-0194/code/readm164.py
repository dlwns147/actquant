"""readm164.py CLASS OURS LAST KVONLY [HAND] [other ..] | test (host): step 164 main. CLASS b = N8 | c = N16 (right by 24,576: pu24_ files); arms = letters of main164.py's specs (d64<class><letter>) or full names of graded arms (d49bJA, d44cJK, ..)
Written before any output of step 164. Right = graded right and ended; 200 items x 2 seeds, paired, items resampled 10,000 times (generator and seed of read159.py / read161.py). FROZEN words, for OURS against each of LAST, KVONLY, HAND: BETTER if the 95 % interval is above 0; NOT BETTER THAN +3 if its upper end is below +3; else OPEN. All other pairs with OURS are told, no verdict
HAND = arm JKA (all blocks 4 > 3, state once, 3 > 2; last widths A2). It is on file on N8 (d49bJA); on N16 only JK with HX1017's widths is (d44cJK), so there main164.py go c H=HAND must be run for a pair that differs in the schedule alone
Batches: N8 50, N16 25 texts. An arm run at another batch size or on another card kind is other draws from the first token on"""
import json,random,sys,os
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
def load(n,pre):
    f=os.path.join(HERE,'regrade153.py');s=open(f).read();a="f'{R}pu_{a}_{t}.jsonl'";assert s.count(a)==2;ns=dict(__name__='rg',__file__=f);exec(compile(s.replace(a,a.replace('pu_',pre)),'regrade153','exec'),ns);V={};rows=os.path.exists(f'{R}rows_{n}_math.jsonl');W=ns['load'](n,False) if rows else None;rows or print(n,'has no rows_ file here: its by-value column repeats the graded score')
    for t in('math','zebra'):
        for y in map(json.loads,open(f'{R}{pre}{n}_{t}.jsonl')): V[y['id']]=(float(y['value']>0 and not y['hit_cap']),float(not y['hit_cap']),y['n_gen'],t,0. if y['hit_cap'] else W[y['id']][1] if rows else float(y['value']>0))
    return V
def read(c,arms,frozen,test=False):
    pre='pu24_' if c=='c' else 'pu_';full=lambda a:a if len(a)>1 else f'd64{c}{a}';N=list(dict.fromkeys(map(full,arms)));V={n:load(n,pre) for n in N};K=sorted(V[N[0]]);IT=sorted({k[:-2] for k in K});assert len(K)==400 and len(IT)==200 and all(sorted(v)==K for v in V.values()),{n:len(v) for n,v in V.items()};KIND={i:V[N[0]][i+'#1'][3] for i in IT}
    random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(10000)]
    def ci(f,t=None):
        s={i:(f(i+'#1')+f(i+'#2'))/2 for i in IT if t in(None,KIND[i])};q=sorted(100*sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b)) for b in B);return 100*sum(s.values())/len(s),q[250],q[9749]
    p=lambda v:f'{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]'
    if test: print('TEST on arms on file: the words mean nothing')
    for a in N:
        for t in(None,'math','zebra'): k=[q for q in K if t in(None,V[a][q][3])];m=lambda i:sum(V[a][q][i] for q in k)/len(k);print(f'{a} {t or "all":5} {len(k)} right {100*m(0):.1f} by value {100*m(4):.1f} ended {100*m(1):.1f} mean tokens {m(2):.0f} by seed',[round(200*sum(V[a][q][0] for q in k if q[-1]==s)/len(k),1) for s in '12'])
    a=N[0];A=V[a]
    for b in N[1:]:
        W=V[b];d=lambda i:lambda k:A[k][i]-W[k][i];m=ci(d(0));z=[k for k in K if A[k][1] and W[k][1]];w='BETTER' if m[1]>0 else 'NOT BETTER THAN +3' if m[2]<3 else 'OPEN'
        print(f'{a} - {b} right {p(m)} '+(f"FROZEN: {w}{' (and below 0)' if m[2]<0 else ''}" if b in map(full,frozen) else '(told, no verdict)')+f' | by value {p(ci(d(4)))} | ended {p(ci(d(1)))} | '+' | '.join(f'{t} {p(ci(d(0),t))}' for t in('math','zebra')))
        print(f'   both ended {len(z)}: right {sum(A[k][0] for k in z):.0f} / {sum(W[k][0] for k in z):.0f}, mean tokens {sum(A[k][2] for k in z)/len(z):.0f} / {sum(W[k][2] for k in z)/len(z):.0f}; only {a} ended {sum(A[k][1]>W[k][1] for k in K)}, only {b} {sum(A[k][1]<W[k][1] for k in K)}; right in one arm only {sum(A[k][0]>W[k][0] for k in K)} / {sum(A[k][0]<W[k][0] for k in K)}')
    return V
if __name__=='__main__':
    v=sys.argv[1:]
    if v==['test']:
        q=read('b',['d49bJA','d52bJL','d49bKA'],['d52bJL','d49bKA'],True);assert round(sum(x[0] for x in q['d49bJA'].values())/4,1)==89.8;q=read('c',['d44cJK','d40cK'],['d40cK'],True);assert abs(sum(x[0] for x in q['d44cJK'].values())/4-86.2)<.06 and abs(sum(x[0] for x in q['d40cK'].values())/4-72)<.06;print('TEST PASS: 89.8, 86.2, 72.0 as in RESEARCH.md')
    else: assert v[0] in 'bc' and len(v)>=4,__doc__;read(v[0],v[1:],v[2:5])
