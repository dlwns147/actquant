"""tok74.py: post hoc, no GPU: on the fixed texts of steps 73 (F1u / HC writers) and 74 b (FP16 writer): change of the log-chance of the WRITTEN token, by kind of token, when layers 8-15 are freed (K1, C1, C2 in F1; G1, J1 in HC). Host"""
import json,re,numpy as np
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');rg=np.random.default_rng(0);N=['Fc','C1','C2','K1','Hc','G1','J1'];X=[]
for s in('73','74'):
    Z={n:{r['group']:r for r in map(json.loads,open(D+f'E-0191/out/f/t{s}_{n}.jsonl'))} for n in N}
    for k,r in Z['Fc'].items():
        h=r.get('hist') or r['gen'];X.append((r['meta']['writer'],h,{n:np.array(Z[n][k]['st'],float)[:r['t_b']-1,0] for n in N}))
V={};d=lambda t:V.setdefault(t,T.decode([t]))
def kind(p,t):
    w=d(t).strip();q=d(p)
    if w=='Wait': return 'Wait'
    if w in('But','However','Actually','Hmm','Alternatively','Oh','No'): return 'other doubt'
    if re.search(r'[.\n:]\s*$',q): return 'start of a sentence / line'
    if re.search(r'\d',w): return 'number'
    if re.fullmatch(r'[A-Z][a-z]+',w): return 'Capitalised word'
    if re.fullmatch(r'\W+',w or ' '): return 'punctuation'
    return 'other word'
print(len(X),'texts')
for wr in('EE','HC','F1u'):
    S={}
    for w,h,L in X:
        if w!=wr: continue
        n=len(L['Fc']);K=[kind(h[i],h[i+1]) for i in range(n)];a={}
        for k in set(K): m=np.array([x==k for x in K]);a[k]=(m.sum(),{c:L[c][m].sum() for c in N})
        for k,v in a.items(): S.setdefault(k,[]).append(v)
    for k in sorted(S,key=lambda k:-sum(v[0] for v in S[k])):
        c=np.array([v[0] for v in S[k]],float);j=rg.integers(0,len(c),(4000,len(c)));o=[]
        for a,b in(('K1','Fc'),('C1','Fc'),('C2','Fc'),('J1','Hc'),('G1','Hc')): e=np.array([v[1][a]-v[1][b] for v in S[k]]);o.append('%s %+.1f [%.1f, %.1f]'%(a,1000*e.sum()/c.sum(),*np.percentile(1000*e[j].sum(1)/c[j].sum(1),(2.5,97.5))))
        print('%-4s %-27s n %6d, log-chance x 1,000 per such token:'%(wr,k,c.sum()),' | '.join(o))
