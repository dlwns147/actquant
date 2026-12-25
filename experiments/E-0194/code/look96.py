"""look96.py (host, POST HOC): the tokens the exact state is sure of (p > .9) and an arm loses by more than 2 nat, whole text: how many in the thinking / answer, which, with context"""
import json,numpy as np
from collections import Counter
from tokenizers import Tokenizer
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');L=('D0r','D0c','F16','Rb','Rbc','K56','Ra','Rac','H0r','H0c');SP={x['rid']:x for i in(0,1) for x in json.load(open(A+f'E-0191/specs/t96_{i}.json'))['rows']};Z={}
for a in('ZERO',)+L:
    for i in(0,1):
        for r in map(json.loads,open(A+f'E-0191/out/f/t96_{i}_{a}.jsonl')): Z.setdefault(a,{})[r['rid']]=np.array(r['st'],np.float32)[:len(SP[r['rid']]['hist'])-1]
EV={}
for a in L:
    c=Counter()
    for k,x in SP.items():
        g=x['hist'];n=x['meta']['n_think'];e=Z['ZERO'][k][:,0];d=e-Z[a][k][:,0]
        for i in np.where((e>np.log(.9))&(d>2))[0]: p='think' if i<n else 'answer';c[x['meta']['task'],p]+=1;EV.setdefault((k,i),{})[a]=float(d[i])
    s=[sum(d_>0 for d_ in [0]) ];print(a,dict(c),'texts hit',len({k for k,i in EV if a in EV[k,i]}))
for (k,i),v in sorted(EV.items(),key=lambda z:-len(z[1]))[:26]:
    g=SP[k]['hist'];print(k[:14],i,'of',SP[k]['meta']['n_think'],{a:round(q,1) for a,q in v.items()},repr(T.decode(g[max(0,i-22):i+1])[-90:]),'->',repr(T.decode([g[i+1]])))
