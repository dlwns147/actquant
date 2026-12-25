"""post96.py (host, POST HOC): step 96's per-text losses: which token classes of the thinking carry the rise, and does any simple statistic order SOLVING (B): surprise tokens (exact p > .5 lost), numbers / names, late half, share of tokens where the arm's log p falls by > 2 nat"""
import json,os,re,numpy as np
from tokenizers import Tokenizer
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');L=('D0r','D0c','H0r','H0c','Ra','Rb','K56','F16','Rac','Rbc');SP={x['rid']:x for i in(0,1) for x in json.load(open(A+f'E-0191/specs/t96_{i}.json'))['rows']};Z={}
for a in('ZERO',)+L:
    for i in(0,1):
        for r in map(json.loads,open(A+f'E-0191/out/f/t96_{i}_{a}.jsonl')): Z.setdefault(a,{})[r['rid']]=np.array(r['st'],np.float32)[:len(SP[r['rid']]['hist'])-1]
B=dict(D0r=39,H0r=53,Ra=48,Rb=44,K56=47,F16=42);rk=lambda v:np.argsort(np.argsort(v)).astype(float);out={}
for k,x in SP.items():
    g=x['hist'];n=x['meta']['n_think'];t=[T.decode([q]) for q in g[1:n+1]];e=Z['ZERO'][k][:n,0];C=dict(all=np.ones(n,bool),sure=e>np.log(.9),unsure=e<np.log(.5),number=np.array([bool(re.search(r'\d',s)) for s in t]),word=np.array([bool(re.match(r'\s?[A-Z][a-z]+$',s)) for s in t]),late=np.arange(n)>n/2)
    for a in L:
        d=e-Z[a][k][:n,0]
        for c,m in C.items(): out.setdefault((c,a),[]).append(d[m].sum())
        out.setdefault(('sure lost > 2 nat',a),[]).append(((d>2)&C['sure']).sum());out.setdefault(('entropy rise',a),[]).append((Z[a][k][:n,3]-Z['ZERO'][k][:n,3]).sum());out.setdefault(('closing, mean log-odds',a),[]).append((Z[a][k][:n,1]-Z['ZERO'][k][:n,1]).mean())
for c in dict.fromkeys(c for c,_ in out):
    m={a:float(np.mean(out[c,a])) for a in L};o=list(B);print('%-24s'%c,{a:round(v,2) for a,v in m.items()},'Spearman with solving (6 arms) %.2f'%np.corrcoef(rk([-m[a] for a in o]),rk([B[a] for a in o]))[0,1])
