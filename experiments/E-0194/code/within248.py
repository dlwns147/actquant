"""part248.py (host): N16 .50 puzzles, where the thinking goes wrong with the 162 heads at 2 bit: share of the solved grid already stated as text goes on, re-check words, contradictions, in texts lost under XW (X closes) against texts both close. Tokens only"""
import json,re,collections,numpy as np
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';TE=248069;T=Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
W=dict(wait=r'\bwait\b',contra=r'contradict|conflict|impossible|violat',restart=r'start over|let me re-?(?:read|start|do|check)|re-?evaluate|from scratch',case=r'\bcase \d|\bassume\b|\bsuppose\b|\bif house',sol=r'final (?:answer|solution|grid|table)|all (?:clues|constraints) (?:are )?satisf')
def load(a):
    o={}
    for z in '01':
        S={r['rid']:r['meta'] for r in json.load(open(D+f'E-0191/specs/q179c50{a}{z}.json'))['rows']}
        for l in open(B+f'q179c50{a}{z}.jsonl'):
            x=json.loads(l)
            if S[x['rid']]['task']=='zebra': o[x['rid'].split('_')[0]+'#'+str(int(z)+1)]=x['gen']
    return o
X,V=load('X'),load('XW');cl=lambda g:TE in g

from math import comb
its=sorted({k.split('#')[0] for k in V});n0=0;R={}
for i in its:
    a,b=V[i+'#1'],V[i+'#2']
    if cl(a)==cl(b): continue
    n0+=1;f,g=(b,a) if cl(a) else (a,b)
    e=[(t[:t.index(TE)] if cl(t) else t) for t in(f,g)]
    for lo,hi in((4096,8192),(8192,12288)):
        if min(map(len,e))<hi: continue
        c=[[len(re.findall(p,T.decode(t[lo:hi]).lower())) for p in(W['contra'],W['case'])] for t in e];R.setdefault(lo,[]).append(c)
print('items with one attempt closed, one not',n0)
for lo,v in R.items():
    v=np.array(v)
    for j,n in enumerate(('contra','case')): d=v[:,0,j]-v[:,1,j];print(lo,n,'pairs',len(d),'failed attempt more',(d>0).sum(),'fewer',(d<0).sum(),'tied',(d==0).sum(),'mean',d.mean().round(2))

