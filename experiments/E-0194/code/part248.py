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
G=dict(lost=[k for k in V if not cl(V[k]) and cl(X[k])],both=[k for k in V if cl(V[k]) and cl(X[k])])
print({k:len(v) for k,v in G.items()},'| X close position, median: lost',np.median([X[k].index(TE) for k in G['lost']]),'both',np.median([X[k].index(TE) for k in G['both']]))
for a,o in(('X',X),('XW',V)):
    for g,K in G.items():
        r=collections.defaultdict(list)
        for k in K:
            t=o[k];t=t[:t.index(TE)] if cl(t) else t
            for b in range(0,min(len(t),20480),4096):
                s=t[b:b+4096]
                if len(s)<2048: continue
                x=T.decode(s).lower();r[b//4096].append([1000*len(re.findall(p,x))/len(s) for p in W.values()]+[len(set(s))/len(s)])
        for b in sorted(r): print(a,g,f'{b*4}K',len(r[b]),' '.join(f'{n} {v:.2f}' for n,v in zip([*W,'distinct'],np.mean(r[b],0))))
k=G['lost'][3];print('---- lost, tail',k,len(V[k]));print(T.decode(V[k][-500:]))
