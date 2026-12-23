"""fork194.py ARMS: step 13. Same prefix up to a stated answer, 1,024 free tokens under each arm. C closed; S1 = chance to close in the first 128 free tokens from the saved log p(close); R = a reopening paragraph comes before any close; first event; prompt bootstrap against EX. Env SHOW=n: n blind samples of the first free 60 tokens with the label"""
import json,re,sys,os,numpy as np
from transformers import AutoTokenizer
R='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');RE=re.compile(r"\b(wait|hmm|let me (re|double|check|verify|think|consider|try|look)|let's (re|double|check|verify|try|consider|look|test)|double[- ]?check|re-?(check|read|verify|evaluate|calculate|examine|consider)|alternative(ly)?|another (way|approach|interpretation|possibility)|is it possible|what if|actually|however|but (is|what|could|if)|one more|self-correction|check (if|for|the))\b|\?",re.I)
Z={}
for a in sys.argv[1:]:
    o={}
    for l in open(R+f'E-0191/out/f/k_{a}.jsonl'):
        r=json.loads(l);b=r['t_b'];g=r['gen'];f=g[b:];c=f.index(248069) if 248069 in f else None;s=T.decode(f[:c] if c is not None else f);m=RE.search(s);p=np.exp(np.array([x[1] for x in r['st']],float)[-len(f):]) if len(f) else np.zeros(1);P=re.split(r'\n\s*\n',s);pos=len(T.encode(s[:m.start()],add_special_tokens=False)) if m else None;o[r['rid']]=dict(g=r['group'],C=c is not None,R=m is not None,S1=1-np.exp(np.log1p(-np.clip(p[:128],0,.999999)).sum()),S0=float(p[:4].sum()),n=len(RE.findall(s))/max(len(f),1)*1000,pos=pos,t=c,s=T.decode(f[:60]))
    Z[a]=o
K=sorted(set.intersection(*[set(z) for z in Z.values()]));G=sorted({Z[sys.argv[1]][k]['g'] for k in K});j=np.random.default_rng(0).integers(0,len(G),(4000,len(G)))
def pr(a,f): return np.array([np.mean([100.*f(Z[a][k]) for k in K if Z[a][k]['g']==g]) for g in G])
F=dict(closed=lambda x:x['C'],chance_first_128=lambda x:x['S1'],closed_without_reopening=lambda x:x['C'] and not x['R'],reopened=lambda x:x['R'],reopened_in_first_128=lambda x:x['pos'] is not None and x['pos']<128,reopen_words_per_1000=lambda x:x['n']/100)
print('rows',len(K),'prompts',len(G))
for n,f in F.items(): e=pr(sys.argv[1],f);print(f'{n:26}',f'{sys.argv[1]} {e.mean():.1f}',*[f'| {a} {pr(a,f).mean():.1f} ({(pr(a,f)-e).mean():+.1f} [%.1f, %.1f])'%tuple(np.percentile((pr(a,f)-e)[j].mean(1),[2.5,97.5])) for a in sys.argv[2:]])
n=int(os.environ.get('SHOW',0));r=np.random.default_rng(1)
for i in range(n): a=sys.argv[1+int(r.integers(len(sys.argv)-1))];x=Z[a][K[int(r.integers(len(K)))]];print('--','REOPEN' if x['R'] and x['pos']<60 else 'close' if x['C'] and x['t']<60 else 'other',repr(x['s'][:200]))
