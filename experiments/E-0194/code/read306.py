"""read306.py: step 306 stage 1, the frozen gate of mk306.py at 16,384 tokens. needs b/ref306_U.jsonl and its scores"""
import json,numpy as np,collections,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/ref306_U';X=[json.loads(l) for l in open(D+'.jsonl')];V={q['id']:q for q in json.load(open(D+'.score.json'))};G=collections.defaultdict(list)
for x in X: G[x['task']].append(x);G[x['task']+' / '+x['level']].append(x)
for k in sorted(G):
    L=G[k];n=np.array([len(x['gen']) for x in L]);e=np.array([x['stopped'] for x in L])&(n<=16384);r=np.array([V[x['id']]['value']>0 for x in L])&e;m=np.median(n);w=100*(1-r[e].mean()) if e.any() else float('nan');ok=[100*e.mean()>=85,50<=100*r.mean()<=85,w>=15,4096<=m<=16384]
    print(f"{k:34} n {len(L):3} ends {100*e.mean():5.1f} right {100*r.mean():5.1f} wrong among ended {w:5.1f} tokens median {m:6.0f} [{np.percentile(n,25):.0f}, {np.percentile(n,75):.0f}]",'PASS' if all(ok) else 'fails '+','.join(a for a,b in zip(('ends','right','wrong','length'),ok) if not b))
