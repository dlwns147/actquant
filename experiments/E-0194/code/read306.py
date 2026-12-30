"""read306.py: step 306 stage 1, the frozen gate of mk306.py at 16,384 tokens. needs b/ref306_U.jsonl and its scores
AMENDED 12-30 17:5x before any output existed or was read (p153): STAGE 2 = our gradual method X at .50, not everything at 2 bit from the start (that lost 70.8 points on the 420 counters with 44 of 48 ended texts missing the last line, while gradual X .60 lost .8: it would pass any task and shows no room).
 A task is proposed as MAIN when X at .50 is >= 5 points below uncompressed among texts BOTH arms end with an answer that can be read (paired, interval above 0); told beside: no answer, unreadable answer, all texts, and by the uncompressed model's own length. Loses only by not ending or by form = robustness test; X level with uncompressed = not for judging the score
"""
import json,re,numpy as np,collections,sys
PAT=dict(gpqa=r'answer\W{0,8}[ABCD]\b|\b[ABCD]\b',bbeh=r'answer is',kor=r'\[\[.*?\]\]',rg=r'<answer>.*?</answer>',lcb=r'```')
def given(x): t=x['text'];return '</think>' in t and bool(re.search(PAT[x['task']],t.split('</think>')[-1],re.S|re.I))
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/'+(sys.argv[1] if len(sys.argv)>1 else 'ref306_U');X=[json.loads(l) for l in open(D+'.jsonl')];V={q['id']:q for q in json.load(open(D+'.score.json'))};G=collections.defaultdict(list)
for x in X: G[x['task']].append(x);G[x['task']+' / '+x['level']].append(x)
for k in sorted(G):
    L=G[k];n=np.array([len(x['gen']) for x in L]);e=np.array([x['stopped'] for x in L])&(n<=16384);r=np.array([V[x['id']]['value']>0 for x in L])&e;m=np.median(n);w=100*(1-r[e].mean()) if e.any() else float('nan');ok=[100*e.mean()>=85,50<=100*r.mean()<=85,w>=15,4096<=m<=16384]
    g=np.array([given(x) for x in L]);print(f"{k:34} n {len(L):3} ends {100*e.mean():5.1f} right {100*r.mean():5.1f} wrong among ended {w:5.1f} ended without a readable answer {100*(e&~g).mean():4.1f} tokens median {m:6.0f} [{np.percentile(n,25):.0f}, {np.percentile(n,75):.0f}]",'PASS' if all(ok) else 'fails '+','.join(a for a,b in zip(('ends','right','wrong','length'),ok) if not b))
