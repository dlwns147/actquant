"""px2.py: exploratory after step 18: which tokens before </think> carry the W5S deficit (log p W5S - log p HX1017 on the same exact text)"""
import json,numpy as np,collections
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); O='/SSD/actquant_rloop/work/rloop/experiments/E-0191/calls/px_out/'; Z={}
E={(k,r['group']):r for k in (0,1) for r in map(json.loads,open(f'out/d/EE_{k}.jsonl'))}
for p in ('HX1017','W5S','DB7'):
    for r in map(json.loads,open(O+f'px_{p}.jsonl')):
        m=r['meta']
        if m['arm']=='P': Z[p,m['k'],r['group']]=(np.array(r['st'])[:m['c'],:4],r['gen'][1:m['c']+1])
K=sorted({k[1:] for k in Z}); d=lambda p,k:Z[(p,)+k][0][:,0]-Z[('HX1017',)+k][0][:,0]
for p in ('W5S','DB7'): print(p,'mean by position before the close -1..-24',[round(float(np.mean([d(p,k)[-j] for k in K])),2) for j in range(1,25)])
print('last 12 tokens, commonest endings'); print(collections.Counter(T.decode(Z[('W5S',)+k][1][-6:]) for k in K).most_common(12))
W=[]; tot=np.array([d('W5S',k)[-64:].sum() for k in K]); print('per text deficit last 64: quantiles',np.percentile(tot,[5,25,50,75,95]).round(2),'share below 0',np.mean(tot<0))
for k in K:
    x=d('W5S',k)[-64:]; g=Z[('W5S',)+k][1][-64:]; i=int(np.argmin(x)); W.append((x[i],repr(T.decode(g[max(0,i-14):i])),repr(T.decode([g[i]])),len(g)-i,round(float(Z[('HX1017',)+k][0][-64:][i,0]),2),round(float(Z[('W5S',)+k][0][-64:][i,0]),2),round(float(np.array(E[k]['st'])[:len(Z[('HX1017',)+k][1])][-64:][i,0]),2)))
W.sort(); print('largest single-token deficit per text: (d, context, token, tokens before close, logp HX, W5S, exact)'); [print(w) for w in W[:28]]
print('share of the last-64 deficit from the single worst token',round(sum(w[0] for w in W)/tot.sum(),2)); c=collections.defaultdict(list)
for k in K:
    x=d('W5S',k)[-64:]; g=Z[('W5S',)+k][1][-64:]
    for a,b in zip(g,x): c[T.decode([a])].append(b)
print('tokens by total deficit',[(repr(t),round(sum(v),1),len(v)) for t,v in sorted(c.items(),key=lambda z:sum(z[1]))[:16]])
u=[]
for k in K:
    x=d('W5S',k); n=np.array(np.arange(len(x))); g=Z[('W5S',)+k][1]
    for a,b in zip(g[1024:-512],x[1024:-512]): c['EARLY'+T.decode([a])].append(b)
print('the same tokens before the last 512 (mean, n)',[(repr(t),round(float(np.mean(c['EARLY'+t])),3),len(c['EARLY'+t]),'late',round(float(np.mean(v)),3)) for t,v in sorted(((t,v) for t,v in c.items() if not t.startswith('EARLY')),key=lambda z:sum(z[1]))[:16] if 'EARLY'+t in c])
