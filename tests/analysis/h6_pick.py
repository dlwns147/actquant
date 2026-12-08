import json,glob,sys,numpy as np
from collections import defaultdict
B='/home1/leesangjun/SJ/actquant/search/save/awq_table/'
rng=np.random.default_rng(0)
out={}
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    J={};C={}
    for f in glob.glob(B+f'2611170330_j16kSR/{m}*/*.jsonl'):
        for l in open(f): r=json.loads(l); J[r['id']]=np.log(np.array(r['J']))
    for f in glob.glob(B+f'2611150700_margSR/{m}/*.jsonl'):
        for l in open(f):
            r=json.loads(l); M=np.array(r['M']).sum(0); C[r['id']]=-M[[3,4],2].sum()/M[[3,4],0].sum()
    S=json.load(open(f'/home1/leesangjun/SJ/actquant/twin/srpick_{m}.json'))
    byb=defaultdict(list)
    for i in sorted(set(J)|set(C)): byb[i.split(':')[0]].append(i)
    res=[]
    for s in S:
        b=s['budget']; ids=[i for i in byb[b] if i in J and i in C]
        miss=[i for i in byb[b] if i not in J or i not in C]
        s0=min(ids,key=lambda i:J[i].mean())
        band=[]; IX=np.random.default_rng(0).integers(0,16,(20000,16))
        for i in ids:
            d=J[i]-J[s0]; bs=d[IX].mean(1)
            if np.percentile(bs,2.5)<=0: band.append(i)
        pk=min(band,key=lambda i:C[i])
        res.append(dict(budget=b,cur=s['s0'],srpick=s['sr'],j16min=s0,band=len(band),n=len(ids),miss=len(miss),h6=pk))
        print(m,b,'n',len(ids),'miss',len(miss),'J16min',s0,'band',len(band),'H6',pk,'cur',s['s0'],'sr',s['sr'],'C+ h6 %.3f cur %.3f'%(C[pk],C.get(s['s0'],np.nan)))
    out[m]=res
json.dump(out,open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h6_picks.json','w'))
