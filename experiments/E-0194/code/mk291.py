"""mk291.py (host): STEP 291 (partner p138): q179t50WSH = arm L on the counters with the HEADS of its key-row cuts permuted (seed 2910): same moments, widths, numbers of rows, bytes, reach; each head keeps its own energy order of rows. All heads are at 2 bit when rows start, so a permutation leaves the bytes alone
FROZEN before L's or this output is read: right % of the 420 lines, L - S, 100 texts, bootstrap: lower end > 0: the direct row PRICE is credited; interval across 0: the gain of L, if any, is extra capacity only and no score of ours is claimed for the rows. An ablation, no gate for L against X"""
import json,numpy as np
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';d=json.load(open(SP+'q179t50WLH.json'));P=np.random.default_rng(2910).permutation(768);T=d['rows'][0]['meta']['tab'];w=np.full(768,8);o=[];mv=0
for y in d['rows']: assert y['meta']['tab']==T
for n,e in T:
    e=json.loads(json.dumps(e));g=e.get('w',[]);G=[]
    for b,r,h in g:
        G.append([b,128,[i for i in h if w[i]!=b]] if r<128 else [b,r,h]);w[h]=b
    for b,r,h in g:
        if r<128: q=sorted(int(P[i]) for i in h);assert b==2 and (w[h]==2).all() and (w[q]==2).all(),n;G.append([b,r,q]);mv+=len(set(q)-set(h))
    # a head cut to 2 bit and to fewer rows in the same step appears once, with its last place
    s={}
    for b,r,h in sorted(G,key=lambda q:-q[1]):
        for i in h: s[i]=(b,r)
    if g: e['w']=[[*k,sorted(i for i,v in s.items() if v==k)] for k in sorted(set(s.values()),reverse=True)]
    o.append([n,e])
for y in d['rows']: y['rid']=y['rid'].replace('50WLH','50WSH');y['meta'].update(tab=o,by='step 291, heads of row cuts permuted',arm='d79t50WS')
json.dump(d,open(SP+'q179t50WSH.json','x'));print('row cuts given to another head',mv)
