"""mk116.py (host): step 116. Puzzle texts of step 96 (exact state, right), padded behind their end so that the pricing window [s, s + 2,048) holds the whole answer; one spec per s. Weights on the answer tokens the exact state is sure of (p >= .99): ones (m) and random signs (r1, r2); everything else 0 -> E-0191/specs/t116_S.json, E-0194/w116_{m,r1,r2}.npz"""
import json,numpy as np,zlib
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';S=A+'E-0191/specs/';TE=248069;Z={}
for i in(0,1):
    for r in map(json.loads,open(A+f'E-0191/out/f/t96_{i}_ZERO.jsonl')): Z[r['rid']]=np.array(r['st'],float)[:,0]
G={s:[] for s in(1024,2048,3072,4096,5120,6144)};W={k:{} for k in('m','r1','r2')};n=0
for i in(0,1):
    for x in json.load(open(S+f't96_{i}.json'))['rows']:
        if x['meta']['task']!='zebra': continue
        p,L,t=len(x['prompt_ids']),len(x['prompt_ids'])+len(x['hist']),x['hist'].index(TE);s=next((s for s in G if s+2048>=L and p<=s-256),None)
        if s is None or p+t<s: continue
        G[s].append((x,p,L,t))
pick=[(s,)+q for s in G for q in G[s]];pick=[pick[i] for i in sorted(np.random.default_rng(116).choice(len(pick),min(36,len(pick)),False))];O={s:[] for s in G}
for s,x,p,L,t in pick:
    h=x['hist']+[198]*(s+2049-L);lp=Z[x['rid']];w=np.zeros(len(h));j=np.arange(t+1,len(x['hist']));j=j[lp[j-1]>=np.log(.99)];w[j]=1;g=np.random.default_rng([116,zlib.crc32(x['rid'].encode())]);n+=len(j)
    for k,v in(('m',w),('r1',w*g.choice([-1,1],len(w))),('r2',w*g.choice([-1,1],len(w)))): W[k][x['rid']]=v
    O[s].append(dict(rid=x['rid'],group=x['group'],prompt_ids=x['prompt_ids'],hist=h,meta=dict(task='zebra',s=s,end=len(x['hist']),n_think=t)))
for s,r in O.items():
    if r: json.dump(dict(plan='HX1017',rows=r),open(S+f't116_{s}.json','w'))
for k,v in W.items(): np.savez(A+f'E-0194/w116_{k}.npz',**v)
print({s:len(r) for s,r in O.items()},'texts',len(pick),'sure answer tokens',n)
