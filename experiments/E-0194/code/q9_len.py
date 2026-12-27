"""q9_len.py (host): counts of items by the 9B original's MEAN whole length of two ended runs, by pool and kind; no grading"""
import json,glob,collections
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/q9/ref/';R={}
for f in sorted(glob.glob(P+'*.jsonl')):
    n=f.split('/')[-1]
    for l in open(f): x=json.loads(l);p,s=('dev634',int(n[6])) if n[:5]=='ref82' else (n[:-9],x['run']);R.setdefault((p,x['group']),{})[s]=(len(x['gen']),x['stopped'],x['meta']['task'])
for p in sorted({k[0] for k in R}):
    V=[v for k,v in R.items() if k[0]==p and len(v)==2];print(p,'items',len(V),'both ended',sum(v[1][1] and v[2][1] for v in V),{f'{lo}-{hi}':dict(collections.Counter(v[1][2] for v in V if v[1][1] and v[2][1] and lo<=(v[1][0]+v[2][0])/2<hi)) for lo,hi in((2048,4096),(6144,10240),(12288,20480))})
