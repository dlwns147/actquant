"""select151b.py [--partial]: F16 only, from pool147 + pool151b (step 151b, frozen before the new lengths); copy of select151.py. select151.py [--partial] (host, light; step 151, rule frozen 12-27 10:18): F8.json, F16.json from the two 24,576-token runs of ref151 (uncompressed original).
Both runs end by themselves; MEAN length 6,144..10,240 -> F8, 12,288..20,480 -> F16 (the bands of select140.py, asserted against N8 / N16 below). All that qualify, at most 100 maths + 100 puzzles each, Random(151), kinds in the order maths, puzzles, by group name, F8 first. None filled in. Lengths and stops only, never right / wrong"""
import json,sys,os,random
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';P=D+'panel151/';J=lambda f:[json.loads(l) for l in open(f)];CAP=24576;B=dict(F8=(6144,10240),F16=(12288,20480));part='--partial' in sys.argv
for a,b in(('F8','N8'),('F16','N16')):
    v=[(x['len1']+x['len2'])/2 for x in json.load(open(D+f'panel140/{b}.json'))['items']];print(b,'mean lengths on file',min(v),max(v),'band used',B[a]);assert B[a][0]<=min(v) and max(v)<=B[a][1],(a,'band differs')
P2=D+'panel151b/';pool={x['group']:x for f in('panel147/pool147.jsonl','panel151b/pool151b.jsonl') for x in J(D+f)};used={x['group'] for x in json.load(open(D+'panel147/F4.json'))['items']};S=[(p,f) for p in(P,P2) for f in sorted(os.listdir(p+'shards'))];H=[(p,f) for p,f in S if os.path.exists(p+f.replace('shard_','ref_'))];print('shards',len(H),'of',len(S));assert part or H==S;L={}
for p,f in H:
    w={x['group'] for x in J(p+'shards/'+f)};n=0
    for r in J(p+f.replace('shard_','ref_')): assert r['group'] in w and len(r['gen'])<=CAP and r['run'] not in L.get(r['group'],{});L.setdefault(r['group'],{})[r['run']]=(len(r['gen']),bool(r['stopped']));n+=1
    assert n==2*len(w),(f,n,len(w))
assert all(set(v)=={1,2} for v in L.values()) and not set(L)&used
W=[dict({k:v for k,v in pool[g].items() if k!='screen'},len1=v[1][0],len2=v[2][0],ended=v[1][1]+v[2][1],cap=CAP) for g,v in L.items()];R=random.Random(151);nm=lambda x:x['subject'] if x['task']=='zebra' else x['level'];M=lambda x:(x['len1']+x['len2'])/2
for t in('math','zebra'): e=[x['ended'] for x in W if x['task']==t];print(t,len(e),'ended 2/1/0',e.count(2),e.count(1),e.count(0))
for p,(lo,hi) in [('F16',B['F16'])]:
    o=[];q={}
    for t in('math','zebra'): v=sorted((x for x in W if x['task']==t and x['ended']==2 and lo<=M(x)<=hi),key=lambda x:x['group']);R.shuffle(v);q[t]=len(v);o+=v[:100]
    print(p,'qualify',q,'taken',len(o),{k:sum(nm(x)==k for x in o) for k in sorted({nm(x) for x in o})})
    if part: continue
    d=dict(panel=p,band=[lo,hi],rule='mean',short='take',doc=__doc__,qualify=q,items=o);f=P+p+'.json';assert not os.path.exists(f) or json.load(open(f))==d;json.dump(d,open(f,'w'))
