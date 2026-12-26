"""select147.py [--rule both | mean] [--short take | fill] [--partial] (host, light; step 147): F4.json from pool147 and the two runs of ref147 (uncompressed original, stopped at 6,144 new tokens).
FROZEN RULE (default, both): each of the two runs ended by itself with 2,048 to 4,096 new tokens. Draw: Random(147), per kind in the order of the group name, shuffled, the first 100 maths and the first 100 puzzles. Reads lengths and stops only, never right / wrong.
--rule mean: N4's rule (both ended, MEAN length in the band), only if the lead changes the frozen rule before any arm runs; the rule used is written into F4.json. Both counts are always told
If a kind has fewer than 100 nothing is written until the lead says how: --short take = all there are, the other kind stays at 100; --short fill = the other kind fills up to 200 (select140's way). --partial: counts from the shards that are there, nothing written"""
import json,sys,os,random,argparse,statistics as st
P=os.environ.get('P147','/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/panel147/');J=lambda f:[json.loads(l) for l in open(P+f)];LO,HI,CAP=2048,4096,6144
a=argparse.ArgumentParser();a.add_argument('--rule',choices=('both','mean'),default='both');a.add_argument('--short',choices=('take','fill'));a.add_argument('--partial',action='store_true');a=a.parse_args()
pool={x['group']:x for x in J('pool147.jsonl')};S=sorted(f for f in os.listdir(P+'shards') if f.endswith('.jsonl'));have=[f for f in S if os.path.exists(P+f.replace('shard_','ref_'))];print('shards read',len(have),'of',len(S));L={};assert have==S or a.partial,'shards missing (--partial for counts only)'
for f in have:
    want={x['group'] for x in J('shards/'+f)};n=0
    for l in open(P+f.replace('shard_','ref_')): r=json.loads(l);assert r['group'] in want and r['seed']==pool[r['group']][f"seed{r['run']}"] and len(r['gen'])<=CAP;L.setdefault(r['group'],{})[r['run']]=(len(r['gen']),bool(r['stopped']));n+=1
    assert n==2*len(want),f
assert all(set(v)=={1,2} for v in L.values()) and (a.partial or set(L)==set(pool))
rows=[dict({k:v for k,v in pool[g].items() if k!='screen'},len1=v[1][0],len2=v[2][0],ended=v[1][1]+v[2][1],cap=CAP) for g,v in L.items()];M=lambda x:(x['len1']+x['len2'])/2
R=dict(both=lambda x:x['ended']==2 and all(LO<=x[k]<=HI for k in('len1','len2')),mean=lambda x:x['ended']==2 and LO<=M(x)<=HI);nm=lambda x:x['subject'] if x['task']=='zebra' else x['level'];G={}
for x in rows: G.setdefault((x['task'],'all'),[]).append(x);G.setdefault((x['task'],nm(x)),[]).append(x)
print('kind / level or grid      n  ended 2/1/0      both runs in 2,048..4,096 | mean in it | median mean length')
for k,v in sorted(G.items()): e=[x['ended'] for x in v];print('%-20s %5d  %4d/%3d/%3d   %4d | %4d | %6d'%(' / '.join(k),len(v),e.count(2),e.count(1),e.count(0),sum(map(R['both'],v)),sum(map(R['mean'],v)),st.median(M(x) for x in v)))
if a.partial: sys.exit('PARTIAL: counts only')
R0=random.Random(147);Q={}
for t in('math','zebra'): v=sorted((x for x in rows if x['task']==t and R[a.rule](x)),key=lambda x:x['group']);R0.shuffle(v);Q[t]=v
n={t:min(100,len(Q[t])) for t in Q};print('QUALIFY, rule',a.rule,{t:len(Q[t]) for t in Q})
sh=min(n.values())<100
if sh:
    if not a.short: sys.exit(f'SHORT {n}: nothing written; the lead decides --short take | fill (or --rule mean), before any arm runs')
    if a.short=='fill':
        for t,u in(('math','zebra'),('zebra','math')): n[t]=min(len(Q[t]),200-n[u])
o=[x for t in Q for x in Q[t][:n[t]]];d=dict(panel='F4',band=[LO,HI],rule=a.rule,short=a.short if sh else None,doc=__doc__,shards=have,qualify={t:len(Q[t]) for t in Q},items=o);assert len({x['group'] for x in o})==len(o)
if os.path.exists(P+'F4.json'): assert json.load(open(P+'F4.json'))==d,'another F4.json is on file: not overwritten'
json.dump(d,open(P+'F4.json','w'));c=lambda t:{k:sum(nm(x)==k for x in Q[t][:n[t]]) for k in sorted({nm(x) for x in Q[t][:n[t]]})};print('F4.json',len(o),'items; taken',n,c('math'),c('zebra'))
