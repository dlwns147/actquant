"""select140.py [--partial] (host, light; step 140): N8 = both runs of the original ended and mean whole length in 6,144..10,240; N16 = both ended, mean in 12,288..20,480. New items and the reopened items: the two runs of ref140 (cap 24,576). Other items on file (634 + 410): their two runs at cap 16,384.
Draw, Random(140): up to 100 maths and 100 puzzles a panel, new items first, items on file (src = 'on file') only where new ones are short; if one kind stays short the other fills up to 200. Never reads or prints right / wrong. N4 (coordinator 12-27): items ON FILE only, both runs ended, mean 2,048..4,096, 200 at random, same seed, 100 maths or all there are, the rest puzzles. --partial: only the shards that are there, written as N8_partial.json, N16_partial.json"""
import json,sys,os,random,statistics as st
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/panel140/';J=lambda f:[json.loads(l) for l in open(P+f)];B=dict(N8=(6144,10240),N16=(12288,20480),N4=(2048,4096));CAP=24576
S=sorted(f for f in os.listdir(P+'shards') if f.endswith('.jsonl'));have=[f for f in S if os.path.exists(P+f.replace('shard_','ref_'))];print('shards read',len(have),'of',len(S));assert have==S or '--partial' in sys.argv,'shards missing (--partial to go on)'
pool={x['group']:x for x in J('pool140.jsonl')};L={}
for f in have:
    want={x['group'] for x in J('shards/'+f)};n=0
    for r in J(f.replace('shard_','ref_')): assert r['group'] in want and r['seed']==pool[r['group']][f"seed{r['run']}"];L.setdefault(r['group'],{})[r['run']]=(len(r['gen']),bool(r['stopped']));n+=1
    assert n==2*len(want),f
rows=[dict(pool[g],len1=v[1][0],len2=v[2][0],ended=v[1][1]+v[2][1],cap=CAP) for g,v in L.items()];OF=J('onfile140.jsonl');rows+=[x for x in OF if x['group'] not in pool]
q=lambda v:'%6d %6d %6d %6d %6d'%tuple(sorted(v)[min(len(v)-1,int(p*len(v)))] for p in(0,.25,.5,.75,1)) if v else '-'
print('\nref140, mean length of the two runs (a run at the cap counts 24,576)\nsource / kind / level or grid        n  ended 2/1/0   N8 N16   min    q25    med    q75    max')
G={}
for x in rows:
    if x['group'] in pool: G.setdefault((x['src'],x['task'],'all'),[]).append(x);G.setdefault((x['src'],x['task'],x['subject'] if x['task']=='zebra' else x['level']),[]).append(x)
M=lambda x:(x['len1']+x['len2'])/2;In=lambda x,b:x['ended']==2 and B[b][0]<=M(x)<=B[b][1]
for k,v in sorted(G.items()): e=[x['ended'] for x in v];print('%-32s %4d  %4d/%3d/%3d  %3d %3d %s'%(' / '.join(k),len(v),e.count(2),e.count(1),e.count(0),sum(In(x,'N8') for x in v),sum(In(x,'N16') for x in v),q([M(x) for x in v])))
key=lambda x:x['group']
for b in B:
    R=random.Random(140)
    Q={}
    for t in('math','zebra'):
        a=[];
        for s in(('on file',) if b=='N4' else ('new','on file')): v=sorted((x for x in (OF if b=='N4' else rows) if x['task']==t and x['src']==s and In(x,b)),key=key);R.shuffle(v);a+=v
        Q[t]=a
    n={t:min(100,len(Q[t])) for t in Q}
    for t,u in(('math','zebra'),('zebra','math')): n[t]=min(len(Q[t]),200-n[u])
    o=[x for t in Q for x in Q[t][:n[t]]];assert len({x['group'] for x in o})==len(o)<=200;json.dump(dict(panel=b,band=B[b],rule=__doc__,shards=have,items=o),open(P+b+('_partial' if have!=S and b!='N4' else '')+'.json','w'))
    print(f'\n{b} mean length {B[b]}: '+'; '.join(f"{t}: qualify new {sum(x['src']=='new' for x in Q[t])}, on file {sum(x['src']!='new' for x in Q[t])}; taken {n[t]} (on file {sum(x['src']!='new' for x in Q[t][:n[t]])})" for t in Q))
    for t in Q: v=Q[t][:n[t]];print('  ',t,'min q25 med q75 max',q([M(x) for x in v]),'| |run 1 - run 2| / mean, median',round(st.median(abs(x['len1']-x['len2'])/M(x) for x in v),2) if v else '-','| levels / grids',{k:sum((x['subject'] if t=='zebra' else x['level'])==k for x in v) for k in sorted({x['subject'] if t=='zebra' else x['level'] for x in v})})
