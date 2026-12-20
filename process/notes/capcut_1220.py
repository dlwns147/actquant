import json,glob,gzip,os,itertools,collections,sys
import numpy as np
root='/login2-data/leesangjun/SJ/actquant/rloop/experiments'
files=[f for f in glob.glob(root+'/E-01[5-7]*/**/*.jsonl*',recursive=True) if os.path.basename(f).startswith(('pu_','quad_','sr_','rows'))]
groups=collections.defaultdict(lambda: collections.defaultdict(dict))  # (dir,task)->arm->id->(v,n)
for f in files:
    op=gzip.open if f.endswith('.gz') else open
    try:
        for l in op(f,'rt'):
            try:r=json.loads(l)
            except: continue
            if 'n_gen' not in r or 'value' not in r: continue
            arm=r.get('arm') or os.path.basename(f)
            key=(os.path.dirname(f).replace(root+'/',''),r.get('task'))
            groups[key][arm][(r.get('id'),r.get('seed'))]=(float(r['value'] or 0),int(r['n_gen']),bool(r.get('hit_cap')))
    except Exception as e: print('skip',f,e,file=sys.stderr)
caps=[2048,4096,8192,16384]
pairs={c:[] for c in caps}; cost={c:[] for c in caps}
for key,arms in groups.items():
    arms={a:d for a,d in arms.items() if len(d)>=50}
    if len(arms)<2: continue
    common=set.intersection(*[set(d) for d in arms.values()])
    if len(common)<50: continue
    acc={}
    for a,d in arms.items():
        acc[a]={c:np.mean([d[i][0]*(d[i][1]<=c and not (d[i][2] and c<16384 and d[i][1]>c)) for i in common]) for c in caps}
        tot=sum(d[i][1] for i in common)
        for c in caps: cost[c].append(sum(min(d[i][1],c) for i in common)/tot)
    print(key,len(common),{a[:18]:[round(acc[a][c]*100,1) for c in caps] for a in arms})
    for a,b in itertools.combinations(arms,2):
        full=acc[a][16384]-acc[b][16384]
        for c in caps: pairs[c].append((acc[a][c]-acc[b][c],full))
print()
for c in caps:
    p=np.array(pairs[c]); big=np.abs(p[:,1])>0.03
    agree=np.mean(np.sign(p[big,0])==np.sign(p[big,1]))
    print(f'cap {c}: pairs {len(p)} (|diff16k|>3pp: {big.sum()}) sign agree {agree:.2f}  corr {np.corrcoef(p[:,0],p[:,1])[0,1]:.3f}  token cost vs 16k {np.mean(cost[c]):.2f}')
