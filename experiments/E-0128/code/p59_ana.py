import json,glob,numpy as np,collections
rng=np.random.default_rng(0)
R={}
for arm in ['FP','G']:
    rows=[]
    for f in sorted(glob.glob(f'pu_{arm}[0-9].jsonl')):
        rows+=[json.loads(l) for l in open(f)]
    R[arm]=rows
    print(arm,len(rows),collections.Counter(r['id'].split('|')[0] for r in rows))
paper={('FP','aime26'):86.67,('FP','hmmt26'):63.64,('G','aime26'):74.00,('G','hmmt26'):57.58}
plen={('FP','aime26'):39.79,('FP','hmmt26'):53.10,('G','aime26'):54.13,('G','hmmt26'):67.48}
out={}
for arm in R:
  for t in ['aime26','hmmt26']:
    rs=[r for r in R[arm] if r['id'].startswith(t)]
    items=collections.defaultdict(list)
    for r in rs: items[r['id']].append(r)
    ids=sorted(items)
    M=np.array([np.mean([x['value'] for x in items[i]]) for i in ids])
    acc=M.mean()*100
    # item-cluster bootstrap + resample samples within item
    bs=[]
    for _ in range(5000):
        s=rng.integers(0,len(ids),len(ids)); v=[]
        for j in s:
            vals=np.array([x['value'] for x in items[ids[j]]]); v.append(rng.choice(vals,len(vals)).mean())
        bs.append(np.mean(v)*100)
    lo,hi=np.percentile(bs,[2.5,97.5])
    ng=np.array([x['n_gen'] for x in rs]); cap=np.mean([x['hit_cap'] for x in rs])*100
    nocap=np.mean([x['value'] for x in rs if not x['hit_cap']])*100
    p=paper[(arm,t)]
    print(f"{arm} {t}: items={len(ids)} n={len(rs)} acc={acc:.2f} CI[{lo:.1f},{hi:.1f}] paper={p} {'IN' if lo<=p<=hi else 'OUT'} len={ng.mean()/1000:.2f}K (paper {plen[(arm,t)]}K) cap={cap:.2f}% acc|nocap={nocap:.1f} n0items={int((M==0).sum())} n1={int((M==1).sum())}")
tm=collections.defaultdict(lambda:[0,0])
for arm in ['FP','G']:
    for f in glob.glob(f'timing_{arm}[0-9].jsonl'):
        d=json.loads(open(f).readline()); tm[arm][0]+=d['sec']; tm[arm][1]+=d['gen_tokens']; print(f,d['n'],round(d['sec']/3600,2),'h',d['gen_tokens'],round(d['gen_tokens']/d['sec']),'tok/s','preempt',d.get('stats',{}).get('preempt'))
for a,(s,t) in tm.items(): print(a,'GPU-h',round(s/3600,2),'tokens',t)
for arm in R:
    rs=R[arm]; print(arm,'overall cap-hit',np.mean([x['hit_cap'] for x in rs])*100,'overall acc',np.mean([x['value'] for x in rs])*100,'preempted rows',sum(1 for x in rs if x.get('preempted')))
# paired G-FP per task
for t in ['aime26','hmmt26']:
    ids=sorted({r['id'] for r in R['G'] if r['id'].startswith(t)})
    m={a:{i:np.mean([x['value'] for x in R[a] if x['id']==i]) for i in ids} for a in R}
    d=np.array([m['G'][i]-m['FP'][i] for i in ids])
    bs=[rng.choice(d,len(d)).mean()*100 for _ in range(5000)]
    print(t,'G-FP',round(d.mean()*100,2),np.percentile(bs,[2.5,97.5]).round(1),'paper',{'aime26':74-86.67,'hmmt26':57.58-63.64}[t])
