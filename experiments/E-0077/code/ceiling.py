import json, random, collections
R='/SSD/actquant_rloop/work/rloop/experiments/E-0068/results/raw/gsm/%s_think_sample.jsonl'
D={}
for a in ['a0','a1','a2','a3','a4','a5','a6']:
    try: D[a]={r['idx']:r for r in map(json.loads,open(R%a))}
    except FileNotFoundError: pass
TS=[4000,6000,8000,10000,12000]
def boot(d,n=2000):
    rnd=random.Random(0); m=len(d); s=sorted(sum(d[rnd.randrange(m)] for _ in range(m))/m for _ in range(n))
    return s[int(.025*n)],s[int(.975*n)-1]
out=[]; res={}
def row(name,items,A,B=None):
    n=len(items)
    if n==0: return f"| {name} | 0 |"
    aa=[int(D[A][i]['correct']) for i in items]
    s=f"| {name} | {n} | {sum(aa)/n:.3f} |"
    if B:
        bb=[int(D[B][i]['correct']) for i in items]; d=[x-y for x,y in zip(aa,bb)]
        lo,hi=boot(d); s+=f" {sum(bb)/n:.3f} | {sum(d)/n:+.3f} [{lo:+.3f},{hi:+.3f}] |"
        f=[D[B][i] for i in items if not D[B][i]['correct']]
        c=collections.Counter('cap' if r['hit_cap'] else ('loop' if r['loop'] else 'wrong number') for r in f)
        s+=f" {dict(c)} |"
        res[name]=dict(n=n,acc_a=sum(aa)/n,acc_b=sum(bb)/n,ceil=sum(d)/n,ci=[lo,hi],b_fail=dict(c))
    return s
ids=sorted(set(D['a2'])&set(D['a3']))
out.append(f"n items paired a2/a3: {len(ids)}\n\n## Jointly unfinished at T_s (n_tokens > T_s in a2 AND a3), acc at 16K\n| T_s | eligible | acc a2 | acc a3 | ceiling a2-a3 [95% CI] | a3 failures (cap/loop counted first, else wrong number) | \n|---|---|---|---|---|---|")
for T in TS:
    el=[i for i in ids if D['a2'][i]['n_tokens']>T and D['a3'][i]['n_tokens']>T]
    out.append(row(f"T={T}",el,'a2','a3')+f" rate {len(el)/len(ids):.3f}; proj/450 {450*len(el)/len(ids):.0f}")
out.append("\n## Each arm alone: unfinished at T_s in that arm, acc at 16K, rate\n| arm | T_s | eligible | acc | eligible rate |\n|---|---|---|---|---|")
for a in D:
    for T in TS:
        el=[i for i in D[a] if D[a][i]['n_tokens']>T]
        acc=sum(D[a][i]['correct'] for i in el)/max(1,len(el))
        out.append(f"| {a} | {T} | {len(el)} | {acc:.3f} | {len(el)/len(D[a]):.3f} |")
out.append("\n## Overall per arm (all items)\n| arm | n | acc | cap rate | loop rate | closed | tokens mean |\n|---|---|---|---|---|---|---|")
for a in D:
    v=list(D[a].values()); n=len(v)
    out.append(f"| {a} | {n} | {sum(r['correct'] for r in v)/n:.3f} | {sum(r['hit_cap'] for r in v)/n:.3f} | {sum(r['loop'] for r in v)/n:.3f} | {sum(r['think_closed'] for r in v)/n:.3f} | {sum(r['n_tokens'] for r in v)/n:.0f} |")
out.append("\n## Same with a0/a4 as context pairs (ceiling a_x - a3 on jointly unfinished)\n| pair | eligible | acc x | acc a3 | diff | a3 fail |\n|---|---|---|---|---|---|")
for x in ['a0','a4']:
    if x in D:
        for T in (6000,8000,10000):
            el=[i for i in ids if i in D[x] and D[x][i]['n_tokens']>T and D['a3'][i]['n_tokens']>T]
            out.append(row(f"{x}-a3 T={T}",el,x,'a3'))
open('/SSD/actquant_rloop/work/rloop/experiments/E-0077/results/tables.md','w').write("\n".join(out))
json.dump(res,open('/SSD/actquant_rloop/work/rloop/experiments/E-0077/results/metrics.json','w'),indent=1)
