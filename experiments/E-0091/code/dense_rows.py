"""E-0091 dense uniform rows (call exec_6): reads results/dense_rows/{per_unit,outputs}.jsonl (finalize5 on raw6) + raw6/dense/timing.jsonl -> results/dense_rows/dense_rows.md"""
import json, collections, numpy as np
R='/SSD/actquant_rloop/E-0091/raw6/dense'; D='results/dense_rows'
ARMS=['fp16','w4kv4','w4kv2']; out=[]
raw={}
for a in ARMS:
    for l in open(f'{R}/{a}.jsonl'):
        r=json.loads(l); raw[(a,r['id'])]=r
pu={}
for l in open(f'{D}/per_unit.jsonl'):
    r=json.loads(l); pu.setdefault((r['group'].split(':')[1],r['unit']),{})[r['metric']]=r['value']
print(list(pu.items())[0])
tim=[json.loads(l) for l in open(f'{R}/timing.jsonl')]
peak=collections.defaultdict(float)
for t in tim: peak[(t['arm'],t['cell'])]=max(peak[(t['arm'],t['cell'])],t['peak_gib'])
cells={'A':'html_to_tsv 2k (input 16-24K, gold ~2K)','B':'countdown 8k (input ~6.5K, gold ~8K; cap 9216)'}
BINS=[(0,1024),(1024,2048),(2048,4096),(4096,8192),(8192,10**9)]
def bn(n):
    for lo,hi in BINS:
        if lo<=n<hi: return f'{lo}-{hi if hi<10**9 else "inf"}'
def row(a,cell,split):
    ids=[i for (aa,i),r in raw.items() if aa==a and r['cell']==cell and (split=='all' or (r['phase']=='rest')==(split=='main'))]
    rs=[raw[(a,i)] for i in ids]; sc=[pu[(a,i)]['score'] for i in ids]; fin=[pu[(a,i)]['finish'] for i in ids]; tk=[r['n_tokens'] for r in rs]
    return len(ids),np.mean(sc),1-np.mean(fin),np.mean(tk),np.median(tk)
out.append('## Dense uniform rows (Qwen3-8B, engine93 fp16 / engine93s packed, greedy, non-thinking)\n')
out.append('| benchmark | arm | split | n | accuracy (official score) | cap / unfinished rate | mean gen tokens | median | peak mem GiB (max_memory_allocated, timing.jsonl) |\n|---|---|---|---|---|---|---|---|---|')
for c in 'AB':
    for a in ARMS:
        for s in ('all','main','pilot'):
            n,sc,cap,mt,md=row(a,c,s)
            pk=' / '.join(f"{t['sel']}:{t['peak_gib']:.1f}" for t in tim if t['arm']==a and t['cell']==c)
            out.append(f'| {cells[c]} | {a} | {s} | {n} | {sc:.3f} | {cap:.3f} | {mt:.0f} | {md:.0f} | {pk if s=="all" else ""} |')
out.append('\nPending (not run; wait for engines / picks): dense knap5.155, grid5.155; all hybrid arms.\n')
out.append('## Failure split by task (cell) and output-length bin (all items, pilot + main)\n')
# failure type from outputs.jsonl
ft={}
for l in open(f'{D}/outputs.jsonl'):
    r=json.loads(l)
    ft[(r['arm'],r['id'])]=r['type']
print(list(json.loads(open(f'{D}/outputs.jsonl').readline()).keys()))
for c in 'AB':
    out.append(f'### {cells[c]}\n\n| arm | length bin (gen tokens) | n | mean score | capped | failure types |\n|---|---|---|---|---|---|')
    for a in ARMS:
        g=collections.defaultdict(list)
        for (aa,i),r in raw.items():
            if aa==a and r['cell']==c: g[bn(r['n_tokens'])].append(i)
        for b in [f'{lo}-{hi if hi<10**9 else "inf"}' for lo,hi in BINS]:
            ids=g.get(b,[])
            if not ids: continue
            out.append(f"| {a} | {b} | {len(ids)} | {np.mean([pu[(a,i)]['score'] for i in ids]):.3f} | {sum(raw[(a,i)]['hit_cap'] for i in ids)} | {dict(collections.Counter(ft.get((a,i)) for i in ids))} |")
    out.append('')
out.append('## Per-task (html source page / countdown) is one task per cell; per-item score by arm (main+pilot) where arms disagree: 3 examples per arm\n')
rng=np.random.default_rng(0)
for a in ['w4kv4','w4kv2']:
    for c in 'AB':
        ids=sorted(i for (aa,i),r in raw.items() if aa==a and r['cell']==c)
        d=[(pu[('fp16',i)]['score']-pu[(a,i)]['score'],i) for i in ids]
        loss=sorted(d,reverse=True)[:2]; win=sorted(d)[:1]
        for lab,lst in (('loss',loss),('win/arm better',win)):
            for dd,i in lst:
                f=raw[('fp16',i)]; r=raw[(a,i)]
                out.append(f"- **{a} cell {c} {lab}** `{i}` fp16 {pu[('fp16',i)]['score']:.3f} ({ft.get(('fp16',i))}, {f['n_tokens']} tok, first margin {f['first_margin']}) vs {a} {pu[(a,i)]['score']:.3f} ({ft.get((a,i))}, {r['n_tokens']} tok, first margin {r['first_margin']})\n  - fp16 tail: `{f['text'][-160:]!r}`\n  - {a} tail: `{r['text'][-160:]!r}`")
open(f'{D}/dense_rows.md','w').write('\n'.join(out)+'\n')
