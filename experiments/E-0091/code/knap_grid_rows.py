"""E-0091 exec_9: dense knap5.155 / grid5.155 rows next to uniform. Reads results/dense_knap_grid/{per_unit,outputs}.jsonl (finalize5 on raw6 uniform + raw9 knap/grid),
raw9/dense/timing.jsonl, raw6/dense/timing.jsonl -> results/dense_knap_grid/knap_grid_rows.md"""
import json, collections, numpy as np
D='results/dense_knap_grid'; R6='/SSD/actquant_rloop/E-0091/raw6/dense'; R9='/SSD/actquant_rloop/E-0091/raw9/dense'
ARMS=['fp16','w4kv4','w4kv2','knap5.155','grid5.155']; UNI=['w4kv4','w4kv2']
raw={}
for a in ARMS:
    for l in open(f'{(R6 if a in ["fp16"]+UNI else R9)}/{a}.jsonl'):
        r=json.loads(l); raw[(a,r['id'])]=r
pu={}; O={}
for l in open(f'{D}/per_unit.jsonl'):
    r=json.loads(l); pu.setdefault((r['group'].split(':')[1],r['unit']),{})[r['metric']]=r['value']
for l in open(f'{D}/outputs.jsonl'):
    r=json.loads(l); O[(r['arm'],r['id'])]=r
tim=[json.loads(l) for l in open(f'{R9}/timing.jsonl')]
cells={'A':'html_to_tsv 2k (A)','B':'countdown 8k (B)'}
BINS=[(0,1024),(1024,2048),(2048,4096),(4096,8192),(8192,10**9)]
bn=lambda n: next(f'{lo}-{hi if hi<10**9 else "inf"}' for lo,hi in BINS if lo<=n<hi)
out=['## Dense table with knap5.155 / grid5.155 (Qwen3-8B, greedy; knap/grid: engine93sp3, uniform: engine93 fp16 / engine93s packed)\n',
'| cell | arm | split | n | score | cap/unfinished | mean gen tok | median tok | peak GiB (max_memory_allocated) | KV B/token measured | KV B/token kvlayout | weight+KV memory_bytes |','|---|---|---|---|---|---|---|---|---|---|---|---|']
def ids(a,c,s): return sorted(i for (aa,i),r in raw.items() if aa==a and r['cell']==c and (s=='all' or (r['phase']=='rest')==(s=='main')))
for c in 'AB':
    for a in ARMS:
        for s in ('all','main','pilot'):
            I=ids(a,c,s); sc=[pu[(a,i)]['score'] for i in I]; tk=[raw[(a,i)]['n_tokens'] for i in I]; fin=[pu[(a,i)]['finish'] for i in I]
            extra=''
            if s=='all':
                if a in('knap5.155','grid5.155'):
                    t=[x for x in tim if x['arm']==a and x['cell']==c][0]
                    extra=f"{t['peak_gib']:.1f} | {t['kv_bytes_per_token_measured']:.0f} | {t['kv_bytes_per_token_kvlayout']:.0f} | {t['memory_bytes']:.4g}"
                else:
                    t=[x for l in open(f'{R6}/timing.jsonl') for x in [json.loads(l)] if x['arm']==a and x['cell']==c]
                    extra=' / '.join(f"{x['sel']}:{x['peak_gib']:.1f}" for x in t)+' | n/a (not recorded) | n/a | n/a'
            else: extra=' | | | '
            out.append(f"| {cells[c]} | {a} | {s} | {len(I)} | {np.mean(sc):.3f} | {1-np.mean(fin):.3f} | {np.mean(tk):.0f} | {np.median(tk):.0f} | {extra} |")
# paired
rng=np.random.default_rng(91092)
def boot(d,cl,B=4000):
    d=np.asarray(d,float); cl=np.asarray(cl); u=sorted(set(cl)); ix=[np.where(cl==x)[0] for x in u]
    bs=[d[np.concatenate([ix[p] for p in rng.integers(0,len(u),len(u))])].mean() for _ in range(B)]
    return d.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5)
out.append('\n## Paired differences (main split; 95% bootstrap, cell A clustered by website, cell B by item). Positive = first arm higher\n')
out.append('| cell | contrast | n | clusters | mean diff score | 95% | diff finish rate | 95% |\n|---|---|---|---|---|---|---|---|')
for c in 'AB':
    I=ids('fp16',c,'main'); cl=[O[('fp16',i)]['website'] if c=='A' else i for i in I]
    cons=[(f'fp16 - {a}','fp16',a) for a in ARMS[1:]]+[(f'{a} - {u}',a,u) for a in ('knap5.155','grid5.155') for u in UNI]+[('knap5.155 - grid5.155','knap5.155','grid5.155')]
    for lab,x,y in cons:
        d=[pu[(x,i)]['score']-pu[(y,i)]['score'] for i in I]; f=[pu[(x,i)]['finish']-pu[(y,i)]['finish'] for i in I]
        m,lo,hi=boot(d,cl); fm,flo,fhi=boot(f,cl)
        out.append(f"| {cells[c]} | {lab} | {len(I)} | {len(set(cl))} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {fm:+.3f} | [{flo:+.3f}, {fhi:+.3f}] |")
out.append('\nOrdering (main, by score): '+'; '.join(f"cell {c}: "+' > '.join(f"{a} {np.mean([pu[(a,i)]['score'] for i in ids(a,c,'main')]):.3f}" for a in sorted(ARMS,key=lambda a:-np.mean([pu[(a,i)]['score'] for i in ids(a,c,'main')]))) for c in 'AB')+'\n')
out.append('## Failure split by cell, arm and output-length bin (all items, pilot + main). types = finalize5 failure types\n')
for c in 'AB':
    out.append(f'### {cells[c]}\n\n| arm | length bin (gen tok) | n | mean score | capped | failure types |\n|---|---|---|---|---|---|')
    for a in ARMS:
        g=collections.defaultdict(list)
        for i in ids(a,c,'all'): g[bn(raw[(a,i)]['n_tokens'])].append(i)
        for lo,hi in BINS:
            b=f'{lo}-{hi if hi<10**9 else "inf"}'
            if b in g: out.append(f"| {a} | {b} | {len(g[b])} | {np.mean([pu[(a,i)]['score'] for i in g[b]]):.3f} | {sum(raw[(a,i)]['hit_cap'] for i in g[b])} | {dict(collections.Counter(O[(a,i)]['type'] for i in g[b]))} |")
    out.append('')
out.append('### Failure-type totals per cell and arm (all items)\n\n| cell | arm | types | n_nan_logit rows |\n|---|---|---|---|')
for c in 'AB':
    for a in ARMS:
        I=ids(a,c,'all'); out.append(f"| {c} | {a} | {dict(collections.Counter(O[(a,i)]['type'] for i in I))} | {sum(O[(a,i)]['n_nan_lp']>0 for i in I)} |")
out.append('\n## Examples where arms disagree: 3 per arm (knap5.155, grid5.155), vs fp16 (all items; 2 largest FP-minus-arm losses, 1 largest arm-better win; per cell shown for the cell with most disagreement)\n')
def ex(a,lab,i):
    f=O[('fp16',i)]; r=O[(a,i)]
    return (f"- **{a} {lab}** cell {r['cell']} `{i}`: fp16 {f['score']['value']:.3f} ({f['type']}, {f['n_tokens']} tok, first margin {f['first_margin']}) vs {a} {r['score']['value']:.3f} ({r['type']}, {r['n_tokens']} tok, first margin {r['first_margin']}, mean margin {r['margin_mean']:.2f}, margin<1 tokens {r['n_margin_lt1']})\n"
            f"  - fp16 tail: `{f['text'][-160:]!r}`\n  - {a} tail: `{r['text'][-160:]!r}`")
for a in ('knap5.155','grid5.155'):
    for c in 'AB':
        I=ids(a,c,'all'); d=sorted(((O[('fp16',i)]['score']['value']-O[(a,i)]['score']['value'],i) for i in I),reverse=True)
        out.append(ex(a,'loss',d[0][1]))
        if c=='B': out.append(ex(a,'loss',d[1][1]))
        if c=='A': out.append(ex(a,'best arm-vs-fp16 (win or smallest loss)',d[-1][1]))
open(f'{D}/knap_grid_rows.md','w').write('\n'.join(out)+'\n')
