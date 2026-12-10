"""E-0091 hybrid W4 arms (kv2p, kv3, kv4): official scorers on raw11/hybrid/<arm>.jsonl -> results/hybrid_q/{per_item.jsonl, outputs.jsonl, hybrid_q.md}; paired FP minus arm from raw10/hybrid/fp.jsonl.
Usage: python code/hybrid_q_rows.py [--partial]  (partial: score whatever rows exist, for a check)"""
import json, sys, os, collections, numpy as np
sys.path.insert(0, 'code'); import score5 as S
exec(open('code/hybrid_fp_rows.py').read().split('class F5')[0].split('import score5 as S')[1])   # loop() and ftype() as in the FP rows script
R = '/SSD/actquant_rloop/E-0091'; part = '--partial' in sys.argv; os.makedirs('results/hybrid_q', exist_ok=True)
I = {x['id']: x for x in json.load(open(f'{R}/items/r5_hybrid.json'))}
fp = {r['id']: S.score(I[r['id']], r['text'])['value'] for r in map(json.loads, open(f'{R}/raw10/hybrid/fp.jsonl'))}
pi = open('results/hybrid_q/per_item.jsonl', 'w'); po = open('results/hybrid_q/outputs.jsonl', 'w'); L = ['## Hybrid W4 arms (Qwen3.5-4B, packed W4 awqclipstd + packed KIVI/Hadamard KV, FP32 GDN state, greedy, non-thinking)\n']
res = {}
for arm in ('kv2p', 'kv3', 'kv4'):
    fn = f'{R}/raw11/hybrid/{arm}.jsonl'
    if not os.path.exists(fn): L.append(f'- {arm}: no rows'); continue
    rows = {}
    for r in map(json.loads, open(fn)): rows[r['id']] = r
    rows = sorted(rows.values(), key=lambda r: (r['cell'], r['order'])); exp = sum(1 for x in I.values() if x['order'] < 8 + json.load(open('results/plan6.json'))['n_rest']['hybrid'][x['cell']])
    if len(rows) != exp and not part: raise SystemExit(f'{arm}: {len(rows)} rows, expected {exp}')
    res[arm] = []
    for r in rows:
        it = I[r['id']]; s = S.score(it, r['text']); ft = ftype(r, s, it); m = np.array(r['margins']); ent = np.array(r['ents'])
        by = dict(cell=r['cell'], phase=r['phase'])
        for k, v in (('score', s['value']), ('finish', 0.0 if r['hit_cap'] else 1.0)): pi.write(json.dumps(dict(metric=k, group=f'hybrid:{arm}:{r["cell"]}', unit=r['id'], value=v, by=by)) + '\n')
        po.write(json.dumps(dict(arm=arm, model='hybrid', cell=r['cell'], id=r['id'], phase=r['phase'], type=ft, score=s['value'], fp_score=fp.get(r['id']), hit_cap=r['hit_cap'], n_tokens=r['n_tokens'], cap=r['cap'],
            prompt_len=r['prompt_len'], first_margin=r['first_margin'], margin_mean=float(m.mean()), margin_min=float(m.min()), ent_mean=float(ent.mean()), lp_mean=float(np.mean(r['lps'])),
            extras={k: v for k, v in s.items() if k != 'value'}, text_head=r['text'][:300], text_tail=r['text'][-300:])) + '\n')
        res[arm].append(dict(r=r, s=s, ft=ft))
L += ['| arm | cell | n | score | FP score (same ids) | FP - arm (mean, SE) | arm worse / equal / better | capped | mean gen tok | max |\n|---|---|---|---|---|---|---|---|---|---|']
for arm, out in res.items():
    for c in 'AB':
        g = [o for o in out if o['r']['cell'] == c]
        if not g: continue
        d = np.array([fp[o['r']['id']] - o['s']['value'] for o in g]); tk = [o['r']['n_tokens'] for o in g]
        L.append(f"| {arm} | {c} | {len(g)} | {np.mean([o['s']['value'] for o in g]):.3f} | {np.mean([fp[o['r']['id']] for o in g]):.3f} | {d.mean():+.3f} ± {d.std(ddof=1) / len(d) ** .5:.3f} | {(d>0).sum()} / {(d==0).sum()} / {(d<0).sum()} | {np.mean([o['r']['hit_cap'] for o in g]):.3f} | {np.mean(tk):.0f} | {max(tk)} |")
L += ['\n## Failure types per arm and cell\n', '| arm | cell | type | n | mean score | mean gen tok |\n|---|---|---|---|---|---|']
for arm, out in res.items():
    for c in 'AB':
        d = collections.defaultdict(list)
        for o in out:
            if o['r']['cell'] == c: d[o['ft']].append(o)
        for k, v in sorted(d.items()): L.append(f"| {arm} | {c} | {k} | {len(v)} | {np.mean([o['s']['value'] for o in v]):.3f} | {np.mean([o['r']['n_tokens'] for o in v]):.0f} |")
L += ['\n## Signals per arm and cell (mean over items of per-token mean margin / entropy; first-token margin)\n', '| arm | cell | margin | entropy | first margin |\n|---|---|---|---|---|']
for arm, out in res.items():
    for c in 'AB':
        g = [o['r'] for o in out if o['r']['cell'] == c]
        if g: L.append(f"| {arm} | {c} | {np.mean([np.mean(r['margins']) for r in g]):.2f} | {np.mean([np.mean(r['ents']) for r in g]):.3f} | {np.mean([r['first_margin'] for r in g]):.2f} |")
L += ['\n## Examples (lowest / highest score per arm and cell)\n']
for arm, out in res.items():
    for c in 'AB':
        g = sorted([o for o in out if o['r']['cell'] == c], key=lambda o: o['s']['value'])
        if not g: continue
        for tag, o in (('loss', g[0]), ('win', g[-1])):
            r = o['r']; L.append(f"- {arm} {c} {tag} {r['id']}: score {o['s']['value']:.3f} (FP {fp[r['id']]:.3f}), type {o['ft']}, gen {r['n_tokens']}/{r['cap']}, first_margin {r['first_margin']}, mean margin {np.mean(r['margins']):.2f}, mean ent {np.mean(r['ents']):.3f}; head: `{r['text'][:160]!r}` tail: `{r['text'][-120:]!r}`")
open('results/hybrid_q/hybrid_q.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)[:3500])
