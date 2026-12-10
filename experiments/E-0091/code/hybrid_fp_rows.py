"""E-0091 hybrid FP arm: official scorers (code/score5.py) on every row of raw10/hybrid/fp.jsonl -> results/hybrid_fp/{per_item.jsonl, outputs.jsonl, hybrid_fp.md}."""
import json, sys, collections, numpy as np
sys.path.insert(0, 'code'); import score5 as S
def loop(g, w=20, k=3):
    t = g[-400:]
    if len(t) < w * k: return False
    return max(collections.Counter(tuple(t[i:i + w]) for i in range(0, len(t) - w + 1)).values()) >= k

def ftype(r, s, it):
    if r['hit_cap']:
        base = 'capped_loop' if loop(r['gen_ids']) else 'capped'
        return base + ('_solved' if s['value'] == 1 else '')
    if not r['text'].strip(): return 'empty'
    if it['task'] == 'html_2k':
        if s['extraction'] == 0: return 'parse_fail'
        if s['value'] == 1: return 'perfect'
        if s['precision'] == 1: return 'missing_rows'
        if s['recall'] == 1: return 'extra_rows'
        return 'wrong_rows'
    if s.get('guarded'): return 'unsafe_solution_text'
    if s['value'] == 1: return 'correct_trace' if s['has_trace'] else 'correct_no_trace'
    if s['extraction'] == 0: return 'no_solution'
    return 'wrong_trace' if s['has_trace'] else 'wrong_no_trace'
class F5: ftype=staticmethod(ftype)
I = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0091/items/r5_hybrid.json'))}
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0091/raw10/hybrid/fp.jsonl')]
assert len(rows) == 100 and len({r['id'] for r in rows}) == 100
T = [json.loads(l) for f in ('0of2', '1of2') for l in open(f'/SSD/actquant_rloop/E-0091/raw10/hybrid/timing_fp_{f}.jsonl')]
out = []; pi = open('results/hybrid_fp/per_item.jsonl', 'w'); po = open('results/hybrid_fp/outputs.jsonl', 'w')
for r in sorted(rows, key=lambda r: (r['cell'], r['order'])):
    it = I[r['id']]; s = S.score(it, r['text']); ft = F5.ftype(r, s, it); m = np.array(r['margins']); ent = np.array(r['ents'])
    pi.write(json.dumps(dict(metric='score', group='hybrid:fp:' + r['cell'], unit=r['id'], value=s['value'], by=dict(cell=r['cell'], phase=r['phase']))) + '\n')
    pi.write(json.dumps(dict(metric='finish', group='hybrid:fp:' + r['cell'], unit=r['id'], value=0.0 if r['hit_cap'] else 1.0, by=dict(cell=r['cell'], phase=r['phase']))) + '\n')
    po.write(json.dumps(dict(arm='fp', model='hybrid', cell=r['cell'], id=r['id'], phase=r['phase'], type=ft, score=s['value'], hit_cap=r['hit_cap'], n_tokens=r['n_tokens'], cap=r['cap'],
        prompt_len=r['prompt_len'], first_margin=r['first_margin'], margin_mean=float(m.mean()), margin_min=float(m.min()), ent_mean=float(ent.mean()), lp_mean=float(np.mean(r['lps'])),
        extras={k: v for k, v in s.items() if k != 'value'}, text_head=r['text'][:300], text_tail=r['text'][-300:])) + '\n')
    out.append(dict(r=r, s=s, ft=ft))
L = ['## Hybrid FP arm (Qwen3.5-4B, BF16 weights + BF16 KV + FP32 GDN state, hyb93b BF16 engine, greedy, non-thinking)\n',
     '| cell | split | n | score (official) | capped / unfinished | mean gen tok | median | max | peak GiB |\n|---|---|---|---|---|---|---|---|---|']
for c in 'AB':
    for sp in ('all', 'pilot', 'main'):
        g = [o for o in out if o['r']['cell'] == c and (sp == 'all' or (o['r']['phase'] == 'rest') == (sp == 'main'))]
        tk = [o['r']['n_tokens'] for o in g]; pk = max(t['peak_gib'] for t in T if t['cell'] == c)
        L.append(f"| {c} | {sp} | {len(g)} | {np.mean([o['s']['value'] for o in g]):.3f} | {np.mean([o['r']['hit_cap'] for o in g]):.3f} | {np.mean(tk):.0f} | {np.median(tk):.0f} | {max(tk)} | {pk if sp=='all' else ''} |")
L += ['\n## Failure types per cell\n', '| cell | type | n | mean score | mean gen tok |\n|---|---|---|---|---|']
for c in 'AB':
    d = collections.defaultdict(list)
    for o in out:
        if o['r']['cell'] == c: d[o['ft']].append(o)
    for k, v in sorted(d.items()): L.append(f"| {c} | {k} | {len(v)} | {np.mean([o['s']['value'] for o in v]):.3f} | {np.mean([o['r']['n_tokens'] for o in v]):.0f} |")
L += ['\n## Cell A by prompt length bin and by website (score)\n', '| bin | n | score |\n|---|---|---|']
for lo, hi in ((16000, 18000), (18000, 20000), (20000, 22000), (22000, 24000)):
    g = [o for o in out if o['r']['cell'] == 'A' and lo <= o['r']['prompt_len'] < hi]
    if g: L.append(f"| {lo}-{hi} | {len(g)} | {np.mean([o['s']['value'] for o in g]):.3f} |")
L += ['\n## Cell B by generated-token bin (score, capped)\n', '| gen tok bin | n | score | capped |\n|---|---|---|---|']
for lo, hi in ((0, 1024), (1024, 4096), (4096, 9216), (9216, 10**9)):
    g = [o for o in out if o['r']['cell'] == 'B' and lo <= o['r']['n_tokens'] < hi]
    if g: L.append(f"| {lo}-{hi} | {len(g)} | {np.mean([o['s']['value'] for o in g]):.3f} | {np.mean([o['r']['hit_cap'] for o in g]):.2f} |")
L += ['\n## Examples (largest / smallest score per cell; first_margin, mean margin, mean entropy)\n']
for c in 'AB':
    g = sorted([o for o in out if o['r']['cell'] == c], key=lambda o: o['s']['value'])
    for tag, o in (('loss', g[0]), ('win', g[-1])):
        r = o['r']; m = np.mean(r['margins'])
        L.append(f"- {c} {tag} {r['id']}: score {o['s']['value']:.3f}, type {o['ft']}, gen {r['n_tokens']}/{r['cap']}, first_margin {r['first_margin']}, mean margin {m:.2f}, mean ent {np.mean(r['ents']):.3f}; head: `{r['text'][:160]!r}` tail: `{r['text'][-120:]!r}`")
open('results/hybrid_fp/hybrid_fp.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
