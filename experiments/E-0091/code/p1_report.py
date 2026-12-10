import json, numpy as np
D = json.load(open('results/probes/p1_raw.json')); K = ['8', '64', 'all']
S = [json.loads(l) for l in open('results/smoke/outputs.jsonl')]
hy = [r for r in S if r['model'].lower().startswith('qwen3.5') or r['arm'] in ('fp', 'kv4', 'kv2')]
hh = [r for r in hy if r['task'].startswith('html') and r['arm'] == 'fp']
# timing: dense single-sequence decode 11-18 tok/s (log '[e85] step ... tok/s', co-located, E-0090 slowed +39-81%); hybrid fp html_0.5k B=2: 41 s for n_tokens below
RATE = {'dense': (11., 18.), 'hybrid': None}
htok = [r['n_tokens'] for r in hh]; hrate = max(htok) / 41. if htok else None
lines = ['# E-0091 probe p1 (tokenizer only, no GPU)', '', 'Code: code/p1.py (tokenize), code/p1_report.py (this table); raw per-doc numbers: results/probes/p1_raw.json.', '',
 '## Definitions used (the prereg leaves these open; the PI should confirm)',
 '- Docs: html_to_tsv 2k and 8k tiers, official LongProc release; prompt = chat template, non-thinking, user turn.',
 '- k=all: original prompt, gold = reference. k=64: prompt + a row-range sentence (rows 1-64), gold = header + first 64 rows. k=8: prompt + a row-range sentence for the block; '
 'block = the 8-row block (last block absorbs the remainder, 8-15 rows) containing a uniformly drawn row, seed per doc; gold = header + block rows. Sentence text is in code/p1.py `req` (a proposal, not locked).',
 '- Candidate doc: >= 64 gold rows and the smallest of its three prompts >= 16,000 tokens. Gold tokens = tokenizer on gold text.',
 '- Allowance(k) = min(8192, ceil(1.5 x longest gold tokens for k)) over the candidates whose three prompts fit the window (pass 1). Eligible = every prompt + its allowance <= window. '
 'Because dropping docs can only lower the max, pass 2 recomputes the allowance on the eligible docs (reported; those docs still fit).',
 '- Qwen3-8B window 40,960. Qwen3.5-4B config window 262,144, so its upper bin is [24K, 262K) here; the matched-input variant [24K, 40,960) is listed too.', '']
res = {}
for m, v in D.items():
    W = v['window']; docs = v['docs']; cand = [d for d in docs if not d['skip']]
    lines += [f"## {m}  (window {W:,})", f"- all 2k+8k docs {v['n_all']}; prompt >= 16K (all three k): {v['n_prompt_ge16k']}; of these with >= 64 rows: {len(cand)}", '']
    pool = [d for d in cand if max(d['P'].values()) < W]
    al1 = {k: min(8192, int(np.ceil(1.5 * max(d['G'][k] for d in pool)))) for k in K}
    el = [d for d in pool if all(d['P'][k] + al1[k] <= W for k in K)]
    al2 = {k: min(8192, int(np.ceil(1.5 * max(d['G'][k] for d in el)))) for k in K}
    lines += [f"- allowance pass 1 (k=8/64/all): {al1['8']} / {al1['64']} / {al1['all']}; pass 2 on eligible: {al2['8']} / {al2['64']} / {al2['all']}",
              f"- candidates dropped because a prompt >= window: {len(cand)-len(pool)}; dropped because prompt+allowance > window: {len(pool)-len(el)}", '']
    binsets = [('[16K,24K)', lambda p: p < 24000), ('[24K,window)', lambda p: p >= 24000)]
    if W > 40960: binsets.append(('[24K,40,960) matched to Qwen3-8B', None))
    lines += ['| bin | tier | eligible docs | websites | docs with >64 rows | rows median / max | gold tok k=8 med/max | k=64 med/max | k=all med/max | allowance 8/64/all (pass 2 on bin) | k=all gold > allowance |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for name, f in binsets:
        for tier in ('2k', '8k', 'both'):
            if f is None: S_ = [d for d in el if 24000 <= d['P']['all'] < 40960 - al1['all'] and (tier == 'both' or d['tier'] == tier)]
            else: S_ = [d for d in el if f(d['P']['all']) and (tier == 'both' or d['tier'] == tier)]
            if not S_: lines.append(f'| {name} | {tier} | 0 | 0 | 0 | - | - | - | - | - | - |'); continue
            g = {k: np.array([d['G'][k] for d in S_]) for k in K}; rows = np.array([d['rows'] for d in S_])
            a = {k: min(8192, int(np.ceil(1.5 * g[k].max()))) for k in K}
            lines.append(f"| {name} | {tier} | {len(S_)} | {len({d['site'] for d in S_})} | {(rows > 64).sum()} | {int(np.median(rows))} / {rows.max()} | " + ' | '.join(f"{int(np.median(g[k]))} / {g[k].max()}" for k in K) + f" | {a['8']} / {a['64']} / {a['all']} | {(g['all'] > 8192).sum()} |")
            res[f'{m}|{name}|{tier}'] = dict(n=len(S_), docs=[d['id'] for d in S_], gold={k: g[k].tolist() for k in K}, allow=a)
    lines.append('')
# projection
lines += ['## Projected whole-GPU hours (all arms, one pass; 40 docs per bin cap)', '',
 f"Timing source: results/logs/E-0091-smoke-*.log and smoke outputs, exec_1, co-located with E-0090 (that slowed it +39-81%, so these are pessimistic). Dense (engine85, B=1): '[e85] step ... 11-18 tok/s' (single sequence) -> {RATE['dense'][0]}-{RATE['dense'][1]} tok/s. "
 f"Hybrid fp, html_0.5k B=2, 41 s for max {max(htok) if htok else 'n/a'} generated tokens -> about {hrate:.0f} tok/s per sequence (one shot, one cell); kv4 / kv2 hybrid decode not timed on html. "
 'Prefill of 16-38K tokens is not separately timed (not in the smoke logs); it is left out, so hours are decode only. Arms: dense 5 (fp16, w4kv4, w4kv2, knap5.155, grid5.155), hybrid 3 (fp, kv4, kv2).', '']
lines += ['| model | bin | docs used (<=40) | generated tokens per arm if output = gold (k=8+64+all) | GPU-h all arms, dense rate low-high or hybrid rate | same if every output ran to its allowance |', '|---|---|---|---|---|---|']
tot = {}
for m in D:
    for name in ['[16K,24K)', '[24K,window)']:
        S_ = res.get(f'{m}|{name}|both')
        if not S_: continue
        n = min(S_['n'], 40); tg = sum(np.sum(S_['gold'][k][:n]) for k in K); ta = n * sum(S_['allow'][k] for k in K)
        arms = 5 if m == 'Qwen3-8B' else 3
        if m == 'Qwen3-8B': h = f"{tg*arms/RATE['dense'][1]/3600:.1f} - {tg*arms/RATE['dense'][0]/3600:.1f}"; ha = f"{ta*arms/RATE['dense'][1]/3600:.1f} - {ta*arms/RATE['dense'][0]/3600:.1f}"
        else: h = f"{tg*arms/hrate/3600:.1f}"; ha = f"{ta*arms/hrate/3600:.1f}"
        lines.append(f"| {m} | {name} | {n} | {int(tg):,} | {h} | {ha} |")
lines += ['', 'Budget in the prereg: 24 GPU-h. Sum the rows you keep; the prereg priority order applies to what is left out.', '']
open('results/probes/p1.md', 'w').write('\n'.join(lines)); json.dump(res, open('results/probes/p1_cells.json', 'w'))
print('\n'.join(lines))
