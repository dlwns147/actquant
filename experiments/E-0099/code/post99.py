"""Probe analysis: python3 post99.py prep (LCB rows -> sandbox) | table (scores, throughput, projection -> results/probes/throughput.{md,json})."""
import collections, glob, json, os, sys
import numpy as np
import tasks99 as T
E = f'{T.X}/E-0099/results/probes'
THR = os.environ.get('THR', f'{E}/thr'); OUT = os.environ.get('OUT', E)
rows = [json.loads(l) for f in sorted(glob.glob(f'{THR}/*.jsonl')) if not f.endswith('.blocks.jsonl') for l in open(f)]
if sys.argv[1] == 'prep':
    for k in {(r['model'], r['arm']) for r in rows}:
        with open(f'{E}/sandbox/lcb_rows_{k[0]}_{k[1]}.jsonl', 'w') as f:
            for r in rows:
                if r['task'] == 'lcb' and (r['model'], r['arm']) == k: f.write(json.dumps(dict(id=r['id'], text=r['text'])) + '\n')
    raise SystemExit
from transformers import AutoTokenizer
import mathscore as M
M.THINK_END, M.IM_END, M.EOT = 151668, 151645, 151643
TOK = dict(dense=AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'), hybrid=AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'))
items = {}
def item(m, t, i):
    if (m, t) not in items: items[(m, t)] = {x['id']: x for x in json.load(open(f'/SSD/actquant_rloop/E-0099/items/{m}/{t}.json'))}
    return items[(m, t)][i]
def loop(g):
    tail = g[-200:]
    return len(g) >= 200 and len({tuple(tail[i:i + 8]) for i in range(len(tail) - 7)}) < 60
for r in rows:
    t = r['task']; text = r.get('answer_text') if t == 'lbv2' else r['text']
    if t == 'lcb':
        f = f'{E}/sandbox/lcb_score_{r["model"]}_{r["arm"]}.json'
        s = next((x for x in json.load(open(f)) if x['id'] == r['id']), None) if os.path.exists(f) else None
        r['score'] = None if s is None else s['value']
    else:
        tok = TOK[r['model']]
        if t == 'math':
            M.IM_END = tok.eos_token_id
            if r['model'] == 'hybrid': M.THINK_END, M.EOT = tok.convert_tokens_to_ids('</think>'), tok.pad_token_id
            else: M.THINK_END, M.IM_END, M.EOT = 151668, 151645, 151643
        r['score'] = T.score(t, item(r['model'], t, r['id']), text, tok, r['gen_ids'], r['cap'])['value']
    r['ftype'] = 'loop' if r['hit_cap'] and loop(r['gen_ids']) else 'cap' if r['hit_cap'] else 'finished_wrong' if (r['score'] or 0) < 1 else 'finished_correct'
blocks = [json.loads(l) for f in glob.glob(f'{THR}/*.blocks.jsonl') for l in open(f)]
step = {}   # (model, arm, block) -> full-batch seconds per decode step: the shortest items decode while all slots are busy
G = collections.defaultdict(list)
for r in rows: G[(r['model'], r['arm'], r['block'])].append(r)
for k, g in G.items():
    s = sorted((r for r in g if r['n_tokens'] >= 16), key=lambda r: r['n_tokens'])[:4] or g
    step[k] = float(np.median([r['sec_decode'] / max(r['n_tokens'], 1) for r in s]))
pre = {k: (float(max(r['sec_prefill'] for r in g)) if k[0] == 'hybrid' else None) for k, g in G.items()}
C = collections.defaultdict(list)
for r in rows: C[(r['model'], r['task'], r['arm'])].append(r)
def per_item(k, g, upper=False):
    m, t, arm = k; b = g[0]['block']; B = 16
    pf = pre[(m, arm, b)] if m == 'hybrid' else float(np.mean([r['sec_prefill'] for r in g]))
    n = float(np.mean([32768 if (upper and r['hit_cap'] and b == 'lo_think') else r['n_tokens'] for r in g]))
    extra = float(np.mean([r.get('sec_answer', 0) for r in g])) / len(g) if t == 'lbv2' else 0.0
    return pf + n * step[(m, arm, b)] / B + extra
man = json.load(open(f'{T.X}/E-0099/results/probes/manifest.json'))
out = dict(cells={}, step_s={'|'.join(k): v for k, v in step.items()}, blocks=blocks)
L = ['# E-0099 throughput probe (B 16; lengths from 2-6 items per cell; thinking outputs censored at 10,240)', '', '## Blocks', '| model | arm | block | B | n | sec | tokens | peak GiB | s/step (full batch) | GPU |', '|' + '---|' * 10]
for b in sorted(blocks, key=lambda b: (b['model'], b['arm'], b['block'])):
    k = (b['model'], b['arm'], b['block'])
    L.append(f"| {b['model']} | {b['arm']} | {b['block']} | {b['B']} | {b['n']} | {b['sec']:.0f} | {b['tokens']} | {b['peak_gib']:.1f} | {step.get(k, 0):.4f} | {b['gpu']} |")
L += ['', '## Cells (score = official per-item score; descriptive only at this n)', '| model | task | arm | n | score | capped | loop | n_tokens mean (min-max) | margin med | entropy mean | GPU-s/item | GPU-s/item if capped run to 32768 |', '|' + '---|' * 12]
for k in sorted(C):
    g = C[k]; sc = [r['score'] for r in g if r['score'] is not None]; nt = [r['n_tokens'] for r in g]
    c = dict(n=len(g), score=float(np.mean(sc)) if sc else None, capped=sum(r['hit_cap'] for r in g), loop=sum(r['ftype'] == 'loop' for r in g), tok_mean=float(np.mean(nt)), tok_min=min(nt), tok_max=max(nt),
             margin=float(np.median([x for r in g for x in r['margins']])), ent=float(np.mean([x for r in g for x in r['ents']])), gpu_s=per_item(k, g), gpu_s_upper=per_item(k, g, True))
    out['cells']['|'.join(k)] = c
    L.append(f"| {k[0]} | {k[1]} | {k[2]} | {c['n']} | {'-' if c['score'] is None else round(c['score'], 2)} | {c['capped']} | {c['loop']} | {c['tok_mean']:.0f} ({c['tok_min']}-{c['tok_max']}) | {c['margin']:.2f} | {c['ent']:.3f} | {c['gpu_s']:.1f} | {c['gpu_s_upper']:.1f} |")
L += ['', '## Projection (4 arms; cells without all 4 arms are marked incomplete)']
cells = sorted({(k[0], k[1]) for k in C})
for label, drop in (('all briefed tasks', ()), ('without html_2k (D-068)', ('html_2k',))):
    for ub, key in (('probe lengths', 'gpu_s'), ('capped thinking run to 32768', 'gpu_s_upper')):
        cost = {}; inc = []
        for m, t in cells:
            if t in drop: continue
            v = [out['cells'].get(f'{m}|{t}|{a}') for a in ('fp', 'kv4', 'kv3', 'kv2')]
            if None in v: inc.append(f'{m}|{t}')
            else: cost[(m, t)] = sum(x[key] for x in v)
        pool = {c: man['cells'][f'{c[0]}|{c[1]}']['screen'] for c in cost}
        h = lambda n: sum(cost[c] * min(n, pool[c]) for c in cost) / 3600
        n = max([n for n in range(1, 201) if h(n) <= 50], default=0)
        L.append(f"- {label}; {ub}: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = {n} ({h(n):.1f} GPU-h); n=50: {h(50):.1f}; n=100: {h(100):.1f}; full screen pools: {h(200):.1f} GPU-h; incomplete: {inc}")
        out.setdefault('projection', []).append(dict(label=label, lengths=ub, n=n, h=h(n), h50=h(50), h100=h(100), per_item_4arms={'|'.join(c): v for c, v in cost.items()}, pools={'|'.join(c): v for c, v in pool.items()}, incomplete=inc))
L += ['', '| cell | GPU-s per item, 4 arms | screen pool | GPU-h at n=100 or pool |', '|---|---|---|---|']
p = out['projection'][0]
for c, v in p['per_item_4arms'].items(): L.append(f"| {c} | {v:.0f} | {p['pools'][c]} | {v * min(100, p['pools'][c]) / 3600:.2f} |")
L += ['', '## Examples (per arm: one correct, one not)']
for m in ('dense', 'hybrid'):
    for a in ('fp', 'kv4', 'kv3', 'kv2'):
        g = [r for r in rows if r['model'] == m and r['arm'] == a and r['score'] is not None]
        for r in ([x for x in g if x['score'] >= 1][:1] + [x for x in g if x['score'] < 1][:1]):
            L.append(f"- {m} {a} {r['id']} score {r['score']} {r['ftype']} n={r['n_tokens']} margin_med {np.median(r['margins']):.2f} ent {np.mean(r['ents']):.3f}: `{json.dumps((r.get('answer_text') or r['text'])[-160:])}`")
open(f'{OUT}/throughput.md', 'w').write('\n'.join(L) + '\n'); json.dump(out, open(f'{OUT}/throughput.json', 'w'))
print('\n'.join(L))
if OUT == E:   # detached run: put the tables on the page the PI reads
    with open(f'{T.X}/E-0099/report.md', 'a') as f:
        f.write('\n## exec_1 throughput and projection (appended by job E-0099-post-table; also results/probes/throughput.md)\n' + '\n'.join('#' + l if l.startswith('#') else l for l in L[1:]) + '\n')
