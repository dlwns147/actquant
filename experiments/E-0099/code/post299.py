"""E-0099 exec_2: score the thr2 rows (official scorers), price every cell at the measured max batch, append the tables to report.md / throughput.md.
CPU job, cwd = E-0099 (env of E-0098). Safe to re-run: it replaces its own section. Cost model per item (as exec_1): prefill + n_tokens * s_step / B (+ LongBench v2 answer call)."""
import collections, glob, json, os, re, sys
import numpy as np
sys.path.append('/SSD/actquant_rloop/E-0099/data/helmet_data/pylib'); sys.path.append('/SSD/actquant_rloop/E-0099/data/helmet_data/repo')
import tasks99 as T
P = os.getcwd() + '/results/probes'; ITEMS = '/SSD/actquant_rloop/E-0099/items'; ARMS = ('fp', 'kv4', 'kv3', 'kv2')
jl = lambda f: [json.loads(l) for l in open(f)]
man = json.load(open(f'{P}/manifest.json'))
try: import utils as HU
except Exception as e: HU = None; print('HELMET utils unavailable', e)
def helmet(task, x, text):
    """HELMET data.py post_process per task (default / ICL / re-rank / InfBench choice), metric as scripts/collect_results.py (NarrativeQA: rougeL_f1, its official metric is a GPT-4 judge)."""
    t = task[3:]; a = x['gold']
    if x['meta']['group'] in ('rag', 'icl', 'rerank'): text = text.split('\n')[0]
    if t == 'msmarco':
        r = HU.calculate_retrieval_metrics(results={x['qid']: HU.parse_rankings(text)}, qrels={x['qid']: {c[0]: int(c[1]) for c in x['qrel']}}, k_values=[10])
        r = {k: v for d in (r if isinstance(r, tuple) else [r]) for k, v in d.items()}; return float(r['NDCG@10'])
    if x['meta']['group'] == 'icl': return float(HU.calculate_metrics(HU.parse_output(text, 'label:'), a)['exact_match'])
    if t == 'infbench_mc':
        # exec_3 guard: HELMET's normalize_answer drops the article 'a', so the gold letter 'A' normalises to '' and an EMPTY (or 'the' / 'an') output scored 1 on every gold-A item
        # (exec_2 gold test: empty 0.2-0.25). A normalised-empty candidate counts only if it is the gold letter itself.
        if not text.strip(): return 0.0
        def ok(c): return bool(HU.calculate_metrics(c, a)['exact_match']) and (HU.normalize_answer(c) != '' or c.strip().lower() == a[0].lower())
        p = HU.parse_output(text)
        return float(ok(text) or (p is not None and ok(p)) or a[1].lower() in text.lower())
    m = HU.calculate_metrics(text, a); p = HU.parse_output(text)
    if p is not None: m = {k: max(v, HU.calculate_metrics(p, a)[k]) for k, v in m.items()}
    return float(m['rougeL_f1' if t in ('narrativeqa', 'infbench_qa') else 'substring_exact_match'])
cache = {}
def item(m, t, i):
    if (m, t) not in cache: cache[(m, t)] = {x['id']: x for x in json.load(open(f'{ITEMS}/{m}/{t}.json'))}
    return cache[(m, t)][i]
rows, blk = [], []
for f in sorted(glob.glob(f'{P}/thr2/*.blocks.jsonl')): blk += jl(f)
for f in sorted(glob.glob(f'{P}/thr2/*.jsonl')):
    if f.endswith('.blocks.jsonl') or f.endswith('scored.jsonl'): continue
    for r in jl(f):
        x = item(r['model'], r['task'], r['id'])
        try:
            if r['task'].startswith('he_'): r['score'] = helmet(r['task'], x, r['text'])
            else: r['score'] = T.score(r['task'], x, r.get('answer_text', '') if r['task'] == 'lbv2' else r['text'])['value']
        except Exception as e: r['score'] = None; r['score_error'] = repr(e)[:200]
        r['gold'] = str(x['gold'])[:120]; rows.append(r)
with open(f'{P}/thr2/scored.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps({k: v for k, v in r.items() if k not in ('gen_ids', 'margins', 'lps', 'ents', 'answer_margins', 'answer_ents')} | dict(margin_med=float(np.median(r['margins'])), ent_mean=float(np.mean(r['ents'])))) + '\n')
last = {}
for b in blk: last[(b['model'], b['arm'], b['tag'], b['kind'], b.get('block'))] = b
G = lambda m, a, tg, k, bl=None: last.get((m, a, tg, k, bl))
TAGS = [('dense', 'a100'), ('dense', 'h200'), ('hybrid', 'rtx')]
L = ['## exec_2 tables (written by code/post299.py)', '', '### Max batch (long input Tmax 40,960 dense / 65,536 hybrid; long output Tmax 34,816; 128 = search ceiling; packed dense comes in 32-row slices)',
     '| model | GPU | arm | max B long-input | Tmax | peak GiB | s/step | max B long-output | peak GiB | s/step | s/step at ref B | li block s (16 items) | Tmax short=full tokens |', '|' + '---|' * 13]
f1 = lambda r, k, d=1: '-' if r is None or r.get(k) is None else round(r[k], d)
for m, tg in TAGS:
    for a in ARMS:
        li, lo, ref, tm, b = (G(m, a, tg, k) for k in ('max_li', 'max_lo', 'ref_lo', 'tmax', 'x')); b = G(m, a, tg, 'block', 'li')
        L.append(f"| {m} | {tg} | {a} | {f1(li, 'B', 0)} | {f1(li, 'Tmax', 0)} | {f1(li, 'peak_gib')} | {f1(li, 's_step', 3)} | {f1(lo, 'B', 0)} | {f1(lo, 'peak_gib')} | {f1(lo, 's_step', 3)} | {'-' if ref is None else str(ref['B']) + ': ' + str(f1(ref, 's_step', 3))} | {f1(b, 'sec', 0)} | {'-' if tm is None else str(tm['identical']) + '/' + str(tm['n'])} |")
L += ['', '### Token identity across GPU types (dense; greedy)', '| arm | 8 math items, B 8, full buffer: identical (first differing step per item) | long-input block rows identical (B differs) |', '|---|---|---|']
for a in ARMS:
    try:
        x, y = (json.load(open(f'{P}/thr2/dense_{a}_{g}.tmax.json'))['full'] for g in ('a100', 'h200'))
        d = [next((i for i, (p, q) in enumerate(zip(x[k]['gen'], y[k]['gen'])) if p != q), None) for k in x if k in y]
        u, v = ({r['id']: r['gen_ids'] for r in rows if r['model'] == 'dense' and r['arm'] == a and r['tag'] == g and r['block'] == 'li'} for g in ('a100', 'h200'))
        L.append(f"| {a} | {sum(i is None for i in d)}/{len(d)} {d} | {sum(u[k] == v[k] for k in u if k in v)}/{sum(k in v for k in u)} |")
    except Exception as e: L.append(f'| {a} | not available ({type(e).__name__}) | - |')
# --- per-item cost, long input + HELMET
cost = {}
L += ['', '### Long-input and HELMET cells (greedy; n is small: descriptive)', '| model | GPU | task | arm | n | score | hit cap | empty | tokens mean | margin med | entropy mean | prefill s/item | GPU-s/item at max B |', '|' + '---|' * 13]
C = collections.defaultdict(list)
for r in rows: C[(r['model'], r['tag'], r['task'], r['arm'])].append(r)
for k in sorted(C):
    m, tg, t, a = k; g = C[k]; li = G(m, a, tg, 'max_li')
    if m == 'dense': pf = [r['sec_prefill'] for r in g]
    else:   # hybrid engine gives only (first-token time - block start) / B: block prefill = its max * B, shared in proportion to prompt length
        pool_ = [r for r in rows if (r['model'], r['tag'], r['arm'], r['block']) == (m, tg, a, g[0]['block'])]
        tot = max(r['sec_prefill'] for r in pool_) * min(16, len(pool_)); n_all = sum(r['n_in'] for r in pool_); pf = [tot * r['n_in'] / n_all for r in g]
    dec = [r['n_tokens'] * li['s_step'] / li['B'] for r in g] if li and li.get('s_step') else [0] * len(g)
    c = float(np.mean(pf) + np.mean(dec) + np.mean([r.get('sec_answer', 0) / 4 for r in g])); cost[k] = c
    sc = [r['score'] for r in g if r['score'] is not None]
    L.append(f"| {m} | {tg} | {t} | {a} | {len(g)} | {round(float(np.mean(sc)), 2) if sc else '-'} | {sum(r['hit_cap'] for r in g)} | {sum(not r['text'].strip() for r in g)} | {np.mean([r['n_tokens'] for r in g]):.0f} | {np.median([x for r in g for x in r['margins']]):.2f} | {np.mean([x for r in g for x in r['ents']]):.3f} | {np.mean(pf):.2f} | {c:.2f} |")
# --- long output: exec_1 per-item time at B 16, decode part rescaled to the max batch
t1 = json.load(open(f'{P}/throughput.json'))
OLD = collections.defaultdict(list)
for m in ('dense', 'hybrid'):
    for a in ARMS:
        for fn in (f'{P}/thr/{m}_{a}.jsonl',):
            if os.path.exists(fn):
                for r in jl(fn):
                    if r['block'] in ('lo_think', 'lo_proc'): OLD[(m, r['task'], a)].append(r)
step1 = t1['step_s']
def lo_cost(m, t, a, upper):
    g = OLD.get((m, t, a)); tg = 'a100' if m == 'dense' else 'rtx'; mx, ref = G(m, a, tg, 'max_lo'), G(m, a, tg, 'ref_lo') or G(m, a, tg, 'max_lo')
    if not g or not mx: return None
    b = g[0]['block']; s = step1[f'{m}|{a}|{b}']
    fac = 16 / mx['B'] if mx['B'] < 16 else (mx['s_step'] / mx['B']) / (ref['s_step'] / ref['B']) * (ref['B'] / 16 if ref['B'] < 16 else 1)
    pf = max(r['sec_prefill'] for r in g) if m == 'hybrid' else float(np.mean([r['sec_prefill'] for r in g]))
    n = np.mean([32768 if (upper and r['hit_cap'] and b == 'lo_think') else r['n_tokens'] for r in g])
    return float(pf + n * s / 16 * fac)
L += ['', '### Long-output cells (exec_1 lengths and step times at B 16, decode part multiplied by the max-batch factor measured here; "to 32768" = capped thinking items run to the cap)', '| model | task | arm | FP/arm capped (exec_1) | GPU-s/item | GPU-s/item to 32768 |', '|' + '---|' * 6]
for m in ('dense', 'hybrid'):
    for t in T.LONG_OUT:
        for a in ARMS:
            c0, c1 = lo_cost(m, t, a, False), lo_cost(m, t, a, True)
            if c0 is None: continue
            g = OLD[(m, t, a)]; L.append(f"| {m} | {t} | {a} | {sum(r['hit_cap'] for r in g)}/{len(g)} | {c0:.1f} | {c1:.1f} |")
# --- screen totals
cells = {}
for m in ('dense', 'hybrid'):
    tg = 'a100' if m == 'dense' else 'rtx'
    for key, c in man['cells'].items():
        mm, t = key.split('|')
        if mm != m or t == 'html_2k': continue
        if t in T.LONG_OUT: v = [[lo_cost(m, t, a, u) for a in ARMS] for u in (False, True)]
        else:
            v = [[cost.get((m, tg, t, a), cost.get((m, 'h200', t, a))) for a in ARMS]] * 2
        miss = [a for a, x in zip(ARMS, v[0]) if x is None]
        cells[(m, t)] = dict(pool=c['screen'], s=[sum(x for x in vv if x is not None) for vv in v], missing=miss)
hours = lambda n, u, drop=(): sum(min(n, c['pool']) * c['s'][u] for k, c in cells.items() if k[1] not in drop) / 3600
L += ['', '### Screen price per cell (4 arms; dense on A100-80GB, hybrid on RTXPro6000)', '| model | task | screen pool | GPU-s/item (4 arms) | to 32768 | GPU-h at n=100 or pool | to 32768 | arms not priced |', '|' + '---|' * 8]
for (m, t), c in cells.items():
    L.append(f"| {m} | {t} | {c['pool']} | {c['s'][0]:.1f} | {c['s'][1]:.1f} | {min(100, c['pool']) * c['s'][0] / 3600:.2f} | {min(100, c['pool']) * c['s'][1] / 3600:.2f} | {' '.join(c['missing']) or '-'} |")
L += ['', '### Largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h, both models']
for lab, drop in (('all cells', ()), ('without path_2k', ('path_2k',))):
    for u, ul in ((0, 'probe lengths'), (1, 'capped thinking to 32768')):
        n = max([n for n in range(1, 201) if hours(n, u, drop) <= 50], default=0)
        L.append(f"- {lab}, {ul}: n = {n} ({hours(n, u, drop):.1f} GPU-h); n=50: {hours(50, u, drop):.1f}; n=100: {hours(100, u, drop):.1f}; full screen pools: {hours(200, u, drop):.1f}. Incomplete cells (priced low): {[f'{m}|{t}' for (m, t), c in cells.items() if c['missing']]}")
L += ['', '### path_2k usability (exec_1 rows)', '| model | arm | n | score | hit the 3,072 cap |', '|---|---|---|---|---|']
for (m, t, a), g in sorted(OLD.items()):
    if t != 'path_2k': continue
    sc = [T.score(t, item(m, t, r['id']), r['text'])['value'] for r in g]
    L.append(f"| {m} | {a} | {len(g)} | {np.mean(sc):.2f} | {sum(r['hit_cap'] for r in g)}/{len(g)} |")
L += ['', '### Examples (per model / arm: one scored 1, one scored 0)']
for m in ('dense', 'hybrid'):
    for a in ARMS:
        for want in (True, False):
            g = [r for r in rows if r['model'] == m and r['arm'] == a and r['score'] is not None and (r['score'] >= 0.999 if want else r['score'] == 0) and r['block'].startswith('he')] or [r for r in rows if r['model'] == m and r['arm'] == a and r['score'] is not None and (r['score'] >= 0.999 if want else r['score'] == 0)]
            if g:
                r = g[0]; L.append(f"- {m} {a} {r['task']} score {r['score']:.0f}: out {r.get('answer_text', r['text'])[:90]!r}; gold {r['gold'][:60]!r}; first margin {r['margins'][0]}, first entropy {r['ents'][0]}, {r['n_tokens']} tok")
err = [(r['model'], r['arm'], r['id'], r['score_error']) for r in rows if r.get('score_error')]
L += ['', f'Rows scored: {len(rows)}; scoring errors: {len(err)} {err[:3]}']
for extra in ('helmet.json',):
    h = json.load(open(f'{P}/{extra}'))
    L += ['', '### HELMET data (results/probes/helmet.json) and gold test (HELMET post_process; 20 items: gold / empty / first half of gold)', '| cell | config | metric | built | docs | truncated to 32K | prompt med / max | gold / empty / half |', '|' + '---|' * 8]
    for k, c in h['cells'].items():
        if isinstance(c, dict): L.append(f"| {k} | {c['config']} | {c['metric']} | {c['n']} | {c['docs']} | {c['truncated']} | {c['in_med']} / {c['in_max']} | {c.get('gold_empty_half')} |")
        else: L.append(f'| {k} | ERROR {c[:100]} |')
L += ['', f"Pools (manifest.md): {json.dumps(man.get('exec_2'))}"]
json.dump(dict(cells={'|'.join(k): v for k, v in cells.items()}, cost={'|'.join(k): v for k, v in cost.items()}, blocks=blk), open(f'{P}/throughput2.json', 'w'))
sec = '<!-- exec_2 begin -->\n' + '\n'.join(L) + '\n<!-- exec_2 end -->\n'
for fn in (os.getcwd() + '/report.md', f'{P}/throughput.md'):
    s = open(fn).read(); s = re.sub(r'<!-- exec_2 begin -->.*<!-- exec_2 end -->\n', '', s, flags=re.S)
    open(fn, 'w').write(s.rstrip('\n') + '\n\n' + sec)
print('written', len(rows), 'rows')
