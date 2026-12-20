"""E-0182 truth scoring. usage: score182.py OUTJSON FORECASTS TAG[,TAG...] ARM[,ARM...]
Outcomes per item: exit_miss (no </think> in the generated text within the cap), struct_loss (structured prompts only: the text AFTER the last </think> contains no JSON object holding ALL required keys; no </think> = loss), length (generated tokens).
Item-paired bootstrap (4000 resamples, seed 182) of arm - reference differences; resolved iff the 95% CI excludes 0; discordant counts reported. Pairs among all arms scored for every cost in forecasts.json."""
import sys, json, re, itertools, hashlib
import numpy as np
OUT, FC, TAGS, ARMS = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(',')
FC2 = sys.argv[5] if len(sys.argv) > 5 else None
R = '/SSD/actquant_rloop/E-0182/truth'; fc = json.load(open(FC)); NB = 4000
def objs(txt):
    out = []; dec = json.JSONDecoder(); i = 0
    while True:
        j = txt.find('{', i)
        if j < 0: break
        try: o, e = dec.raw_decode(txt[j:]); out.append(o) if isinstance(o, dict) else None; i = j + e
        except Exception: i = j + 1
    return out
def struct_ok(text, keys):
    if '</think>' not in text: return False
    ans = text.rsplit('</think>', 1)[1]
    return any(all(k in o for k in keys) for o in objs(ans))
items = {}; rows = {a: {} for a in ARMS}
for tag in TAGS:
    for it in json.load(open(f'{R}/items_{tag}.json')): items[it['id']] = it
    for a in ARMS:
        for l in open(f'{R}/out_{tag}/{a}_{tag}.jsonl'):
            r = json.loads(l); rows[a][r['id']] = r
ids = [i for i in items if all(i in rows[a] for a in ARMS)]; ids.sort(); N = len(ids)
kind = np.array([items[i]['kind'] for i in ids]); S = kind == 'struct'; M = ~S
Y = {}
for a in ARMS:
    t = [rows[a][i]['text'] for i in ids]
    Y[a] = dict(exit=np.array(['</think>' not in x for x in t], float), length=np.array([rows[a][i]['n_tokens'] for i in ids], float), cap=np.array([float(rows[a][i]['hit_cap']) for i in ids]),
                struct=np.array([0.0 if kind[k] != 'struct' else float(not struct_ok(t[k], items[ids[k]]['required_keys'])) for k in range(N)]),
                struct_given_exit=np.array([np.nan if (kind[k] != 'struct' or '</think>' not in t[k]) else float(not struct_ok(t[k], items[ids[k]]['required_keys'])) for k in range(N)]))
rng = np.random.default_rng(182); BI = rng.integers(0, N, (NB, N))                       # shared resamples over items (paired across arms)
def sub(mask): return np.where(mask)[0]
def boot(y, mask):
    """mean over the masked items of y, bootstrap over the masked items (item resample drawn from the shared BI restricted to mask)"""
    idx = sub(mask); r = np.random.default_rng(182).integers(0, len(idx), (NB, len(idx))); return idx, r
def diff(a, b, key, mask):
    idx, r = boot(None, mask); d = (Y[a][key] - Y[b][key])[idx]; bs = d[r].mean(1); lo, hi = np.quantile(bs, [.025, .975]); y1, y0 = Y[a][key][idx], Y[b][key][idx]
    return dict(d=float(d.mean()), lo=float(lo), hi=float(hi), resolved=bool(lo > 0 or hi < 0), n=int(len(idx)), disc_a_only=int(((y1 > 0) & (y0 == 0)).sum()) if key != 'length' else None, disc_b_only=int(((y0 > 0) & (y1 == 0)).sum()) if key != 'length' else None)
SETS = dict(exit_all=('exit', np.ones(N, bool)), exit_math=('exit', M), exit_struct=('exit', S), structure=('struct', S), length_all=('length', np.ones(N, bool)))
res = dict(N=N, n_math=int(M.sum()), n_struct=int(S.sum()), tags=TAGS, arms=ARMS, rates={a: dict(exit_all=float(Y[a]['exit'].mean()), exit_math=float(Y[a]['exit'][M].mean()), exit_struct=float(Y[a]['exit'][S].mean()) if S.any() else None, structure=float(Y[a]['struct'][S].mean()) if S.any() else None,
           struct_given_exit=float(np.nanmean(Y[a]['struct_given_exit'])) if S.any() else None, length=float(Y[a]['length'].mean()), cap=float(Y[a]['cap'].mean())) for a in ARMS})
ref = ARMS[0]; res['vs_ref'] = {a: {k: diff(a, ref, key, m) for k, (key, m) in SETS.items()} for a in ARMS[1:]}
pairs = {}
for a, b in itertools.combinations(ARMS, 2): pairs[f'{a}-{b}'] = {k: diff(a, b, key, m) for k, (key, m) in SETS.items()}
res['pairs'] = pairs
if all(x in ARMS for x in ('A', 'B', 'AB')):
    out = {}
    for k, (key, m) in SETS.items():
        idx, r = boot(None, m); d = lambda a: (Y[a][key] - Y[ref][key])[idx]; add = d('AB') - d('A') - d('B'); bs = add[r].mean(1); lo, hi = np.quantile(bs, [.025, .975])
        out[k] = dict(dAB=float(d('AB').mean()), dA=float(d('A').mean()), dB=float(d('B').mean()), dAB_minus_sum=float(add.mean()), lo=float(lo), hi=float(hi), nonadditive=bool(lo > 0 or hi < 0))
    res['additivity'] = out
# cost scoring: pairs (incl. HX) ; outcome exit uses exit_all, structure uses structure
costs = list(fc['costs']); DC = {c: {a: fc['plans'][a]['delta_cost'][c] for a in fc['plans']} for c in costs}
if FC2:
    f2 = json.load(open(FC2))
    for c in ('C5q', 'flatq'): DC[c] = {a: f2['F2_cost']['delta_cost'][a][c] for a in f2['F2_cost']['delta_cost']}; costs.append(c)
    DC['F3struct'] = {a: -v['delta_vs_HX1017'] for a, v in f2['F3_structure']['per_plan'].items()}; costs.append('F3struct')
dc = lambda c, a: DC[c].get(a, 0.0) if a != 'HX1017' else 0.0
score = {}
for oc, key in (('exit', 'exit_all'), ('structure', 'structure')):
    score[oc] = {}
    for c in costs:
        ok = tot = 0; rev_unres = 0; det = []
        for a, b in itertools.combinations(ARMS, 2):
            d = pairs[f'{a}-{b}'][key]
            if not d['resolved']: continue
            tot += 1; cs = np.sign(dc(c, a) - dc(c, b)) if a != 'HX1017' and b != 'HX1017' else np.sign((dc(c, a) if a != 'HX1017' else 0) - (dc(c, b) if b != 'HX1017' else 0)); good = cs == np.sign(d['d']); ok += int(good); det.append((f'{a}-{b}', bool(good)))
        comb = None
        if 'AB' in ARMS and ref == 'HX1017':
            dd = res['vs_ref']['AB'][key]; comb = dict(resolved=dd['resolved'], measured_sign=float(np.sign(dd['d'])), cost_sign=float(np.sign(dc(c, 'AB'))), reversed=bool(dd['resolved'] and np.sign(dd['d']) != np.sign(dc(c, 'AB'))))
        score[oc][c] = dict(correct=ok, resolved_pairs=tot, combined_arm=comb, detail=det)
res['cost_scores'] = score
# conflict rule: qualifies iff, for BOTH outcomes, correct >= max over rivals (same resolved set) and not reversed on AB; no resolved pairs -> cannot qualify
qual = {}
for c in [x for x in costs if x != 'F3struct']:
    q = True; why = []
    for oc in ('exit', 'structure'):
        s = score[oc]; best = max(s[x]['correct'] for x in costs if x not in (c, 'F3struct')); tot = s[c]['resolved_pairs']
        if tot == 0: q = False; why.append(f'{oc}: no resolved pairs'); continue
        if s[c]['correct'] < best: q = False; why.append(f'{oc}: {s[c]["correct"]}/{tot} < best rival {best}')
        cb = s[c]['combined_arm']
        if cb and cb['reversed']: q = False; why.append(f'{oc}: reversed on combined arm')
    qual[c] = dict(qualifies=q, why=why)
res['qualify'] = qual; res['items_sha256'] = {t: hashlib.sha256(open(f'{R}/items_{t}.json', 'rb').read()).hexdigest() for t in TAGS}
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps(res['rates'], indent=0)); print(json.dumps({a: {k: (round(v['d'], 4), round(v['lo'], 4), round(v['hi'], 4), v['resolved'], v['disc_a_only'], v['disc_b_only']) for k, v in d.items()} for a, d in res['vs_ref'].items()}, indent=0))
if 'additivity' in res: print(json.dumps(res['additivity'], indent=0))
print(json.dumps({oc: {c: (v['correct'], v['resolved_pairs']) for c, v in s.items()} for oc, s in score.items()})); print(json.dumps(qual))
