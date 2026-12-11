"""E-0094 exec_11 finalizer = exec_8 finalizer + tier T24c + deployment-peak column + 3-tier C-0161 (CPU only). Reads results/math/*.jsonl (rows scored by run94 with E-0074 mathscore.score_ids) and
results/picks/*.json; writes results/final/{tables.md,tiers.json}, results/examples.md, results/per_unit.jsonl, results/outputs.jsonl.
Rules A, A2, B, C of the prereg 'Decision rules'. Bootstrap: paired over items, 10,000 resamples, seed 94094; Bonferroni by the
number of comparisons of the rule in the tier (two-sided level 0.05 / m). Run: python3 code/final94x.py  (cwd = project root)."""
import json, os, collections, statistics
import numpy as np
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0094'; R = f'{E}/results'; GiB = 2 ** 30
os.makedirs(f'{R}/final', exist_ok=True)
TIERS = {'T1': ['uniform', 'knap', 'grid', 'knap_long', 'knap_short'], 'T24a': ['uniform', 'knap', 'grid', 'knap_long', 'knap_short', 'prog'], 'T24c': ['uniform', 'knap', 'grid', 'knap_long', 'knap_short']}
CAP = {'T1': 6.173, 'T24a': 18.456, 'T24c': 14.1005325}  # Q-038 tiers (GiB), cap = x1.01
NB = 10000; SEED = 94094; N = 300
def load(a):
    f = f'{R}/math/{a}.jsonl'
    if not os.path.exists(f): return None
    d = {}
    for ln in open(f):
        if ln.strip(): r = json.loads(ln); d[r['idx']] = r
    return d
D = {'fp16': load('fp16')}
for t, arms in TIERS.items():
    for a in arms: D[f'{t}_{a}'] = load(f'{t}_{a}')
cov = {k: (None if v is None else len(v)) for k, v in D.items()}
missing = [k for k, v in cov.items() if v != N]
ids = sorted(set.intersection(*[set(v) for v in D.values() if v]))
print('coverage', cov, 'common ids', len(ids), 'incomplete', missing)
def arr(k, f): return np.array([f(D[k][i]) for i in ids], float)
acc = lambda k: arr(k, lambda r: r['correct']); capm = lambda k: arr(k, lambda r: r['hit_cap']); fin = lambda k: 1 - capm(k)
rng = np.random.default_rng(SEED); BI = rng.integers(0, len(ids), (NB, len(ids)))
def boot(x, m):  # paired difference x (per item), Bonferroni two-sided level 0.05/m; returns mean, lo, hi (points)
    s = x[BI].mean(1) * 100; a = 2.5 / m
    return x.mean() * 100, float(np.percentile(s, a)), float(np.percentile(s, 100 - a))
def pick(t, a):
    f = f'{R}/picks/{t}_{a}.json'; return json.load(open(f)) if os.path.exists(f) else None
def same_pick(t, a, b):
    pa, pb = pick(t, a), pick(t, b)
    return bool(pa and pb and json.dumps(pa['arch'], sort_keys=True) == json.dumps(pb['arch'], sort_keys=True))
md = ['# E-0094 exec_11 tables (n = %d common items; tiers T1, T24a, T24c; T24c arm 6 infeasible, exec_9)' % len(ids), '',
      'Scorer: `mathscore.score_ids` (E-0074, as finalize85 / run94 / E-0089), applied by run94 when each row was written. finished = answer emitted before the 16,384-token cap (not hit_cap). Memory claims are about the modeled budget (hybrid formula, Q-038), not an end-to-end measured peak.', '']
md += ['## Coverage (registered cells of branch (iii))', '', '| cell | items | status |', '|---|---|---|']
for k, v in cov.items(): md.append(f'| {k} | {v} | {"ok" if v == N else "MISSING / incomplete"} |')
md.append('| T24c arm 6 (prog) | - | infeasible at T24c (exec_9): not applicable, not missing |')
md.append('')
out = {'tiers': {}, 'coverage': cov, 'n': len(ids)}
per_unit = []; outputs = open(f'{R}/outputs.jsonl', 'w')
for k, d in D.items():
    if not d: continue
    t = 'fp16' if k == 'fp16' else k.split('_')[0]; a = 'fp16' if k == 'fp16' else k.split('_', 1)[1]
    for i in ids:
        r = d[i]; per_unit.append(dict(metric='acc', group=f'{t}/{a}', unit=str(i), value=float(r['correct']), by=dict(level=str(r['level']), subject=r['subject'], ftype=r['ftype'])))
        outputs.write(json.dumps({kk: r.get(kk) for kk in ('arm', 'idx', 'correct', 'ftype', 'hit_cap', 'n_tokens', 'answer', 'gold', 'margin_median', 'low_margin_frac', 'mean_lp', 'ent_mean')}) + '\n')
outputs.close()
with open(f'{R}/per_unit.jsonl', 'w') as f:
    for r in per_unit: f.write(json.dumps(r) + '\n')
# ---------- per arm summary
def tok_stats(x):
    return 'n/a' if len(x) == 0 else f'{np.mean(x):.0f} / {np.percentile(x, 50):.0f} / {np.percentile(x, 90):.0f}'
md += ['## 1. Per tier and arm: accuracy, termination, tokens', '',
       '| tier | arm | acc % | finished % | cap_open_think % | cap_after_think % | wrong_answer % | no_boxed / stop_open_think % | tokens mean/p50/p90 (finished) | tokens mean/p50/p90 (correct) |', '|---|---|---|---|---|---|---|---|---|---|']
def ftr(k, name): return 100 * np.mean([D[k][i]['ftype'] == name for i in ids])
def row(k, t, a):
    tk = arr(k, lambda r: r['n_tokens']); fm = fin(k) == 1; cm = acc(k) == 1
    md.append(f"| {t} | {a} | {100 * acc(k).mean():.1f} | {100 * fin(k).mean():.1f} | {ftr(k, 'cap_open_think'):.1f} | {ftr(k, 'cap_after_think'):.1f} | {ftr(k, 'wrong_answer'):.1f} | {ftr(k, 'no_boxed') + ftr(k, 'stop_open_think'):.1f} | {tok_stats(tk[fm])} | {tok_stats(tk[cm])} |")
row('fp16', 'fp16', 'fp16')
for t, arms in TIERS.items():
    for a in arms: row(f'{t}_{a}', t, a)
types = collections.Counter(D[k][i]['ftype'] for k in D if D[k] for i in ids); md += ['', f'ftype levels seen: {dict(types)}', '']
# ---------- by level and subject
levels = sorted({D['fp16'][i]['level'] for i in ids}); subs = sorted({D['fp16'][i]['subject'] for i in ids})
def bytab(title, factor, levs):
    md.extend([f'## {title}', '', '| tier | arm | ' + ' | '.join(f'{factor} {l} (n={sum(D["fp16"][i][factor] == l for i in ids)})' for l in levs) + ' |', '|---|---|' + '---|' * len(levs)])
    for k in D:
        if not D[k]: continue
        t = 'fp16' if k == 'fp16' else k.split('_')[0]; a = 'fp16' if k == 'fp16' else k.split('_', 1)[1]
        cells = []
        for l in levs:
            ii = [i for i in ids if D['fp16'][i][factor] == l]; cells.append(f'{100 * np.mean([D[k][i]["correct"] for i in ii]):.0f} (cap {100 * np.mean([D[k][i]["hit_cap"] for i in ii]):.0f})' if ii else '-')
        md.append(f'| {t} | {a} | ' + ' | '.join(cells) + ' |')
    md.append('')
md.append('Cells: accuracy % (cap-hit % of the same items).'); md.append('')
bytab('2. Accuracy by MATH level', 'level', levels); bytab('3. Accuracy by subject', 'subject', subs)
# ---------- decision rules
md += ['## 4. Decision rules (paired bootstrap, %d resamples, seed %d, differences in points)' % (NB, SEED), '']
verd = {}
for t, arms in TIERS.items():
    k4 = f'{t}_knap_long'
    if not (D.get(k4) and D.get(f'{t}_knap')): continue
    rivalsA = [a for a in ('uniform', 'knap', 'grid', 'prog') if a in arms]; mA = len(rivalsA)
    rivalsA2 = [a for a in ('uniform', 'knap', 'grid', 'knap_short', 'prog') if a in arms]; mA2 = len(rivalsA2)
    miss = [a for a in rivalsA2 if not D.get(f'{t}_{a}') or cov.get(f'{t}_{a}') != N]
    tie = {a: same_pick(t, 'knap_long', a) for a in rivalsA2 + ['knap_short']}
    cmpA = {}
    for a in rivalsA:
        if not D.get(f'{t}_{a}'): continue
        mean, lo, hi = boot(acc(k4) - acc(f'{t}_{a}'), mA); cmpA[a] = dict(mean=mean, lo=lo, hi=hi, tie=tie[a])
    md += [f'### {t}', '', f'Arm 4 = knap_long. Rule A: Bonferroni over m = {mA} comparisons ({rivalsA}); A2: m = {mA2} ({rivalsA2}). Identical pick to arm 4 (checked in the pick files): {tie}.', '',
           '| rule | comparison | diff pts | lower | upper | note |', '|---|---|---|---|---|---|']
    for a, c in cmpA.items(): md.append(f"| A (m={mA}) | knap_long - {a} | {c['mean']:+.1f} | {c['lo']:+.1f} | {c['hi']:+.1f} | {'identical pick: tie' if c['tie'] else ''} |")
    c2 = cmpA.get('knap')
    if c2 is None: v = 'UNRESOLVED'
    else:
        ni = all(c['lo'] > -2 for a, c in cmpA.items() if a != 'knap')
        if c2['mean'] >= 5 and c2['lo'] > 0 and ni and not any(a == 'prog' and a not in cmpA for a in rivalsA): v = 'REPLACE'
        elif c2['hi'] < 2: v = 'LOSS'
        else: v = 'UNRESOLVED'
        if v == 'REPLACE' and any(not D.get(f'{t}_{a}') for a in rivalsA): v = 'UNRESOLVED (unmeasured rival)'
    a2 = {}
    for a in rivalsA2:
        if D.get(f'{t}_{a}'): m_, lo, hi = boot(acc(k4) - acc(f'{t}_{a}'), mA2); a2[a] = dict(mean=m_, lo=lo, hi=hi, tie=tie[a])
    for a, c in a2.items(): md.append(f"| A2 (m={mA2}) | knap_long - {a} | {c['mean']:+.1f} | {c['lo']:+.1f} | {c['hi']:+.1f} | {'identical pick: tie' if c['tie'] else ''} |")
    A2 = 'UNRESOLVED (missing rival: %s)' % miss if miss else ('BEATS FAMILY' if all(c['lo'] > 0 for c in a2.values()) else 'does not beat family')
    B = None
    if D.get(f'{t}_knap_short'):
        m_, lo, hi = boot(acc(k4) - acc(f'{t}_knap_short'), 1)
        B = dict(mean=m_, lo=lo, hi=hi, tie=tie['knap_short'], verdict='full-trace recipe better' if (m_ >= 3 and lo > 0) else ('prefix recipe suffices' if hi < 2 else 'unresolved'))
        md.append(f"| B (m=1, 95%) | knap_long - knap_short | {m_:+.1f} | {lo:+.1f} | {hi:+.1f} | {B['verdict']}{'; identical pick: tie' if tie['knap_short'] else ''} |")
    md += ['', f'**Rule A at {t}: {v}.  A2: {A2}.  B: {B and B["verdict"]}.**', '']
    # unadjusted 95% interval vs knap for reference
    m_, lo, hi = boot(acc(k4) - acc(f'{t}_knap'), 1); md += [f'(Reference, unadjusted 95% for knap_long - knap: {m_:+.1f} [{lo:+.1f}, {hi:+.1f}].)', '']
    # ---------- C transitions vs arm 2 for every arm
    md += [f'Rule C / transitions vs knap at {t} (items; fin = finished before the cap):', '', '| arm | net gain pts | cap->correct | correct->cap | wrong->correct (both fin) | correct->wrong (both fin) | cap->wrong(fin) | wrong(fin)->cap | both correct | both wrong/cap | termination share |', '|---|---|---|---|---|---|---|---|---|---|---|']
    Ctab = {}
    for a in arms:
        if a == 'knap' or not D.get(f'{t}_{a}'): continue
        x, y = D[f'{t}_{a}'], D[f'{t}_knap']
        c2c = sum(x[i]['correct'] and y[i]['hit_cap'] for i in ids); cc2 = sum(y[i]['correct'] and x[i]['hit_cap'] for i in ids)
        w2c = sum(x[i]['correct'] and not y[i]['correct'] and not y[i]['hit_cap'] for i in ids); c2w = sum(y[i]['correct'] and not x[i]['correct'] and not x[i]['hit_cap'] for i in ids)
        c2wf = sum(x[i]['correct'] is False and not x[i]['hit_cap'] and y[i]['hit_cap'] for i in ids); wf2c = sum(y[i]['correct'] is False and not y[i]['hit_cap'] and x[i]['hit_cap'] for i in ids)
        bc = sum(x[i]['correct'] and y[i]['correct'] for i in ids); bw = len(ids) - bc - c2c - cc2 - w2c - c2w - c2wf - wf2c
        net = (c2c + w2c - cc2 - c2w + c2wf * 0 - 0)  # items: correct gains minus losses (cap->wrong and wrong->cap do not change the correct count)
        net = sum(x[i]['correct'] for i in ids) - sum(y[i]['correct'] for i in ids)
        term = (c2c - cc2); share = None if net <= 0 else term / net
        Ctab[a] = dict(net_items=net, c2c=c2c, cc2=cc2, w2c=w2c, c2w=c2w, termination_share=share, termination_flag=bool(net > 0 and term >= net / 2))
        md.append(f"| {a} | {100 * net / len(ids):+.1f} | {c2c} | {cc2} | {w2c} | {c2w} | {c2wf} | {wf2c} | {bc} | {bw} | {'-' if share is None else f'{share:.2f}'}{' (termination)' if Ctab[a]['termination_flag'] else ''} |")
    md.append('')
    out['tiers'][t] = dict(A=v, A2=A2, B=B, cmpA=cmpA, cmpA2=a2, C=Ctab, ties=tie)
    verd[t] = v
# ---------- C-0161 (prereg rule A over all decision tiers; branch-(iii)-only status next to it)
def c0161_of(vs):
    if any(v.startswith('REPLACE') for v in vs.values()) and not any(v == 'LOSS' for v in vs.values()): return 'supported'
    if vs and all(v == 'LOSS' for v in vs.values()): return 'killed'
    return 'held'
c0161 = c0161_of(verd); c0161_iii = c0161_of({t: v for t, v in verd.items() if t in ('T1', 'T24a')})
out['A_by_tier'] = verd; out['C-0161'] = c0161; out['C-0161_branch_iii_only'] = c0161_iii
md += ['## 5. C-0161 status (rule A)', '', f'Per tier: {verd}. **C-0161 over the three decision tiers (T1, T24a, T24c): {c0161}.** Branch-(iii)-only (T1, T24a): {c0161_iii}. (supported = REPLACE at >= 1 tier and LOSS at none; killed = LOSS at every decision tier; else held.)', '']
# ---------- memory
arms_j = {}
for ln in open(f'{R}/math/arms.jsonl'):
    r = json.loads(ln); arms_j[r['arm']] = r
md += ['## 6. Memory: modeled deployed bytes (Q-038 function `picks94.deployed`; arm 6 with the Q-039 extra) vs tier x 1.01, and measured peak', '',
       '| tier | arm | modeled deployed GiB | tier GiB | cap (x1.01) GiB | over tier % | fits cap | measured peak GiB (max_memory_allocated, includes the engine\'s resident weights; not the registered hybrid number) | deployment peak alloc GiB (engine94dep, exec_10) | slack to cap | fits (alloc) |', '|---|---|---|---|---|---|---|---|---|---|---|']
DEP = {r['pick']: r for r in json.load(open(f'{R}/dep/table.json'))}
for t, arms in TIERS.items():
    for a in arms:
        p = pick(t, a); cap = CAP[t] * 1.01
        if a == 'prog': g = 18.612  # exec_7 table, s = 11,776 (results/probes/prog_mem_11776.json)
        else: g = p['deployed_gib'] if p else None
        pk = arms_j.get(f'{t}_{a}', {}).get('peak_gib_measured')
        md.append(f"| {t} | {a} | {g:.3f} | {CAP[t]:.3f} | {cap:.3f} | {100 * (g / CAP[t] - 1):+.2f} | {g <= cap} | {pk and round(pk, 2)} | {DEP[f'{t}_{a}']['peak_alloc']:.3f} | {DEP[f'{t}_{a}']['slack_alloc']:+.3f} | {DEP[f'{t}_{a}']['fits_alloc']} |")
md.append('')
open(f'{R}/final/tables.md', 'w').write('\n'.join(md) + '\n'); json.dump(out, open(f'{R}/final/tiers.json', 'w'), indent=1, default=str)
# ---------- examples: 5 items per tier where arm 4 and arm 2 disagree
ex = ['# E-0094 examples: items where knap_long and knap disagree on correctness (5 per tier; tail = last 600 chars of the decoded output)', '']
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
for t in TIERS:
    x, y = D.get(f'{t}_knap_long'), D.get(f'{t}_knap')
    if not (x and y): continue
    dis = [i for i in ids if x[i]['correct'] != y[i]['correct']]
    rs = np.random.default_rng(SEED + 1); pick_i = sorted(rs.choice(dis, min(5, len(dis)), replace=False).tolist()) if dis else []
    ex += [f'## {t}: {len(dis)} disagreements of {len(ids)} (knap_long correct only: {sum(x[i]["correct"] for i in dis)}, knap correct only: {sum(y[i]["correct"] for i in dis)}); shown idx {pick_i} (seeded random choice)', '']
    for i in pick_i:
        ex.append(f"### idx {i} (level {x[i]['level']}, {x[i]['subject']}, gold `{x[i]['gold']}`)")
        for nm, r in (('knap_long', x[i]), ('knap', y[i])):
            tail = tok.decode(r['gen_ids'][-200:], skip_special_tokens=False)[-600:]
            ex += [f"- **{nm}**: correct {r['correct']}, ftype {r['ftype']}, tokens {r['n_tokens']}, answer `{r['answer']}`, median margin {r.get('margin_median', float('nan')):.2f}, low-margin frac {r.get('low_margin_frac', float('nan')):.3f}, mean logprob {r.get('mean_lp', float('nan')):.3f}, entropy {r.get('ent_mean', float('nan')):.3f}", '  ```', '  ' + tail.replace('\n', '\n  '), '  ```']
        ex.append('')
open(f'{R}/examples.md', 'w').write('\n'.join(ex) + '\n')
print('\n'.join(md))
