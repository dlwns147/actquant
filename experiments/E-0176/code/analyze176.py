"""E-0176 p1 analysis (frozen in LOCK176.json). Input: scored rows (score176.py) of arms a1..a4. numpy only.
Arms: a1 = DB7 state / K3 KV, a2 = fp32 state / K3 KV, a3 = DB7 state / bf16 KV, a4 = A0 = fp32 state / bf16 KV.
Unit = item (mean over the two seeds of the row indicator); inference = item-clustered bootstrap (B=4000, rng 176) with a sup-t simultaneous 95% band over the family {6 contrasts x {cap rate, accuracy}} per (task, stratum).
Contrasts (cap rate and accuracy; difference = first minus second):
  state@K3 = a1-a2   state@bf16 = a3-a4   KV@DB7 = a1-a3   KV@fp32 = a2-a4   interaction = (a1-a2)-(a3-a4)   joint = a1-a4
Strata: all, and reference-length bins from arm a4 seed s1 (the unquantised-cache reference run; fixed before the compressed arms are read): <4K, 4-8K, 8-12K, 12-16K, capped (n_gen = 16384, no stop).
Transition tables per contrast on (item, seed) rows over the states {correct, wrong (finished), cap_open (no </think>), cap_post}; the five requested transitions are reported as named cells.
Prediction check (registered in the prompt): state@K3 cap-rate effect / joint cap-rate gap > 0.5 (interval on the ratio from the same bootstrap).
usage: python analyze176.py scored.jsonl out_prefix"""
import json, sys, collections
import numpy as np
f, pre = sys.argv[1:3]; R = [json.loads(l) for l in open(f) if l.strip()]
ARMS = ['a1', 'a2', 'a3', 'a4']; B = 4000; rng = np.random.default_rng(176)
CON = {'state@K3': ('a1', 'a2'), 'state@bf16': ('a3', 'a4'), 'KV@DB7': ('a1', 'a3'), 'KV@fp32': ('a2', 'a4'), 'interaction': None, 'joint': ('a1', 'a4')}
BINS = [('<4K', 0, 4096), ('4-8K', 4096, 8192), ('8-12K', 8192, 12288), ('12-16K', 12288, 16384), ('capped', 16384, 10 ** 9)]
def state(r): return 'correct' if r['value'] > 0 else ('wrong' if not r['hit_cap'] else ('cap_post' if r['think_closed'] else 'cap_open'))
def build(task):
    d = collections.defaultdict(dict)
    for r in R:
        if r['task'] == task: d[r['id']][(r['arm'], r['seed'])] = r
    seeds = sorted({s for v in d.values() for (_, s) in v}); ids = sorted(i for i, v in d.items() if all((a, s) in v for a in ARMS for s in seeds))
    return d, seeds, ids
def mat(d, seeds, ids, key):
    return {a: np.array([[float(key(d[i][(a, s)])) for s in seeds] for i in ids]).mean(1) for a in ARMS}
def eff(m, c, ix=None):
    g = (lambda a: m[a] if ix is None else m[a][ix]); mean = lambda a: g(a).mean(0) if ix is None else g(a).mean()
    if c == 'interaction': return (mean('a1') - mean('a2')) - (mean('a3') - mean('a4'))
    x, y = CON[c]; return mean(x) - mean(y)
def band(m1, m2, ids_ix):
    """m1: cap-rate item means, m2: accuracy item means; returns {metric:{contrast:(est,lo,hi)}}, crit"""
    n = len(ids_ix); names = [(k, c) for k in (0, 1) for c in CON]; ms = (m1, m2)
    sub = lambda m: {a: m[a][ids_ix] for a in ARMS}
    est = np.array([eff(sub(ms[k]), c) for k, c in names]); bs = np.empty((B, len(names)))
    for b in range(B):
        ix = rng.integers(0, n, n); bs[b] = [eff({a: sub(ms[k])[a][ix] for a in ARMS}, c) for k, c in names]
    se = bs.std(0, ddof=1); se = np.where(se == 0, 1e-12, se); t = np.abs((bs - est) / se).max(1); crit = float(np.quantile(t, 0.95))
    res = {'cap': {}, 'acc': {}}
    for j, (k, c) in enumerate(names): res['cap' if k == 0 else 'acc'][c] = (float(est[j]), float(est[j] - crit * se[j]), float(est[j] + crit * se[j]))
    # prediction ratio state@K3 / joint on cap rate (paired bootstrap, items resampled)
    jn = names.index((0, 'joint')); sk = names.index((0, 'state@K3')); ok = np.abs(bs[:, jn]) > 1e-9; ratio = bs[ok, sk] / bs[ok, jn]
    res['ratio_state_K3_over_joint_cap'] = dict(est=float(est[sk] / est[jn]) if abs(est[jn]) > 1e-9 else None, lo=float(np.quantile(ratio, .025)) if len(ratio) else None, hi=float(np.quantile(ratio, .975)) if len(ratio) else None, boot_valid=int(ok.sum()))
    return res, crit
def trans(d, seeds, ids, a, b):
    T = collections.Counter()
    for i in ids:
        for s in seeds: T[(state(d[i][(a, s)]), state(d[i][(b, s)]))] += 1
    return T
out = {}; md = []
for task in ('math', 'zebra'):
    d, seeds, ids = build(task)
    if not ids: continue
    mc = mat(d, seeds, ids, lambda r: r['hit_cap']); ma = mat(d, seeds, ids, lambda r: r['value'])
    ref = np.array([d[i][('a4', seeds[0])]['n_gen'] for i in ids]); refcap = np.array([d[i][('a4', seeds[0])]['hit_cap'] for i in ids])
    strata = {'all': np.arange(len(ids))}
    for nm, lo, hi in BINS:
        sel = np.where(refcap if nm == 'capped' else (~refcap & (ref >= lo) & (ref < hi)))[0]
        if len(sel) >= 8: strata[nm] = sel
    out[task] = dict(n_items=len(ids), seeds=seeds, strata={})
    md.append(f'\n## {task}: {len(ids)} items x {len(seeds)} seeds x 4 arms\n')
    md.append('| stratum | n | arm | cap rate | accuracy | cap_open | cap_post |\n|---|---|---|---|---|---|---|')
    for nm, ix in strata.items():
        res, crit = band(mc, ma, ix); out[task]['strata'][nm] = dict(n=len(ix), crit=crit, **res, arms={})
        for a in ARMS:
            rows = [d[ids[j]][(a, s)] for j in ix for s in seeds]; so = collections.Counter(state(r) for r in rows); n = len(rows)
            out[task]['strata'][nm]['arms'][a] = dict(cap=mc[a][ix].mean(), acc=ma[a][ix].mean(), states=dict(so))
            md.append(f'| {nm} | {len(ix)} | {a} | {mc[a][ix].mean():.4f} | {ma[a][ix].mean():.4f} | {so["cap_open"] / n:.4f} | {so["cap_post"] / n:.4f} |')
    md.append(f'\n### {task}: contrasts (est [simultaneous 95%]), difference = first - second\n')
    md.append('| stratum | n | contrast | cap rate | accuracy |\n|---|---|---|---|---|')
    for nm, ix in strata.items():
        r = out[task]['strata'][nm]
        for c in CON: md.append(f'| {nm} | {len(ix)} | {c} | {r["cap"][c][0]:+.4f} [{r["cap"][c][1]:+.4f}, {r["cap"][c][2]:+.4f}] | {r["acc"][c][0]:+.4f} [{r["acc"][c][1]:+.4f}, {r["acc"][c][2]:+.4f}] |')
        q = r['ratio_state_K3_over_joint_cap']; md.append(f'| {nm} | {len(ix)} | state@K3 / joint (cap) | {q["est"]} [{q["lo"]}, {q["hi"]}] (valid boots {q["boot_valid"]}) | |')
    md.append(f'\n### {task}: transitions (item x seed rows; first arm -> second arm)\n')
    md.append('| contrast | capped->correct | capped->wrong | correct->capped | correct->wrong | wrong->correct | open->open | open->post | post->open | post->post | n |\n|---|---|---|---|---|---|---|---|---|---|---|')
    out[task]['transitions'] = {}
    for c, p in CON.items():
        if p is None: continue
        T = trans(d, seeds, ids, *p); cp = lambda x, y: T[(x, y)]
        cc = sum(T[(c0, 'correct')] for c0 in ('cap_open', 'cap_post')); cw = sum(T[(c0, 'wrong')] for c0 in ('cap_open', 'cap_post')); kc = sum(T[('correct', c1)] for c1 in ('cap_open', 'cap_post'))
        out[task]['transitions'][c] = {f'{k[0]}->{k[1]}': v for k, v in T.items()}
        md.append(f'| {c} ({p[0]}->{p[1]}) | {cc} | {cw} | {kc} | {T[("correct", "wrong")]} | {T[("wrong", "correct")]} | {cp("cap_open", "cap_open")} | {cp("cap_open", "cap_post")} | {cp("cap_post", "cap_open")} | {cp("cap_post", "cap_post")} | {sum(T.values())} |')
    md.append(f'\n### {task}: repetition onset (first repeated 64-gram) of capped rows\n\n| arm | capped rows | with a repeated 64-gram | median onset | median n_gen of rows with onset |\n|---|---|---|---|---|')
    out[task]['rep'] = {}
    for a in ARMS:
        cr = [r for i in ids for s in seeds for r in [d[i][(a, s)]] if r['hit_cap']]; on = [r['rep_onset'] for r in cr if r['rep_onset'] is not None]
        out[task]['rep'][a] = dict(capped=len(cr), with_onset=len(on), median_onset=float(np.median(on)) if on else None)
        md.append(f'| {a} | {len(cr)} | {len(on)} | {np.median(on) if on else "-"} | {np.median([r["n_gen"] for r in cr if r["rep_onset"] is not None]) if on else "-"} |')
json.dump(out, open(pre + '.json', 'w'), indent=1, default=float); open(pre + '.md', 'w').write('\n'.join(md)); print('\n'.join(md[:30]))
