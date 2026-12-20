"""E-0176 p1 analysis (frozen in LOCK176.json). Input: scored rows (score176.py) of arms a1..a4. numpy only.
Arms: a1 = DB7 state / K3 KV, a2 = fp32 state / K3 KV, a3 = DB7 state / bf16 KV, a4 = A0 = fp32 state / bf16 KV.
Unit = item (mean over the two seeds of the row indicator); inference = item-clustered bootstrap (B=4000, rng 176) with a sup-t simultaneous 95% band over the family {6 contrasts x {cap rate, accuracy}} per (task, stratum).
Contrasts (cap rate and accuracy; difference = first minus second):
  state@K3 = a1-a2   state@bf16 = a3-a4   KV@DB7 = a1-a3   KV@fp32 = a2-a4   interaction = (a1-a2)-(a3-a4)   joint = a1-a4
Strata (p2, review F2): 'all' (both seeds) and reference-length bins <4K, 4-8K, 8-12K, 12-16K, capped from arm a4 of ONE seed (defining seed) with every contrast estimated on the OTHER seed's rows only, in both directions (def s162001 -> est s162002, def s162002 -> est s162001); items are the cluster unit; the two directions are reported separately (no pooling).
Metrics (p2, F3): cap rate, accuracy, and cap-without-gold rate (capped and no boxed/valid gold answer anywhere in the text, score176 gold_present); the family is {6 contrasts x 3 metrics} per (task, stratum).
Decision cells (p2, F6, frozen): the decision rests on the KV-only cells (KV@DB7, KV@fp32) and the interaction, cap rate; each is printed with its simultaneous interval and minimum detectable effect MDE = (crit + 0.8416) * se (80 % power at the simultaneous level); an interval that contains 0 is read as 'unresolved at MDE x', never as 'no KV effect'. The state@K3 branch is already decided by randomised interventions on file (E-0169 p5 cap_table, E-0170 fin) and does not carry the decision.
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
def gstate(r): return 'correct' if r['value'] > 0 else ('wrong' if not r['hit_cap'] else ('cap_gold' if r.get('gold_present') else 'cap_nogold'))
def build(task):
    d = collections.defaultdict(dict)
    for r in R:
        if r['task'] == task: d[r['id']][(r['arm'], r['seed'])] = r
    seeds = sorted({s for v in d.values() for (_, s) in v}); ids = sorted(i for i, v in d.items() if all((a, s) in v for a in ARMS for s in seeds))
    return d, seeds, ids
def mat(d, seeds, ids, key):  # seeds: the seeds used for the estimate
    return {a: np.array([[float(key(d[i][(a, s)])) for s in seeds] for i in ids]).mean(1) for a in ARMS}
def eff(m, c, ix=None):
    g = (lambda a: m[a] if ix is None else m[a][ix]); mean = lambda a: g(a).mean(0) if ix is None else g(a).mean()
    if c == 'interaction': return (mean('a1') - mean('a2')) - (mean('a3') - mean('a4'))
    x, y = CON[c]; return mean(x) - mean(y)
def band(m1, m2, ids_ix, m3):
    """m1: cap-rate item means, m2: accuracy item means; returns {metric:{contrast:(est,lo,hi)}}, crit"""
    n = len(ids_ix); names = [(k, c) for k in (0, 1, 2) for c in CON]; ms = (m1, m2, m3)
    sub = lambda m: {a: m[a][ids_ix] for a in ARMS}
    est = np.array([eff(sub(ms[k]), c) for k, c in names]); bs = np.empty((B, len(names)))
    for b in range(B):
        ix = rng.integers(0, n, n); bs[b] = [eff({a: sub(ms[k])[a][ix] for a in ARMS}, c) for k, c in names]
    se = bs.std(0, ddof=1); se = np.where(se == 0, 1e-12, se); t = np.abs((bs - est) / se).max(1); crit = float(np.quantile(t, 0.95))
    res = {'cap': {}, 'acc': {}, 'cng': {}, 'mde_cap': {}}
    for j, (k, c) in enumerate(names):
        res[('cap', 'acc', 'cng')[k]][c] = (float(est[j]), float(est[j] - crit * se[j]), float(est[j] + crit * se[j]))
        if k == 0: res['mde_cap'][c] = float((crit + 0.8416) * se[j])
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
def gtrans(d, seeds, ids, a, b):
    T = collections.Counter()
    for i in ids:
        for s in seeds: T[(gstate(d[i][(a, s)]), gstate(d[i][(b, s)]))] += 1
    return T
def verdict(est, lo, hi, mde):
    return ('resolved, sign ' + ('+' if est > 0 else '-')) if (lo > 0 or hi < 0) else f'UNRESOLVED (interval contains 0; MDE {mde * 100:.1f} pp) - not read as no effect'
out = {}; md = []
for task in ('math', 'zebra'):
    d, seeds, ids = build(task)
    if not ids: continue
    sm = lambda ss, key: mat(d, ss, ids, key)
    keys = dict(cap=lambda r: r['hit_cap'], acc=lambda r: r['value'], cng=lambda r: r['hit_cap'] and not r.get('gold_present'))
    strata = {'all': (np.arange(len(ids)), seeds, 'all')}
    if len(seeds) >= 2:
        for sd, se_ in ((seeds[0], seeds[1]), (seeds[1], seeds[0])):
            ref = np.array([d[i][('a4', sd)]['n_gen'] for i in ids]); refcap = np.array([d[i][('a4', sd)]['hit_cap'] for i in ids])
            for nm, lo, hi in BINS:
                sel = np.where(refcap if nm == 'capped' else (~refcap & (ref >= lo) & (ref < hi)))[0]
                if len(sel) >= 8: strata[f'{nm} [def {sd} -> est {se_}]'] = (sel, [se_], nm)
    out[task] = dict(n_items=len(ids), seeds=seeds, strata={})
    md.append(f'\n## {task}: {len(ids)} items x {len(seeds)} seeds x 4 arms\n')
    md.append('| stratum | n | arm | cap rate | accuracy | cap no gold | cap_open | cap_post | cap with gold (share of caps) |\n|---|---|---|---|---|---|---|---|---|')
    cache = {}
    for nm, (ix, ss, _) in strata.items():
        k = tuple(ss)
        if k not in cache: cache[k] = {m: sm(list(ss), f) for m, f in keys.items()}
        M3 = cache[k]; res, crit = band(M3['cap'], M3['acc'], ix, M3['cng']); out[task]['strata'][nm] = dict(n=len(ix), seeds_est=list(ss), crit=crit, **res, arms={})
        for a in ARMS:
            rows = [d[ids[j]][(a, s)] for j in ix for s in ss]; so = collections.Counter(state(r) for r in rows); n = len(rows); sg = collections.Counter(gstate(r) for r in rows)
            ncap = so['cap_open'] + so['cap_post']
            out[task]['strata'][nm]['arms'][a] = dict(cap=M3['cap'][a][ix].mean(), acc=M3['acc'][a][ix].mean(), cng=M3['cng'][a][ix].mean(), states=dict(so), gstates=dict(sg))
            md.append(f'| {nm} | {len(ix)} | {a} | {M3["cap"][a][ix].mean():.4f} | {M3["acc"][a][ix].mean():.4f} | {M3["cng"][a][ix].mean():.4f} | {so["cap_open"] / n:.4f} | {so["cap_post"] / n:.4f} | {sg["cap_gold"]}/{ncap} |')
    md.append(f'\n### {task}: contrasts (est [simultaneous 95%]; difference = first - second; cap-rate MDE at 80 % power)\n')
    md.append('| stratum | n | contrast | cap rate | MDE cap | accuracy | cap-without-gold |\n|---|---|---|---|---|---|---|')
    for nm, (ix, ss, _) in strata.items():
        r = out[task]['strata'][nm]; f = lambda m, c: f'{r[m][c][0]:+.4f} [{r[m][c][1]:+.4f}, {r[m][c][2]:+.4f}]'
        for c in CON: md.append(f'| {nm} | {len(ix)} | {c} | {f("cap", c)} | {r["mde_cap"][c]:.4f} | {f("acc", c)} | {f("cng", c)} |')
        q = r['ratio_state_K3_over_joint_cap']; md.append(f'| {nm} | {len(ix)} | state@K3 / joint (cap) | {q["est"]} [{q["lo"]}, {q["hi"]}] (valid boots {q["boot_valid"]}) | | | |')
    # F6: frozen decision cells
    md.append(f'\n### {task}: DECISION CELLS (frozen: KV-only and interaction, cap rate, stratum all)\n')
    ra = out[task]['strata']['all']
    out[task]['decision'] = {}
    for c in ('KV@DB7', 'KV@fp32', 'interaction'):
        e, lo, hi = ra['cap'][c]; v = verdict(e, lo, hi, ra['mde_cap'][c]); out[task]['decision'][c] = v
        md.append(f'- {c}: cap-rate effect {e:+.4f} [{lo:+.4f}, {hi:+.4f}], MDE {ra["mde_cap"][c]:.4f} -> {v}')
    md.append('\nThe state@K3 / state@bf16 / joint cells are context: state@K3 is already decided by randomised interventions on file. A KV effect smaller than the MDE is unresolved, not absent. No additive attribution where the interaction is resolved.')
    md.append(f'\n### {task}: transitions (item x seed rows, both seeds; first arm -> second arm)\n')
    md.append('| contrast | capped->correct | capped->wrong | correct->capped | correct->wrong | wrong->correct | open->open | open->post | post->open | post->post | n |\n|---|---|---|---|---|---|---|---|---|---|---|')
    out[task]['transitions'] = {}
    for c, p in CON.items():
        if p is None: continue
        T = trans(d, seeds, ids, *p); cp = lambda x, y: T[(x, y)]
        cc = sum(T[(c0, 'correct')] for c0 in ('cap_open', 'cap_post')); cw = sum(T[(c0, 'wrong')] for c0 in ('cap_open', 'cap_post')); kc = sum(T[('correct', c1)] for c1 in ('cap_open', 'cap_post'))
        out[task]['transitions'][c] = {f'{k[0]}->{k[1]}': v for k, v in T.items()}
        md.append(f'| {c} ({p[0]}->{p[1]}) | {cc} | {cw} | {kc} | {T[("correct", "wrong")]} | {T[("wrong", "correct")]} | {cp("cap_open", "cap_open")} | {cp("cap_open", "cap_post")} | {cp("cap_post", "cap_open")} | {cp("cap_post", "cap_post")} | {sum(T.values())} |')
    md.append(f'\n### {task}: gold-boxed-before-cap transitions (F3): first-arm state -> second-arm state; states correct / wrong (finished) / cap_gold (capped, gold answer present in text) / cap_nogold\n')
    GS = ['correct', 'wrong', 'cap_gold', 'cap_nogold']
    md.append('| contrast | first-arm state | ' + ' | '.join('-> ' + g for g in GS) + ' | n |\n|---|---|' + '---|' * (len(GS) + 1))
    out[task]['gtransitions'] = {}
    for c, p in CON.items():
        if p is None: continue
        T = gtrans(d, seeds, ids, *p); out[task]['gtransitions'][c] = {f'{k[0]}->{k[1]}': v for k, v in T.items()}
        for g0 in GS:
            n0 = sum(T[(g0, g1)] for g1 in GS)
            if n0: md.append(f'| {c} ({p[0]}->{p[1]}) | {g0} | ' + ' | '.join(str(T[(g0, g1)]) for g1 in GS) + f' | {n0} |')
    md.append(f'\n### {task}: repetition onset (first repeated 64-gram) of capped rows\n\n| arm | capped rows | with a repeated 64-gram | median onset | median n_gen of rows with onset |\n|---|---|---|---|---|')
    out[task]['rep'] = {}
    for a in ARMS:
        cr = [r for i in ids for s in seeds for r in [d[i][(a, s)]] if r['hit_cap']]; on = [r['rep_onset'] for r in cr if r['rep_onset'] is not None]
        out[task]['rep'][a] = dict(capped=len(cr), with_onset=len(on), median_onset=float(np.median(on)) if on else None)
        md.append(f'| {a} | {len(cr)} | {len(on)} | {np.median(on) if on else "-"} | {np.median([r["n_gen"] for r in cr if r["rep_onset"] is not None]) if on else "-"} |')
json.dump(out, open(pre + '.json', 'w'), indent=1, default=float); open(pre + '.md', 'w').write('\n'.join(md)); print('\n'.join(md[:30]))
