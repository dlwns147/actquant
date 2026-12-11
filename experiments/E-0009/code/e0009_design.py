"""E-0009 CPU stage: coverage gate on the archive + five independent arms, independent inventories at 5.155 / 5.762 GiB,
16 compatible permutations each, coverage / aliasing checks, known-answer checks, sealed manifest.
    python3 -u tests/rloop/e0009_design.py --out <results dir>"""
import argparse, csv, glob, hashlib, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0009_lib as L
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = '/login2-data/leesangjun/SJ/actquant/search/save/awq_table/'
ARMS = ['s0le', 'rjsdpick', 'sgappick', 'genomepick', 'cpfpick']

# ---------------- 1. coverage gate (no divergence scores or verdicts are read) ----------------
A = json.load(open(S + 'bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats'))['archive']
rows = [('archive', i, e[0], None, None) for i, e in enumerate(A)]
for arm in ARMS:
    d = glob.glob(S + f'*Qwen3-8B*t16384_{arm}')[0]
    for r in csv.DictReader(open(d + '/archs.csv')): rows.append((arm, int(r['idx']), json.loads(r['arch_json']), float(r['budget']), float(r['memory_gib'])))
mem_check, inv = [], {}
for src, i, ar, bud, rep in rows:
    m = L.gib(ar)
    if bud is None:                                    # archive config counts at the smallest budget it fits under (band width ~0.2 GiB)
        fit = [b for b in L.BUDGETS if m <= b and b - m < 0.21]; bud = fit[0] if fit else None
    else: bud = min(L.BUDGETS, key=lambda b: abs(b - bud))   # arm files label 5.560 / 6.166 as 5.559 / 6.165
    if rep is not None: mem_check.append(dict(src=src, idx=i, budget=bud, reported=rep, reconstructed=round(m, 5), rel_err=abs(m - rep) / rep))
    if bud is None: continue
    key = f'{bud:.3f}'; d = inv.setdefault(key, dict(n=0, W=[], gs={'k': {}, 'v': {}}, prune={'k': {}, 'v': {}}, ceiling_violations=0))
    d['n'] += 1; d['W'].append(L.widths(ar).tolist())
    if m > bud + 1e-9: d['ceiling_violations'] += 1
    for t in 'kv':
        for (b, g), p in zip(ar['q'][t], ar['p'][t]):
            d['gs'][t][str(g)] = d['gs'][t].get(str(g), 0) + 1; d['prune'][t][str(p)] = d['prune'][t].get(str(p), 0) + 1
cov = {}
for k, d in sorted(inv.items()):
    W = np.array(d['W'])
    freq = {L.mname(m): {str(b): int((W[:, j] == b).sum()) for b in (2, 3, 4)} for j, m in enumerate(L.MODULES)}
    byproj = {}
    for j, m in enumerate(L.MODULES):
        p = m[1] if m[0] == 'w' else m[0].upper(); byproj.setdefault(p, {2: 0, 3: 0, 4: 0})
        for b in (2, 3, 4): byproj[p][b] += int((W[:, j] == b).sum())
    cov[k] = dict(n_configs=d['n'], min_width_per_module={L.mname(m): int(W[:, j].min()) for j, m in enumerate(L.MODULES)},
                  min_over_modules_of_count_per_width={str(b): int(min((W[:, j] == b).sum() for j in range(W.shape[1]))) for b in (2, 3, 4)},
                  freq_by_projection={p: {str(b): v for b, v in c.items()} for p, c in byproj.items()}, freq_by_module=freq,
                  group_size_freq=d['gs'], prune_freq=d['prune'], ceiling_violations=d['ceiling_violations'])
worst = max(x['rel_err'] for x in mem_check)
json.dump(dict(memory_check=dict(n=len(mem_check), max_rel_err=worst, pass_=worst <= 0.005, rows=mem_check), coverage=cov), open(f'{a.out}/coverage_gate.json', 'w'), indent=1)
print(f'[gate] memory reconstruction: {len(mem_check)} reported rows, max rel err {worst:.2e} (pass {worst <= 0.005})', flush=True)
for k, c in cov.items(): print(f'[gate] budget {k}: {c["n_configs"]} configs, ceiling violations {c["ceiling_violations"]}, min count per width over modules {c["min_over_modules_of_count_per_width"]}', flush=True)

# ---------------- 2. independent inventories + compatible permutations ----------------
PLAN = {'5.155': dict(budget=5.155, inv_seed={'disc': 9101, 'hold': 9102}, perm_seed={'disc': 9201, 'hold': 9202}),
        '5.762': dict(budget=5.762, inv_seed={'disc': 9103, 'hold': 9104}, perm_seed={'disc': 9203, 'hold': 9204})}
s0 = {r['budget']: json.loads(r['arch_json']) for r in csv.DictReader(open(glob.glob(S + '*Qwen3-8B*t16384_s0le')[0] + '/archs.csv'))}
manifest = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), generator='tests/rule_probe.py semantic generator (lexicon tests/rule_lexicon.py), reimplemented verbatim in tests/rloop/e0009_probe.py',
                episodes={'disc': dict(seed=2000, n_ep=32, rng='default_rng(seed*100+e+50)'), 'hold': dict(seed=2001, n_ep=32, rng='default_rng(seed*100+e+50)')},
                budgets={}, configs=[])
for bk, P in PLAN.items():
    invs, Ws, att = {}, {}, {}
    for sp in ('disc', 'hold'):
        invs[sp], info = L.gen_inventory(P['inv_seed'][sp], P['budget']); invs[sp + '_info'] = info
    for sp in ('disc', 'hold'): Ws[sp] = L.permutations(invs[sp], P['perm_seed'][sp])
    att = {}
    for rnd in range(4):                               # alternate repairs until neither split has aliased eligible pairs
        for sp, ot in (('disc', 'hold'), ('hold', 'disc')):
            fn = (lambda W, ot=ot, sp=sp: L.eligible(W, Ws[ot]) if sp == 'disc' else L.eligible(Ws[ot], W))
            n0 = len(L.alias_pairs_fast(Ws[sp], fn(Ws[sp])))
            Ws[sp], steps, left = L.dealias(invs[sp], Ws[sp], fn, P['perm_seed'][sp] + 77 + rnd)
            att[f'{sp}_round{rnd}'] = dict(aliased_before=n0, swap_steps=steps, aliased_after=len(left))
        el = L.eligible(Ws['disc'], Ws['hold']); bad = L.aliased(Ws['disc'], el) + L.aliased(Ws['hold'], el)
        print(f'[design] {bk}: de-aliasing round {rnd}: {att}; eligible {len(el)}, aliased pairs left {len(bad)}', flush=True)
        if not bad: break
    assert len(el) > 0 and not bad, (bk, len(el), bad)
    mems = {sp: [L.gib(L.apply_widths(invs[sp], w)) for w in Ws[sp]] for sp in ('disc', 'hold')}
    for sp in ('disc', 'hold'):
        assert max(mems[sp]) - min(mems[sp]) < 1e-9 and max(mems[sp]) <= P['budget'], (bk, sp, mems[sp])
        base = L.widths(invs[sp]); cl = L.classes(invs[sp])
        for idx in cl.values():                                    # class multisets preserved
            for w in Ws[sp]: assert sorted(w[idx]) == sorted(base[idx])
        assert not any((w == L.widths(s0[f'{P["budget"]:.3f}'])).all() for w in Ws[sp])
    mean_bits = {sp: {t: float(np.mean([invs[sp]['q']['w'][l] for l in L.LIN])) if t == 'w' else float(np.mean([x[0] for x in invs[sp]['q'][t]])) for t in 'wkv'} for sp in ('disc', 'hold')}
    nb = {sp: {t: int(sum(1 for m in el if L.MODULES[m][0] == t)) for t in 'wkv'} for sp in ['eligible']}
    manifest['budgets'][bk] = dict(budget=P['budget'], inventory_seeds=P['inv_seed'], perm_seeds=P['perm_seed'],
                                   regeneration_attempts=att, eligible_modules=[int(x) for x in el], eligible_by_type=nb['eligible'], memory_gib={sp: mems[sp][0] for sp in mems},
                                   inventory_info={sp: invs[sp + '_info'] for sp in ('disc', 'hold')}, mean_bits=mean_bits,
                                   n_classes={sp: len(L.classes(invs[sp])) for sp in ('disc', 'hold')})
    for sp in ('disc', 'hold'):
        for c, w in enumerate(Ws[sp]):
            ar = L.apply_widths(invs[sp], w); name = f'b{bk}_{sp}_{c:02d}'
            manifest['configs'].append(dict(name=name, budget=bk, split=sp, perm=c, arch=ar, widths=w.tolist(), mem_gib=L.gib(ar)))
    print(f'[design] {bk}: mem disc {mems["disc"][0]:.4f} hold {mems["hold"][0]:.4f} GiB; eligible {len(el)} {nb["eligible"]}; mean bits {mean_bits}', flush=True)
manifest['modules'] = [L.mname(m) for m in L.MODULES]
txt = json.dumps(manifest, sort_keys=True); manifest_sha = hashlib.sha256(txt.encode()).hexdigest()
open(f'{a.out}/manifest.json', 'w').write(txt); open(f'{a.out}/manifest.sha256', 'w').write(manifest_sha + '\n')
print(f'[design] sealed manifest sha256 {manifest_sha}', flush=True)

# ---------------- 3. known-answer checks on the sealed designs ----------------
ka = {}
for bk in PLAN:
    cf = [c for c in manifest['configs'] if c['budget'] == bk]
    Wd = np.array([c['widths'] for c in cf if c['split'] == 'disc']); Wh = np.array([c['widths'] for c in cf if c['split'] == 'hold'])
    el = np.array(manifest['budgets'][bk]['eligible_modules']); r = np.random.default_rng(77); res = []
    for t in range(3):                                            # noiseless single knee at cutoff 3, random eligible modules
        j = int(r.choice(el)); y = 5.0 * L.hinge(Wd[:, j], 3); yh = 5.0 * L.hinge(Wh[:, j], 3)
        m = L.discover(Wd, y, el); m['raw_coef'] = L.fit_raw(Wd, y, m['modules']); g1, g2, e = L.gains(Wh, yh, m)
        res.append(dict(kind='knee', planted=[j, 3], found=list(zip(m['modules'], m['cutoffs'])), recovered=(m['modules'] == [j] and m['cutoffs'] == [3]), gain_mean=g1, gain_raw=g2))
    j = int(r.choice(el)); y = -2.0 * Wd[:, j]; yh = -2.0 * Wh[:, j]              # noiseless raw-linear (damage falls with width)
    m = L.discover(Wd, y, el); m['raw_coef'] = L.fit_raw(Wd, y, m['modules']); g1, g2, e = L.gains(Wh, yh, m)
    res.append(dict(kind='raw_linear', planted=[j], found=list(zip(m['modules'], m['cutoffs'])), gain_mean=g1, gain_raw=g2, threshold_win=g2 > 1e-9))
    y = np.zeros(16); m = L.discover(Wd, y, el); m['raw_coef'] = L.fit_raw(Wd, y, m['modules']); g1, g2, e = L.gains(Wh, np.zeros(16), m)
    res.append(dict(kind='mean_only', found=list(zip(m['modules'], m['cutoffs'])), gain_mean=g1, gain_raw=g2, threshold_win=(g1 > 1e-9 and g2 > 1e-9)))
    ka[bk] = res
    for x in res: print(f'[known] {bk}: {x}', flush=True)
ok = all(x['recovered'] for v in ka.values() for x in v if x['kind'] == 'knee') and not any(x.get('threshold_win') for v in ka.values() for x in v)
json.dump(dict(known_answer=ka, pass_=ok), open(f'{a.out}/known_answer.json', 'w'), indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
print(f'[known] pass {ok}', flush=True)
