"""E-0013 (rloop iter 26, S7): frame freeze, sampler known-answer test, population counts, and draws (CPU).
  frame   : writes <out>/frame.json (legal choices, per-component byte costs, constant, budgets, N_b bounds) and runs
            KA-sampler (toy uniformity, both the exact unit-1 path and the floor-DP + exact-rejection path) and KA-memory (the frame's byte
            formula equals utils.func.get_net_info()['memory'] on the knapsack rows and on 50 random draws).
  draw    : --seed S --budget b --n n --tag T  -> <out>/draws_<T>.json: n distinct uniform draws (without replacement: a canonical duplicate
            is rejected and redrawn), each with arch, memory bytes, and the draw's proposal statistics.
    python3 -u tests/rloop/e0013_sample.py frame <out>
    python3 -u tests/rloop/e0013_sample.py draw <out> --seed 11 --budget 5.155 --n 1 --tag pilot_5.155"""
import argparse, collections, csv, hashlib, itertools, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import e0013_frame as F
ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('out'); ap.add_argument('--seed', type=int); ap.add_argument('--budget')
ap.add_argument('--n', type=int); ap.add_argument('--tag'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = F.load_cfg(); comps = F.components(cfg); const = F.const_bytes(cfg)
KN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals'
BUD = {'5.155': 7, '5.762': 13}
def knap(i): return json.loads(next(r for r in csv.DictReader(open(KN + '/archs.csv')) if r['idx'] == str(i))['arch_json'])

if a.mode == 'frame':
    from scipy.stats import chisquare
    out = {}
    # ---- KA-sampler: toy space, 4 layers, unequal option counts and costs -> unequal completion counts per first choice
    toy = [(('t',), 0, [0, 1, 2], [0, 3, 7]), (('t',), 1, [0, 1], [0, 5]), (('t',), 2, [0, 1, 2, 3], [0, 2, 4, 9]), (('t',), 3, [0, 1, 2], [1, 2, 6])]
    KA = {}
    for unit, budget in ((1, 13), (4, 13)):
        fr = F.Frame(toy, 0, budget, unit=unit)
        feas = [idx for idx in itertools.product(*[range(len(c[2])) for c in toy]) if sum(c[3][k] for c, k in zip(toy, idx)) <= budget]
        rng = np.random.default_rng(20261203 + unit); cnt = collections.Counter(); st = {}
        for _ in range(100000): cnt[tuple(fr.draw(rng, st))] += 1
        obs = np.array([cnt[f] for f in feas]); outside = sum(v for k, v in cnt.items() if k not in set(feas))
        p = float(chisquare(obs).pvalue)
        share_exact = [sum(1 for f in feas if f[0] == k) / len(feas) for k in range(3)]
        share_obs = [sum(cnt[f] for f in feas if f[0] == k) / 1e5 for k in range(3)]
        # binomial z for first-choice frequencies
        z = [abs(o - e) / math.sqrt(e * (1 - e) / 1e5) if 0 < e < 1 else 0.0 for o, e in zip(share_obs, share_exact)]
        KA[f'unit{unit}'] = dict(n_feasible=len(feas), dp_count_superset=fr.N, chi2_p=p, draws_outside_feasible=outside,
                                 first_share_exact=share_exact, first_share_obs=share_obs, first_share_z=z, acceptance=st['accepted'] / st['proposed'],
                                 ok=bool(p > 0.01 and outside == 0 and max(z) < 3.29))
        if unit == 1: KA['unit1']['dp_exact_count_ok'] = bool(round(fr.N) == len(feas))
    KA['ok'] = all(v['ok'] for k, v in KA.items() if k.startswith('unit')) and KA['unit1']['dp_exact_count_ok']
    print('[KA-sampler]', json.dumps(KA), flush=True); out['ka_sampler'] = KA
    # ---- KA-memory: frame formula == the project's get_net_info memory
    try:
        from utils.func import get_net_info
        rng = np.random.default_rng(99); chk = []
        test = [('knap7', knap(7)), ('knap13', knap(13))]
        frx = F.Frame(comps, const, F.budget_bytes('5.762'))
        for j in range(50): test.append((f'rand{j}', F.to_arch(cfg, comps, frx.draw(rng))))
        for nm, ar in test:
            ref = get_net_info(ar, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=F.NTOK, residual_length=F.RES, attn_sink=F.SINK)['memory']
            chk.append(dict(name=nm, frame=F.memory(cfg, ar), get_net_info=ref, equal=abs(F.memory(cfg, ar) - ref) < 0.5))
        out['ka_memory'] = dict(ok=all(c['equal'] for c in chk), n=len(chk), rows=chk[:4], max_abs_diff=max(abs(c['frame'] - c['get_net_info']) for c in chk))
    except ImportError as e:
        out['ka_memory'] = dict(ok=None, note=f'utils.func not importable here: {e!r}')
    print('[KA-memory]', json.dumps(out['ka_memory']), flush=True)
    # ---- frame + population bounds
    out['frame'] = dict(n_layers=F.L, w_bits=F.W_ORDER, kv_bits_group=F.KV_BITS_GS, prune=F.PRUNE, linears=cfg['linear'],
                        options_per_layer=3 ** 7 * 35 * 35, log10_product_space=36 * math.log10(3 ** 7 * 35 * 35),
                        canonical_map='identity (no two legal choices yield the same deployed tensors in the fake-quant path; see e0013_frame.py docstring)',
                        memory_formula='utils/func.py compute_memory at n_token 16384, residual 128, sink 8, think_residual 32, w group 128',
                        const_bytes=const, n_token=F.NTOK, residual=F.RES, sink=F.SINK,
                        component_costs=[dict(name=list(c[0]), layer=c[1], options=[list(o) if isinstance(o, tuple) else o for o in c[2]], bytes=c[3]) for c in comps])
    out['budgets'] = {}
    for b, ki in BUD.items():
        bb = F.budget_bytes(b); lo = F.Frame(comps, const, bb, mode='ceil'); hi = F.Frame(comps, const, bb, mode='floor')
        rng = np.random.default_rng(int(float(b) * 1000)); st = {}
        for _ in range(2000): hi.draw(rng, st)
        acc = st['accepted'] / st['proposed']
        out['budgets'][b] = dict(budget_bytes=bb, unit_bytes=hi.unit, N_lower_ceil_dp=lo.N, N_upper_floor_dp=hi.N, log10_N_upper=math.log10(hi.N),
                                 acceptance_2000=acc, N_estimate=hi.N * acc, knapsack_idx=ki, knapsack_bytes=F.memory(cfg, knap(ki)),
                                 knapsack_feasible=F.memory(cfg, knap(ki)) <= bb)
        print('[frame]', b, json.dumps({k: v for k, v in out['budgets'][b].items()}), flush=True)
    s = json.dumps(out, sort_keys=True); out['sha256_of_content'] = hashlib.sha256(s.encode()).hexdigest()
    json.dump(out, open(os.path.join(a.out, 'frame.json'), 'w'), indent=0)
    ok = KA['ok'] and out['ka_memory'].get('ok') is not False and all(v['knapsack_feasible'] for v in out['budgets'].values())
    print('[frame] ALL OK' if ok else '[frame] FAILURE', flush=True); sys.exit(0 if ok else 1)

if a.mode == 'draw':
    bb = F.budget_bytes(a.budget); fr = F.Frame(comps, const, bb); rng = np.random.default_rng(a.seed); st = {}
    seen, draws, dup = set(), [], 0
    while len(draws) < a.n:
        idx = fr.draw(rng, st); ar = F.to_arch(cfg, comps, idx); k = F.arch_key(ar)
        if k in seen: dup += 1; continue
        seen.add(k); mem = F.memory(cfg, ar); assert mem <= bb
        draws.append(dict(name=f'{a.tag}_{len(draws):02d}', arch=ar, memory_bytes=mem, budget=a.budget, key=k))
    json.dump(dict(seed=a.seed, budget=a.budget, budget_bytes=bb, n=a.n, duplicates_rejected=dup, proposal=st, draws=draws),
              open(os.path.join(a.out, f'draws_{a.tag}.json'), 'w'), indent=0)
    json.dump([dict(name=d['name'], arch=d['arch']) for d in draws], open(os.path.join(a.out, f'cfgs_{a.tag}.json'), 'w'))
    print(f'[draw] {a.tag}: {len(draws)} draws, duplicates rejected {dup}, proposals {st}', flush=True)
