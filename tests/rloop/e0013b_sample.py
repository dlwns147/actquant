"""E-0022 (rloop iter 60, S7): band frame freeze + sampler known-answer tests + band draws (CPU). New file; e0013_sample.py is unchanged.
  frame : <out>/frame.json. Sanity 1 (toy band uniformity: 4 layers, 1e5 draws, chi-square p > 0.01, zero draws outside the band, at unit 1
          and unit 4), sanity 2 (float64 DP vs exact big-integer DP at a 1 MiB unit, relative 1e-9, both budgets; acceptance >= 50% at the
          16,384 B unit; frame memory mean / sd / max), KA-memory (frame bytes == utils.func.get_net_info on knap7, knap13 and 25 band draws per
          budget = 52 configurations, max |diff| 0), knapsack rows in band.
  draw  : --seed S --budget b --n n --tag T --delta_gib 0.05 -> <out>/draws_<T>.json + cfgs_<T>.json: n distinct band-uniform draws (exact
          duplicates rejected and redrawn); sanity 3: every accepted draw is in band and its bytes equal get_net_info.
    python3 -u tests/rloop/e0013b_sample.py frame <out> --delta_gib 0.05
    python3 -u tests/rloop/e0013b_sample.py draw <out> --seed 515501 --budget 5.155 --n 20 --tag band_5.155 --delta_gib 0.05"""
import argparse, collections, csv, hashlib, itertools, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import e0013_frame as F
from e0013b_frame import BandFrame, frame_memory_moments
ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('out'); ap.add_argument('--seed', type=int); ap.add_argument('--budget')
ap.add_argument('--n', type=int); ap.add_argument('--tag'); ap.add_argument('--delta_gib', type=float, default=0.05); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = F.load_cfg(); comps = F.components(cfg); const = F.const_bytes(cfg)
KN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals'
BUD = {'5.155': 7, '5.762': 13}; GIB = 2 ** 30
DELTA = int(math.floor(a.delta_gib * GIB))
def knap(i): return json.loads(next(r for r in csv.DictReader(open(KN + '/archs.csv')) if r['idx'] == str(i))['arch_json'])
def P(*x): print(*x, flush=True)
try:
    from utils.func import get_net_info
    def gni(ar): return get_net_info(ar, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=F.NTOK, residual_length=F.RES, attn_sink=F.SINK)['memory']
except ImportError as e:
    gni = None; GNI_ERR = repr(e)

if a.mode == 'frame':
    from scipy.stats import chisquare
    out = dict(delta_gib=a.delta_gib, delta_bytes=DELTA); t0 = time.time()
    # ---- sanity 1: toy band uniformity
    toy = [(('t',), 0, [0, 1, 2], [0, 3, 7]), (('t',), 1, [0, 1], [0, 5]), (('t',), 2, [0, 1, 2, 3], [0, 2, 4, 9]), (('t',), 3, [0, 1, 2], [1, 2, 6])]
    KA = {}
    for unit, budget, delta in ((1, 13, 5), (4, 13, 5)):
        fr = BandFrame(toy, 0, budget, delta, unit=unit)
        allc = list(itertools.product(*[range(len(c[2])) for c in toy]))
        feas = [i for i in allc if budget - delta <= sum(c[3][k] for c, k in zip(toy, i)) <= budget]; fs = set(feas)
        rng = np.random.default_rng(20261204 + unit); cnt = collections.Counter(); st = {}
        for _ in range(100000): cnt[tuple(fr.draw(rng, st))] += 1
        obs = np.array([cnt[f] for f in feas]); outside = sum(v for k, v in cnt.items() if k not in fs)
        p = float(chisquare(obs).pvalue)
        KA[f'unit{unit}'] = dict(band=[budget - delta, budget], n_space=len(allc), n_band=len(feas), superset_count=fr.N, chi2_p=p,
                                 draws_outside_band=int(outside), acceptance=st['accepted'] / st['proposed'], ok=bool(p > 0.01 and outside == 0))
    KA['ok'] = all(v['ok'] for v in KA.values())
    out['sanity1_toy_band'] = KA; P('[sanity1]', json.dumps(KA))
    # ---- frame memory moments (C-0078 check)
    mom = frame_memory_moments(comps, const)
    out['frame_memory'] = dict(**mom, mean_gib=mom['mean_bytes'] / GIB, sd_gib=mom['sd_bytes'] / GIB, max_gib=mom['max_bytes'] / GIB, min_gib=mom['min_bytes'] / GIB)
    P('[frame_memory]', json.dumps(out['frame_memory']))
    # ---- sanity 2 + KA-memory + bands
    S2 = {}; out['budgets'] = {}; kam = []
    if gni is not None:
        for ki in BUD.values(): kam.append(dict(name=f'knap{ki}', frame=F.memory(cfg, knap(ki)), get_net_info=gni(knap(ki))))
    for b, ki in BUD.items():
        bb = F.budget_bytes(b)
        fM = BandFrame(comps, const, bb, DELTA, unit=2 ** 20); iM = BandFrame(comps, const, bb, DELTA, unit=2 ** 20, exact_int=True)
        rel = abs(fM.N - iM.N_int) / iM.N_int
        fr = BandFrame(comps, const, bb, DELTA, unit=16384)
        rng = np.random.default_rng(int(float(b) * 1000) + 7); st = {}; mems = []
        for i in range(2000):
            idx = fr.draw(rng, st); mems.append(fr.true_bytes(idx))
            if i < 25 and gni is not None:
                ar = F.to_arch(cfg, comps, idx); kam.append(dict(name=f'band{b}_{i}', frame=F.memory(cfg, ar), get_net_info=gni(ar)))
        acc = st['accepted'] / st['proposed']; se = math.sqrt(acc * (1 - acc) / st['proposed'])
        kb = F.memory(cfg, knap(ki))
        S2[b] = dict(N_float_1MiB=fM.N, N_int_1MiB_log10=math.log10(iM.N_int), rel_diff=rel, acceptance_16KiB=acc, proposals=st, ok=bool(rel <= 1e-9 and acc >= 0.5))
        out['budgets'][b] = dict(budget_bytes=bb, band_lo_bytes=bb - DELTA, unit_bytes=fr.unit, J=fr.J, R_lo=fr.R_lo, R_hi=fr.R_hi, Mmax=fr.Mmax,
                                 N_superset=fr.N, log10_N_superset=math.log10(fr.N), acceptance=acc, acceptance_se=se, N_band_estimate=fr.N * acc,
                                 log10_N_band_estimate=math.log10(fr.N * acc),
                                 accepted_memory_gib=dict(mean=float(np.mean(mems)) / GIB, min=min(mems) / GIB, max=max(mems) / GIB),
                                 knapsack_idx=ki, knapsack_bytes=kb, knapsack_deficit_bytes=bb - kb, knapsack_in_band=bool(bb - DELTA <= kb <= bb))
        P('[band]', b, json.dumps(S2[b]), json.dumps(out['budgets'][b]), f'{time.time() - t0:.0f}s')
    S2['ok'] = all(v['ok'] for v in S2.values() if isinstance(v, dict)); out['sanity2_band_count'] = S2
    if gni is not None:
        md = max(abs(r['frame'] - r['get_net_info']) for r in kam)
        out['ka_memory'] = dict(n=len(kam), max_abs_diff=md, ok=bool(md == 0 and len(kam) == 52), rows=kam[:4])
    else:
        out['ka_memory'] = dict(ok=False, note=GNI_ERR)
    P('[KA-memory]', json.dumps(out['ka_memory']))
    out['frame'] = dict(n_layers=F.L, w_bits=F.W_ORDER, kv_bits_group=F.KV_BITS_GS, prune=F.PRUNE, linears=cfg['linear'], const_bytes=const,
                        n_components=len(comps), log10_product_space=sum(math.log10(len(c[2])) for c in comps),
                        memory_formula='utils/func.py compute_memory at n_token 16384, residual 128, sink 8, think_residual 32, w group 128',
                        component_costs=[dict(name=list(c[0]), layer=c[1], options=[list(o) if isinstance(o, tuple) else o for o in c[2]], bytes=c[3]) for c in comps])
    s = json.dumps(out, sort_keys=True, default=float); out['sha256_of_content'] = hashlib.sha256(s.encode()).hexdigest()
    json.dump(out, open(os.path.join(a.out, 'frame.json'), 'w'), indent=0, default=float)
    ok = KA['ok'] and S2['ok'] and out['ka_memory']['ok'] and all(v['knapsack_in_band'] for v in out['budgets'].values())
    P('[frame] ALL OK' if ok else '[frame] FAILURE'); sys.exit(0 if ok else 1)

if a.mode == 'draw':
    bb = F.budget_bytes(a.budget); fr = BandFrame(comps, const, bb, DELTA, unit=16384); rng = np.random.default_rng(a.seed); st = {}
    seen, draws, dup = set(), [], 0
    while len(draws) < a.n:
        idx = fr.draw(rng, st); ar = F.to_arch(cfg, comps, idx); k = F.arch_key(ar)
        if k in seen: dup += 1; continue
        seen.add(k); mem = F.memory(cfg, ar); ref = gni(ar) if gni is not None else None
        assert bb - DELTA <= mem <= bb, (mem, bb)
        draws.append(dict(name=f'{a.tag}_{len(draws):02d}', arch=ar, memory_bytes=mem, get_net_info_bytes=ref, deficit_bytes=bb - mem,
                          budget=a.budget, key=k, in_band=True, bytes_equal_get_net_info=(ref == mem) if ref is not None else None))
    ok = all(d['bytes_equal_get_net_info'] for d in draws)
    json.dump(dict(seed=a.seed, budget=a.budget, budget_bytes=bb, delta_bytes=DELTA, n=a.n, duplicates_rejected=dup, proposal=st,
                   sanity3_ok=bool(ok), draws=draws), open(os.path.join(a.out, f'draws_{a.tag}.json'), 'w'), indent=0)
    json.dump([dict(name=d['name'], arch=d['arch']) for d in draws], open(os.path.join(a.out, f'cfgs_{a.tag}.json'), 'w'))
    P(f'[draw] {a.tag}: {len(draws)} draws, duplicates rejected {dup}, proposals {st}, sanity3 {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)
