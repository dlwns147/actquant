# 11-29 FEASIBILITY OF AN INPUT-CONDITIONED K / V POLICY (zero GPU; proposal 11-29 22:0x). Question: at FIXED weight bits and equal total
# memory (within 1 %), do different K / V allocations win different task families? Among every benchmarked config of the model (pools with
# RULER 16K seed 0 + LBE, MAD rows), group by the weight assignment; inside a group, pairs of K / V variants at equal memory. Report per pair the
# family-score differences and the ORACLE gain of choosing the K / V variant per family vs the better single variant (an upper bound for a
# task-conditioned policy; with 2 variants the oracle gain is mean_f max(d_f, 0) - max(mean_f d_f, 0) over the 8 calibration families).
import os, sys, json, csv, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('B = [')])
mr = open('tests/analysis/mad_read.py').read(); exec(mr[mr.index("FAM = [["):mr.index("X = {}")])
m = os.environ.get('M', 'Qwen3-8B')
def items_any(D, i, rdir, ldir):
    f = f'{D}/{rdir}/ruler_{i}_len16384_s50/per_example_s0.jsonl'
    if not os.path.exists(f): return None
    R = {}
    for y in map(json.loads, open(f)): R.setdefault(y['task'], {})[y['input_sha256']] = (float(y['score']),)
    if not all(t in R for ts in FAM for t in ts): return None
    L = {}
    for t in LT:
        g = f'{D}/{ldir}/longbench_e_{i}/pred_e/{t}.jsonl'
        if not os.path.exists(g): return None
        L[t] = {x['input_sha256']: (100 * float(x['score']), 0, 0 if x['length'] < 4000 else 1 if x['length'] < 8000 else 2) for x in map(json.loads, open(g)) if 'score' in x}
    return R, L
C = []
for D in glob.glob(f'save/awq_table/*_{m}_{T}_*'):
    if not os.path.exists(D + '/archs.csv'): continue
    for rdir, ldir in (('m_ruler16k_pro', 'm_lbenv_pro'), ('m_ruler16k_a100', 'm_lbenv_a100')):
        if not os.path.isdir(f'{D}/{rdir}'): continue
        for r in csv.DictReader(open(D + '/archs.csv')):
            it = items_any(D, r['idx'], rdir, ldir)
            if it is None: continue
            a = json.loads(r['arch_json']); C.append(dict(D=D, i=r['idx'], gpu=rdir.split('_')[-1], a=a, w=json.dumps(a['q']['w'], sort_keys=True), mem=mem(a), f=fams(*it)))
print(f'== {m}: {len(C)} benchmarked configs with RULER + LBE; distinct weight assignments {len(set(c["w"] for c in C))}')
G = {}
for c in C: G.setdefault((c['w'], c['gpu']), []).append(c)
n = 0; gains = []
for (w, g), cs in G.items():
    for x in range(len(cs)):
        for y in range(x + 1, len(cs)):
            a, b = cs[x], cs[y]
            if abs(a['mem'] - b['mem']) / a['mem'] > 0.01 or json.dumps(a['a'], sort_keys=True) == json.dumps(b['a'], sort_keys=True): continue
            d = a['f'] - b['f']; og = np.mean(np.maximum(d, 0)) - max(d.mean(), 0); gains.append(og); n += 1
            if n <= 15: print(f"  [{g}] mem {a['mem']:.3f}: K {np.mean([q[0] for q in a['a']['q']['k']]):.2f}/{np.mean([q[0] for q in b['a']['q']['k']]):.2f} V {np.mean([q[0] for q in a['a']['q']['v']]):.2f}/{np.mean([q[0] for q in b['a']['q']['v']]):.2f} | family d " + ' '.join(f'{v:+.1f}' for v in d) + f' | macro {d.mean():+.2f} | oracle per-family gain {og:+.2f}')
print(f'  {n} same-weight equal-memory K / V pairs; oracle per-family gain mean {np.mean(gains) if gains else float("nan"):+.2f}, median {np.median(gains) if gains else float("nan"):+.2f}')
