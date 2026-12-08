# REGISTERED 11-22 (PROJECT.md / chat 'is it important to adapt J_r in the 1st search?'): does plain-J stage 1 hide the per-axis
# allocations J_r wants? Per model and group (attention W, MLP W, KV), the stage-1 archive (the set file's rescored_from) is re-scored
# under J_r by a protocol-free ratio (the stage-1 J and the per-module table are on different protocols):
#   J_r,s1(x) = J_s1(x) * A_r(x) / A(x),  A(x) = sum_m d_m(b_m) (additive J from the table), A_r(x) = sum_m r_g(m) d_m(b_m)
# and the set is rebuilt with the SAME noise rule as the J set: keep x iff ln J_r(x) - ln F_r(c(x)) <= 1.96 sd_D(c(x)) (the set file's
# fitted sd_D). Reported: |J set|, |J_r set|, share of J_r-set members missing from the J set, and for each final (FIN dir) and group:
# whether the best-J_r stage-1 member at the final's part cost (+-0.02) lies outside the J set.
# Decision (registered): re-run stage 1 under J_r iff the J_r set adds > 10 % new members in some group, or the best-J_r part is
# outside the J set at >= 3 of the 10 budgets in some group. Usage: M=<m> RATES=<rates json> [FIN=<finals dir>] python3 ...
import os, sys, json, csv, re, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
from utils.price_adj import PriceAdj, GRP
m = os.environ.get('M', 'Qwen3-8B'); P = PriceAdj(os.environ['RATES'])
SETS = {'Qwen3-8B': {'attn': '2611011930_Qwen3-8B_attn_gjsdlog', 'mlp': '2611011930_Qwen3-8B_mlp_gjsdlog', 'kv': '2611080530_Qwen3-8B_kv_gjsdlog_keep'},
        'Llama-3.1-8B-Instruct': {'attn': '2611011930_Llama-3.1-8B-Instruct_attn_gjsdlog', 'mlp': '2611011930_Llama-3.1-8B-Instruct_mlp_gjsdlog',
                                  'kv': '2611080530_Llama-3.1-8B-Instruct_kv_gjsdlog_keep'}}[m]
key = lambda x: json.dumps(x, sort_keys=True)
def additive(a):
    s = sr = 0.0
    for mod, g in GRP.items():
        for l in range(P.L):
            d = P.dw(mod, l, a['q']['w'][mod][l]); s += d; sr += P.r[f'{g}_{P.th[l]}'] * d
    for kind, kk, c1, c2 in (('ke', 'k', 'kc2', 'kp64'), ('ve', 'v', 'vc2', 'vp64')):
        for l in range(P.L):
            bg, p = a['q'][kk][l], a['p'][kk][l]; t = P.th[l]; tot = P.dkv(kind, l, bg, p)
            db = P.dkv(kind, l, bg, 0) if p else tot; dp = P.dkv(kind, l, [4, 128], p) if p else 0.0
            s += tot; sr += P.r[f'{c1}_{t}'] * db + P.r[f'{c2}_{t}'] * dp + (tot - db - dp)
    return s, sr
def part(a, g):     # the stage-1 key of a full config's part: that group's bits, the rest as the archive's background
    if g == 'attn': return {mod: a['q']['w'][mod] for mod in GRP if mod.startswith('self_attn')}
    if g == 'mlp': return {mod: a['q']['w'][mod] for mod in GRP if mod.startswith('mlp')}
    return {'k': a['q']['k'], 'v': a['q']['v'], 'pk': a['p']['k'], 'pv': a['p']['v']}
FIN = os.environ.get('FIN'); FR = list(csv.DictReader(open(f'save/awq_table/{FIN}/archs.csv'))) if FIN else []
decide = []
for g, sd in SETS.items():
    S = json.load(open(f'save/awq_table/rescored/{sd}/iter_0.stats')); src = json.load(open(S['rescored_from']))
    a_, b_ = map(float, re.findall(r'[-+]?\d*\.\d+|[-+]?\d+', S['noise']['form'])[:2]); sdD = lambda c: np.exp(a_ + b_ * c)
    cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
    bk = {'attn': 'attn_wbits', 'mlp': 'mlp_wbits'}.get(g)     # 11-23: the stored rule's cost (jsd_band.py members): group W bits, KV = e[2]
    cost = lambda e: get_net_info(e[0], cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=0, residual_length=128, attn_sink=8)[bk] if bk else e[2]
    A = {}
    for e in src['archive']:
        k = key(part(e[0], g)); s, sr = additive(e[0])
        if k in A: continue                                   # first occurrence wins (jsd_band.py members: setdefault)
        A[k] = (e[0], float(e[1]), float(cost(e)), float(e[1]) * sr / s if s > 0 and sr > 0 else np.nan)
    Jset = {key(part(e[0], g)) for e in S['archive']}
    def band(idx):
        xs = sorted([t for t in A.values() if t[1 + 2 * idx] == t[1 + 2 * idx]], key=lambda t: (t[2], t[1 + 2 * idx])); keep = set(); best = np.inf
        for arch, J, c, Jr in xs:                             # running front in cost order, ties lower value first (jsd_band.py members)
            v = (J, Jr)[idx]; best = min(best, v)
            if np.log(v) - np.log(best) <= 1.96 * sdD(c): keep.add(key(part(arch, g)))
        return keep
    J0 = band(0); Rset = band(1); new = Rset - J0
    if os.environ.get('WRITE'):                              # 11-23: the J_r stage-1 set in the set-file format (stage 2 reads it via --<g>_stats)
        seen = set(); arch_r = []
        for e in src['archive']:
            k = key(part(e[0], g))
            if k in Rset and k not in seen: seen.add(k); arch_r.append(e)
        od = f"save/awq_table/rescored/{os.environ['WRITE']}_{m}_{g}_gjr/iter_0.stats"; os.makedirs(os.path.dirname(od), exist_ok=True)
        json.dump(dict(archive=arch_r, candidates=[], protocol=S['protocol'], iteration=S.get('iteration'), rescored_from=S['rescored_from'],
                       background=S.get('background'), noise=S['noise'], rates=os.environ['RATES'],
                       note='2026-11-23: J_r stage-1 set: ln J_r - ln front_r(cost) <= 1.96 sd_D(cost), J_r,s1 = J_s1 x A_r / A (tests/analysis/s1_jr_check.py)'), open(od, 'w'))
        print(f'   wrote {len(arch_r)} members -> {od}')     # same-quantity: J_r set vs the J set rebuilt by THIS code (the file set is reported only)
    print(f'{m} {g}: archive {len(A)}, J set file {len(Jset)} / rebuilt {len(J0)} (overlap {len(J0 & Jset)}), J_r set {len(Rset)}, new vs rebuilt J set {len(new)} ({100 * len(new) / max(len(Rset), 1):.1f} %)')
    Jset = J0
    out = 0
    for r in FR:
        a = json.loads(r['arch_json']); pk = key(part(a, g)); c0 = A[pk][2] if pk in A else None
        if c0 is None: print(f'   {r["budget"]}: final part not in the stage-1 archive'); continue
        near = [t for t in A.values() if abs(t[2] - c0) <= 0.02 and t[3] == t[3]]
        if not near: print(f'   {r["budget"]}: no J_r-scorable member at that cost'); continue
        bst = min(near, key=lambda t: t[3]); o = key(part(bst[0], g)) not in Jset; out += o
        print(f'   {r["budget"]}: part cost {c0:.3f}, best-J_r member at that cost {"OUTSIDE" if o else "inside"} the J set')
    decide.append(len(new) / max(len(Rset), 1) > 0.10 or out >= 3)
print('DECISION: re-run stage 1 under J_r' if any(decide) else 'DECISION: stage 1 is not limiting J_r')
