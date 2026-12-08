"""E-0030 (rloop): profile-rarity census under the audited band-uniform placement sampler (CPU only, numpy).
Role profile = per role (7 weight linears, K, V) the count of layers using each option; multiplicity M(profile) = prod_roles 36!/prod n_k!.
rarity percentile of reference h = P_placement[M(H) <= M(h)] over band-uniform accepted draws (exact integer compare), Wilson 95% CI.
usage: python3 -u tests/rloop/t13_profile_diagnostic.py --cap 5.762 --smoke --out f.json
       python3 -u tests/rloop/t13_profile_diagnostic.py --full --out-dir DIR [--n 4096]"""
import argparse, csv, glob, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e0013_frame as F
from e0013b_frame import BandFrame
S = '/home1/leesangjun/SJ/actquant/search'; X = '/home1/leesangjun/SJ/actquant/rloop/experiments'
S0 = S + '/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv'
GIB = 2 ** 30; DELTA = int(math.floor(0.05 * GIB))
CAPS = {'5.155': dict(seed=8605155, grid=X + '/E-0023/results/prep/cfg_grid344.json', draws=X + '/E-0022/results/draws/cfgs_band_5.155.json'),
        '5.762': dict(seed=8605762, grid=X + '/E-0023/results/prep/cfg_grid89.json', draws=X + '/E-0022/results/draws/cfgs_band_5.762.json')}
FACT = math.factorial(F.L)

def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()

def roles(comps):
    """role name -> list of component indices (one per layer, in layer order); verifies identical options/costs across layers"""
    R = {}
    for j, (name, l, opts, costs) in enumerate(comps): R.setdefault(name, []).append(j)
    for name, js in R.items():
        assert len(js) == F.L, name
        assert all(comps[j][2] == comps[js[0]][2] and comps[j][3] == comps[js[0]][3] for j in js), name
    return R

def profile_idx(R, idx, comps):
    return tuple(tuple(np.bincount([idx[j] for j in js], minlength=len(comps[js[0]][2])).tolist()) for name, js in sorted(R.items(), key=lambda t: str(t[0])))

def mult(profile):
    m = 1
    for counts in profile:
        d = 1
        for n in counts: d *= math.factorial(n)
        m *= FACT // d
    return m

def arch_to_idx(cfg, comps, a):
    idx = []
    for name, l, opts, _ in comps:
        v = a['q']['w'][name[1]][l] if name[0] == 'w' else (*a['q'][name[0]][l], a['p'][name[0]][l])
        idx.append(opts.index(v if name[0] == 'w' else tuple(v)))
    return idx

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)

def known_answer():
    """3 binary layers, one role, option costs 0/1, band bytes [0,1] -> counts {0,1}; 4 legal placements"""
    import itertools
    comps = [(('r',), l, [0, 1], [0, 1]) for l in range(3)]
    fr = BandFrame(comps, 0, 1, 1, unit=1)
    legal = [i for i in itertools.product([0, 1], repeat=3) if fr.in_band(fr.true_bytes(i))]
    F3 = math.factorial(3)
    def m3(i): n1 = sum(i); return F3 // (math.factorial(n1) * math.factorial(3 - n1))
    Ms = [m3(i) for i in legal]
    pm = {c: sum(1 for i in legal if sum(i) == c) / len(legal) for c in (0, 1)}
    perc = {c: sum(1 for x in Ms if x <= m3(next(i for i in legal if sum(i) == c))) / len(legal) for c in (0, 1)}
    edges = dict(lo_in=fr.in_band(0), hi_in=fr.in_band(1), below_out=not fr.in_band(-1), above_out=not fr.in_band(2))
    fr2 = BandFrame([(('r',), l, [0, 1], [5, 9]) for l in range(3)], 0, 20, 6, unit=1)   # edges 14..20, not only 0/1
    edges2 = dict(lo=fr2.in_band(14), hi=fr2.in_band(20), lo_m1=not fr2.in_band(13), hi_p1=not fr2.in_band(21))
    ok = (len(legal) == 4 and pm == {0: .25, 1: .75} and perc == {0: .25, 1: 1.0} and all(edges.values()) and all(edges2.values()))
    return dict(n_legal=len(legal), masses=pm, percentiles=perc, edges=edges, edges2=edges2, ok=bool(ok))

def load_refs(cfg, comps, cap):
    c = CAPS[cap]; refs = {}
    refs['corrected_grid'] = json.load(open(c['grid']))[0]['arch']
    rows = [r for r in csv.DictReader(open(S0)) if abs(float(r['budget']) - float(cap)) < 1e-9]
    assert len(rows) == 1, len(rows)
    refs['s0le'] = json.loads(rows[0]['arch_json'])
    return refs

def run_cap(cfg, comps, const, R, cap, n, smoke):
    c = CAPS[cap]; bb = F.budget_bytes(cap); fr = BandFrame(comps, const, bb, DELTA, unit=16384)
    refs = load_refs(cfg, comps, cap); out = dict(cap=cap, cap_bytes=bb, band_lo_bytes=bb - DELTA, seed=c['seed'], refs={}, input_sha256={})
    for nm, a in refs.items():
        idx = arch_to_idx(cfg, comps, a); m = F.memory(cfg, a); tb = fr.true_bytes(idx); pr = profile_idx(R, idx, comps)
        out['refs'][nm] = dict(bytes=m, bytes_via_components=tb, band_valid=bool(fr.in_band(m)), slack_bytes=bb - m, arch_key=F.arch_key(a),
                               log10_multiplicity=math.log10(mult(pr)), mult_str=str(mult(pr)),
                               profile_counts_by_role={str(r): list(p) for r, p in zip(sorted(R, key=str), pr)})
        out['refs'][nm]['_m'] = mult(pr)
    rng = np.random.Generator(np.random.PCG64(c['seed'])); st = {}; Ms = []; nn = 1 if smoke else n; t0 = time.time(); bad = 0
    for i in range(nn):
        idx = fr.draw(rng, st); a = F.to_arch(cfg, comps, idx); m = F.memory(cfg, a)
        if m != fr.true_bytes(idx) or not fr.in_band(m): bad += 1
        Ms.append(mult(profile_idx(R, idx, comps)))
    out['sampler'] = dict(accepted=st['accepted'], proposed=st['proposed'], rej_above=st.get('rej_above', 0), rej_below=st.get('rej_below', 0),
                          n_requested=nn, byte_mismatch_or_out_of_band=bad, seconds=time.time() - t0)
    for nm, r in out['refs'].items():
        k = sum(1 for x in Ms if x <= r['_m']); lo, hi = wilson(k, nn); r.update(n_le=k, n=nn, rarity_percentile=k / nn, wilson_lo=lo, wilson_hi=hi); del r['_m']
    if not smoke:
        dr = json.load(open(c['draws'])); out['archived_draws'] = []
        for d in dr:
            idx = arch_to_idx(cfg, comps, d['arch']); pr = profile_idx(R, idx, comps); mm = mult(pr); m = F.memory(cfg, d['arch'])
            out['archived_draws'].append(dict(name=d['name'], bytes=m, slack_bytes=bb - m, band_valid=bool(fr.in_band(m)), log10_multiplicity=math.log10(mm),
                                              rarity_percentile=sum(1 for x in Ms if x <= mm) / nn))
        out['n_mc_log10_multiplicity_quantiles'] = {q: math.log10(sorted(Ms)[int(q * (nn - 1))]) for q in (0.01, 0.1, 0.5, 0.9)}
    out['input_sha256'] = {'grid': sha(c['grid']), 'draws': sha(c['draws']), 's0le_archs': sha(S0), 'qwen3.json': sha(S + '/config/qwen3.json'),
                           'e0013_frame.py': sha(HERE + '/e0013_frame.py'), 'e0013b_frame.py': sha(HERE + '/e0013b_frame.py')}
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cap'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--full', action='store_true')
    ap.add_argument('--out'); ap.add_argument('--out-dir'); ap.add_argument('--n', type=int, default=4096); a = ap.parse_args()
    cfg = F.load_cfg(); comps = F.components(cfg); const = F.const_bytes(cfg); R = roles(comps)
    ka = known_answer(); print('[known_answer]', json.dumps(ka), flush=True)
    res = dict(known_answer=ka, fixture_status='ok' if ka['ok'] else 'FAILED', n_roles=len(R), n_layers=F.L, caps={})
    for cap in ([a.cap] if a.smoke else ['5.155', '5.762']):
        res['caps'][cap] = run_cap(cfg, comps, const, R, cap, a.n, a.smoke); print('[cap]', cap, json.dumps({k: v for k, v in res['caps'][cap].items() if k != 'archived_draws'})[:1500], flush=True)
    if a.smoke:
        json.dump(res, open(a.out, 'w'), indent=1); sys.exit(0 if ka['ok'] and res['caps'][a.cap]['sampler']['byte_mismatch_or_out_of_band'] == 0 else 1)
    os.makedirs(a.out_dir, exist_ok=True); json.dump(res, open(a.out_dir + '/census.json', 'w'), indent=1)
    met = {'rarity_percentile': {}}; rows = []
    for cap, r in res['caps'].items():
        for nm, key in (('corrected_grid', 'corrected_grid'), ('s0le', 's0le')):
            g = f"{key}_{cap.replace('.', '_')}"; v = r['refs'][nm]['rarity_percentile']; met['rarity_percentile'][g] = [v]
            rows.append(dict(metric='rarity_percentile', group=g, unit=f'reference-{cap}', value=v))
    json.dump(met, open(a.out_dir + '/metrics.json', 'w'), indent=1)
    open(a.out_dir + '/per_unit.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
    sys.exit(0 if ka['ok'] else 1)

if __name__ == '__main__': main()
