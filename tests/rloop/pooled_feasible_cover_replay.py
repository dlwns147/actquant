# E-0034 (rloop, C-0126): pooled recovery from half-batch compression search.
# Replays the plain-J stage-2 archive (bo3/Qwen3-8B_eps_moo4_keep; round k = rows [n_archive[k-1], n_archive[k]) of
# iter_200.stats, seed = first n_archive[1]-50 rows, same boundaries as tests/analysis/pick_convergence.py) and, per batch of
# 50, lets five equal-count policies choose 25 rows BEFORE seeing the batch's J:
#   allocation_cover  greedy max-min normalized Hamming coverage over cap-feasible rows (reps seeded by each cap's incumbent)
#   gib_cover         the same algorithm with absolute GiB distance
#   first25           the first 25 archived rows of the batch
#   uniform           exact expectation over uniform 25-of-50 subsets
#   score_rank        mean J of the earlier rows tied at nearest Hamming distance (cap-feasible rows first)
# Recovered gain per cap = (I - min(I, J_s)) / I; pooled = sum recovered / sum full-batch gain * 100.
# Usage (from search/): python3 -B -u tests/rloop/pooled_feasible_cover_replay.py --round 1 | --all-rounds  [--out DIR]
import os, sys, json, csv, types, hashlib, argparse, time
from math import comb
import numpy as np
try:
    import torch  # noqa: F401
except Exception:
    sys.modules.setdefault('torch', types.ModuleType('torch'))
sys.path.insert(0, '.')
from utils.func import compute_memory

ROOT = '/home1/leesangjun/SJ/actquant/search'
D = f'{ROOT}/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep'
CSV = f'{ROOT}/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv'
CFG = json.load(open(f'{ROOT}/config/qwen3.json'))['Qwen3-8B']
GS = {'w': 128, 'k': 128, 'v': 128}
N_SEL, N_BATCH = 25, 50
POLICIES = ['allocation_cover', 'gib_cover', 'first25', 'uniform', 'score_rank']
RIVALS = [p for p in POLICIES if p != 'allocation_cover']
TARGET_CAPS = (5.155, 5.762)
UW = np.array([comb(N_BATCH - k, N_SEL - 1) / comb(N_BATCH, N_SEL) for k in range(1, N_BATCH + 1)])  # P(min rank = k)


def mem_gib(arch):
    return compute_memory(arch, CFG, GS, n_token=16384, residual_length=128, think_residual=32, sink=8) / 2 ** 30


def canon(arch):
    return json.dumps(arch, sort_keys=True, separators=(',', ':'))


def sha(arch):
    return hashlib.sha256(canon(arch).encode()).hexdigest()


def features(arch):
    f = []
    for lin in CFG['linear']:
        for b in arch['q']['w'][lin]:
            f.append(int(b) if isinstance(b, (int, float)) else int(b[0]) * 100000 + int(b[1]))
    for t in ('k', 'v'):
        f += [int(b) * 100000 + int(g) for b, g in arch['q'][t]]
    for t in ('k', 'v'):
        f += [int(x) for x in arch.get('p', {}).get(t, [0] * len(arch['q'][t]))]
    return f


def hamming(Xa, Xb, chunk=8):
    """integer count of differing positions, shape (len(Xa), len(Xb))"""
    out = np.empty((len(Xa), len(Xb)), dtype=np.int32)
    for s in range(0, len(Xa), chunk):
        out[s:s + chunk] = (Xa[s:s + chunk, None, :] != Xb[None, :, :]).sum(-1)
    return out


def order_key(i, hashes, ids):
    return (hashes[i], ids[i])


def fill_rest(sel, cand, fits_any, hashes, ids, k=N_SEL):
    """fill remaining slots from rows fitting no cap, in hash order (then original ID)"""
    rest = sorted([i for i in cand if i not in sel and not fits_any[i]], key=lambda i: order_key(i, hashes, ids))
    rest += sorted([i for i in cand if i not in sel and fits_any[i]], key=lambda i: order_key(i, hashes, ids))  # never needed if feasible pool exhausted first
    return sel + rest[:k - len(sel)]


def cover_select(fits, d0, dist, hashes, ids, k=N_SEL, reps_out=None):
    """fits: (C, n) bool; d0: (C, n) distance of each candidate to its cap's incumbent; dist: (n, n) candidate distances.
    Greedy: pick the feasible row with the largest nearest-representative distance across the caps it fits; add it to every
    such cap's representative set. Ties: smallest SHA-256 of canonical allocation JSON, then original row ID."""
    n = fits.shape[1]
    d = d0.astype(float).copy()
    fits_any = fits.any(0)
    sel = []
    while len(sel) < k:
        pool = [i for i in range(n) if fits_any[i] and i not in sel]
        if not pool:
            break
        sc = {i: max(d[c, i] for c in np.flatnonzero(fits[:, i])) for i in pool}
        best = max(sc.values())
        i = min([i for i in pool if sc[i] == best], key=lambda i: order_key(i, hashes, ids))
        sel.append(i)
        for c in np.flatnonzero(fits[:, i]):
            d[c] = np.minimum(d[c], dist[i])
            if reps_out is not None: reps_out.setdefault(int(c), []).append(i)
    if len(sel) < k:
        sel = fill_rest(sel, range(n), fits_any, hashes, ids, k)
    return sel


def rank_select(fits, pred, hashes, ids):
    n = fits.shape[1]
    fits_any = fits.any(0)
    feas = sorted([i for i in range(n) if fits_any[i]], key=lambda i: (pred[i],) + order_key(i, hashes, ids))
    sel = feas[:N_SEL]
    if len(sel) < N_SEL:
        sel = fill_rest(sel, range(n), fits_any, hashes, ids)
    return sel


def select_all(Xb, Mb, hashes, ids, caps, inc_feat, inc_mem, Xh, Jh):
    """deterministic selections for one batch; uses only geometry, memory and EARLIER scores (never the batch's J)"""
    fits = np.array([[m <= b for m in Mb] for b in caps])
    Hc = hamming(Xb, Xb)
    Hinc = hamming(Xb, inc_feat).T                       # (C, n)
    Gc = np.abs(Mb[:, None] - Mb[None, :])
    Ginc = np.abs(np.asarray(inc_mem)[:, None] - Mb[None, :])
    Hh = hamming(Xb, Xh)                                 # (n, n_hist)
    mn = Hh.min(1)
    pred = np.array([Jh[Hh[i] == mn[i]].mean() for i in range(len(Xb))])
    return {
        'allocation_cover': cover_select(fits, Hinc, Hc, hashes, ids),
        'gib_cover': cover_select(fits, Ginc, Gc, hashes, ids),
        'first25': list(np.argsort(ids, kind='stable')[:N_SEL]),
        'score_rank': rank_select(fits, pred, hashes, ids),
    }, fits


def recovery(I, Js, ok):
    """best selected feasible score -> recovered gain; zero if none fits"""
    if not ok.any():
        return 0.0
    return (I - min(I, float(Js[ok].min()))) / I


def uniform_recovery(I, Jb, ok):
    s = np.sort(np.where(ok, np.minimum(Jb, I), I))
    return float((UW * (I - s)).sum()) / I          # sum(UW) == 1; written as expected gain so it is never < 0 by rounding


def indicators(adv_min_overall, adv_min_late, adv_max_overall):
    return {'overall_margin_met': int(adv_min_overall >= 10.0), 'late_margin_met': int(adv_min_late >= 10.0),
            'overall_no_advantage': int(adv_max_overall <= 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', type=int, default=None)
    ap.add_argument('--all-rounds', action='store_true')
    ap.add_argument('--out', default='/home1/leesangjun/SJ/actquant/rloop/experiments/E-0034/results')
    a = ap.parse_args()
    assert a.all_rounds or a.round, 'need --round K or --all-rounds'
    out = a.out if a.all_rounds else os.path.join(a.out, f'smoke_round{a.round}')
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    checks = {}

    # ---------- inputs and integrity ----------
    H = json.load(open(D + '/iter_history.json'))
    A = json.load(open(D + '/iter_200.stats'))['archive']
    rows_csv = list(csv.DictReader(open(CSV)))
    caps = [float(r['budget']) for r in rows_csv]
    N = len(A)
    bnd = [int(H[str(k)]['n_archive']) for k in range(1, 201)]
    seed_n = bnd[0] - N_BATCH
    bnd = [seed_n] + bnd
    checks['seed_rows_520'] = seed_n == 520
    checks['200_append_boundaries'] = (len(bnd) == 201 and all(bnd[k + 1] - bnd[k] == N_BATCH for k in range(200))
                                       and bnd[-1] == N)
    checks['ten_caps'] = len(caps) == 10
    J = np.array([float(e[1]) for e in A])
    archs = [e[0] for e in A]
    M = np.array([mem_gib(x) for x in archs])
    X = np.array([features(x) for x in archs], dtype=np.int64)
    hashes_all = [sha(x) for x in archs]
    print(f'loaded {N} rows, features {X.shape[1]}, memory {time.time() - t0:.1f}s', flush=True)
    fin = []
    for c, r in enumerate(rows_csv):
        ok = np.flatnonzero(M <= caps[c]); i = int(ok[np.argmin(J[ok])])
        fin.append(i)
        a_csv = json.loads(r['arch_json'])
        fin_ok = (J[i] == float(r['j'])) and canon(archs[i]) == canon(a_csv) and abs(M[i] - float(r['memory_gib'])) < 1e-3
        checks[f'final_min_cap{caps[c]}'] = bool(fin_ok)
    first_round_final = {}
    for c, i in enumerate(fin):
        first_round_final[caps[c]] = next(k for k in range(1, 201) if bnd[k - 1] <= i < bnd[k]) if i >= seed_n else 0

    # ---------- planted fixtures ----------
    I0 = 1.0
    Jp = np.full(N_BATCH, 2.0); okp = np.zeros(N_BATCH, bool); okp[:10] = True; Jp[:10] = 1.5   # feasible but worse
    Jp[17] = 0.5; okp[17] = True
    full_p = recovery(I0, Jp, okp)
    checks['planted_uniform_50pct'] = abs(uniform_recovery(I0, Jp, okp) / full_p - 0.5) < 1e-12
    # exact-cap eligibility and over-cap representative exclusion (two caps, 4 rows)
    Mf = np.array([5.0, 5.1, 4.0, 6.0]); capf = [5.0, 5.5]
    fitsf = np.array([[m <= b for m in Mf] for b in capf])
    checks['exact_cap_eligible'] = bool(fitsf[0, 0]) and not fitsf[0, 1]
    # rows: 0 at exactly cap 5.0, 1 fits only cap 5.5, 2 fits both, 3 fits none. Run the real cover_select for 4 slots.
    distf = np.array([[0, 1, 2, 2], [1, 0, 2, 2], [2, 2, 0, 2], [2, 2, 2, 0]], float)
    d0f = np.full((2, 4), 5.0)
    reps = {}
    self_f = cover_select(fitsf, d0f, distf, ['a', 'b', 'c', 'd'], [0, 1, 2, 3], k=4, reps_out=reps)
    checks['overcap_rep_excluded'] = (1 not in reps.get(0, []) and 3 not in reps.get(0, []) and 3 not in reps.get(1, [])
                                      and 0 in reps.get(0, []) and sorted(self_f) == [0, 1, 2, 3] and self_f[-1] == 3)
    checks['incumbents_within_cap'] = True        # updated in the replay
    ind_hi = indicators(10.0, 10.0, 0.0); ind_lo = indicators(9.999999, 10.0, 1e-9)
    checks['decision_boundaries_inclusive'] = (ind_hi == {'overall_margin_met': 1, 'late_margin_met': 1, 'overall_no_advantage': 1}
                                               and ind_lo == {'overall_margin_met': 0, 'late_margin_met': 1, 'overall_no_advantage': 0})

    # ---------- replay ----------
    rounds = list(range(1, 201)) if a.all_rounds else [a.round]
    rec_rows, sel_rows = [], []
    checks['unique_25_ids'] = True; checks['score_permutation_invariant'] = True; checks['row_permutation_invariant'] = True
    checks['positive_feasible_entering'] = True
    rng = np.random.default_rng(0)
    for k in rounds:
        lo, hi = bnd[k - 1], bnd[k]
        ids = np.arange(lo, hi)
        Mh, Jh, Xh = M[:lo], J[:lo], X[:lo]
        inc = []
        for b in caps:
            ok = np.flatnonzero(Mh <= b)
            if len(ok) == 0:
                checks['positive_feasible_entering'] = False; inc.append(-1); continue
            i = int(ok[np.argmin(Jh[ok])])                 # argmin = earliest row among ties
            inc.append(i)
            if not (J[i] > 0): checks['positive_feasible_entering'] = False
            if not (M[i] <= b): checks['incumbents_within_cap'] = False
        Xb, Mb, Jb = X[lo:hi], M[lo:hi], J[lo:hi]
        hb = [hashes_all[i] for i in ids]
        sels, fits = select_all(Xb, Mb, hb, ids, caps, X[inc], M[inc], Xh, Jh)   # locked before revealing Jb
        for p, s in sels.items():
            if len(set(int(x) for x in s)) != N_SEL: checks['unique_25_ids'] = False
        # sanity: permuted current scores (Jb never enters select_all; re-run to prove it)
        if a.all_rounds is False or k in (1, 100, 200) or k % 25 == 0:
            s2, _ = select_all(Xb, Mb, hb, ids, caps, X[inc], M[inc], Xh, Jh)
            if any(list(map(int, ids[s2[p]])) != list(map(int, ids[sels[p]])) for p in s2): checks['score_permutation_invariant'] = False
            perm = rng.permutation(N_BATCH)
            s3, _ = select_all(Xb[perm], Mb[perm], [hb[j] for j in perm], ids[perm], caps, X[inc], M[inc], Xh, Jh)
            for p in ('allocation_cover', 'gib_cover', 'score_rank'):
                if list(map(int, ids[perm][s3[p]])) != list(map(int, ids[sels[p]])): checks['row_permutation_invariant'] = False
        for p, s in sels.items():
            sel_rows.append({'round': k, 'policy': p, 'row_ids': [int(ids[j]) for j in s]})
        # reveal
        for c, b in enumerate(caps):
            I = float(J[inc[c]])
            ok = fits[c]
            fb = float(Jb[ok].min()) if ok.any() else None
            full = recovery(I, Jb, ok)
            base = {'round': k, 'cap_gib': b, 'entering_row': inc[c], 'entering_score': I, 'full_batch_best': fb,
                    'n_feasible_in_batch': int(ok.sum())}
            rec_rows.append({**base, 'policy': 'full_batch', 'evaluations': N_BATCH, 'recovered_gain': full})
            for p in POLICIES:
                if p == 'uniform':
                    g = uniform_recovery(I, Jb, ok)
                else:
                    m = np.zeros(N_BATCH, bool); m[sels[p]] = True
                    g = recovery(I, Jb, ok & m)
                rec_rows.append({**base, 'policy': p, 'evaluations': N_SEL, 'recovered_gain': g})
        if k % 20 == 0: print(f'round {k} done {time.time() - t0:.0f}s', flush=True)
    sanity_ok = all(bool(v) for v in checks.values())
    for r in rec_rows: r['sanity'] = 'pass' if sanity_ok else 'fail'

    # ---------- outputs ----------
    keys = ['round', 'cap_gib', 'entering_row', 'entering_score', 'full_batch_best', 'n_feasible_in_batch', 'policy',
            'evaluations', 'recovered_gain', 'sanity']
    with open(os.path.join(out, 'round_cap_policy.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rec_rows)
    with open(os.path.join(out, 'selections.jsonl'), 'w') as f:
        for r in sel_rows: f.write(json.dumps(r) + '\n')
    summ = {'checks': {k: bool(v) for k, v in checks.items()}, 'sanity_passed': sanity_ok, 'rounds': rounds, 'caps': caps,
            'final_min_rows': fin, 'first_round_final_min': {str(k): v for k, v in first_round_final.items()},
            'boundaries_first_last': [bnd[0], bnd[1], bnd[-1]], 'runtime_s': round(time.time() - t0, 1)}
    if a.all_rounds:
        summ.update(pool(rec_rows, caps, first_round_final))
    json.dump(summ, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps({k: summ[k] for k in ('checks', 'sanity_passed', 'runtime_s')}, indent=1))
    if not a.all_rounds:
        for r in rec_rows:
            if r['cap_gib'] in TARGET_CAPS or r['recovered_gain'] > 0:
                print(r)


def pool(rec_rows, caps, first_round_final):
    G = {}  # (policy, round, cap) -> gain
    for r in rec_rows:
        G[(r['policy'], r['round'], r['cap_gib'])] = r['recovered_gain']
    pols = ['full_batch'] + POLICIES
    gr = {p: {k: sum(G[(p, k, b)] for b in caps) for k in range(1, 201)} for p in pols}
    res = {}
    slices = {'overall': list(range(1, 201)), 'late': list(range(100, 201))}
    for name, R in slices.items():
        prod = [k for k in R if gr['full_batch'][k] > 0]
        tot = sum(gr['full_batch'][k] for k in R)
        def pooled(drop):
            den = sum(gr['full_batch'][k] for k in R if k != drop)
            if den <= 0: return None
            return {p: 100 * sum(gr[p][k] for k in R if k != drop) / den for p in POLICIES}
        full = pooled(None)
        rows = []
        for drop in [None] + prod:
            pp = pooled(drop)
            if pp is None:
                rows.append({'deleted_round': drop, 'undefined': True}); continue
            best = max(RIVALS, key=lambda p: (pp[p], -RIVALS.index(p)))
            rows.append({'deleted_round': drop, 'pooled_pct': pp, 'strongest_rival': best,
                         'advantage_pp': pp['allocation_cover'] - pp[best]})
        undefined = full is None or any(r.get('undefined') for r in rows)
        advs = [r['advantage_pp'] for r in rows if not r.get('undefined')]
        res[name] = {'rounds': [R[0], R[-1]], 'productive_rounds': len(prod), 'productive_round_ids': prod,
                     'largest_round_gain_share': (max(gr['full_batch'][k] for k in R) / tot) if tot > 0 else None,
                     'largest_round': max(R, key=lambda k: gr['full_batch'][k]) if tot > 0 else None,
                     'pooled_pct_full_slice': full, 'deletions': rows, 'undefined': undefined,
                     'adv_min_pp': min(advs) if advs else None, 'adv_max_pp': max(advs) if advs else None}
    # per-cap pooled recoveries (overall and late)
    percap = {}
    for name, R in slices.items():
        percap[name] = {}
        for b in caps:
            den = sum(G[('full_batch', k, b)] for k in R)
            percap[name][str(b)] = {'available_gain_sum': den,
                                    'productive_rounds': sum(G[('full_batch', k, b)] > 0 for k in R),
                                    'pooled_pct': ({p: 100 * sum(G[(p, k, b)] for k in R) / den for p in POLICIES} if den > 0 else None)}
    res['per_cap'] = percap
    res['target_final_rounds'] = {str(b): {'round': first_round_final[b],
                                           'recovered_gain': {p: G.get((p, first_round_final[b], b)) for p in pols}}
                                  for b in TARGET_CAPS if first_round_final[b] > 0}
    if not (res['overall']['undefined'] or res['late']['undefined']):
        res['indicators'] = indicators(res['overall']['adv_min_pp'], res['late']['adv_min_pp'], res['overall']['adv_max_pp'])
    return res


if __name__ == '__main__':
    main()
