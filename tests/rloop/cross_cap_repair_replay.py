# E-0041 (rloop, C-0140): one-edit repair from the next larger cap vs direct one-edit mutation of the tight-cap incumbent.
# Replays two logged seed-0 stage-2 archives (Llama-3.1-8B eps_moo4_keep: verified 199-round prefix; Qwen3-8B elites_genome:
# all 200 rounds with their actual lengths). Round k = rows [n_archive[k-1], n_archive[k]) of iter_200.stats; seed = 520 rows.
# For every round and target cap t (CSV budgets 5.155 and 5.762 GiB; parent cap = next larger CSV budget):
#   P_T = best (min J, earliest row) prior row with bytes <= cap_t; P_L = same at the next larger cap.
#   Repair arm: current-round rows exactly one coordinate from P_L with bytes <= cap_t (only if bytes(P_L) > cap_t).
#   Direct arm: current-round rows exactly one coordinate from P_T with bytes <= cap_t.
#   Excluded: rows qualifying for both arms, allocations evaluated before the round, repeated allocations within the round.
#   One exact-byte pair is locked by lexicographic (hash_r, id_r, hash_d, id_d) BEFORE current scores are read.
#   Reveal: record_x = 1[J_x < J(P_T)]; paired diff = record_r - record_d. History advances with the full common round.
# Coordinates: weight bits per (linear, layer); cache (bits, group) tuple per (k|v, layer); pruning dim per (k|v, layer).
# Usage (from search/): python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive qwen-genome --round 1 --smoke
#                       python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive both --all-rounds
import os, sys, json, csv, types, hashlib, argparse, time
from fractions import Fraction
import numpy as np
try:
    import torch  # noqa: F401
except Exception:
    sys.modules.setdefault('torch', types.ModuleType('torch'))
sys.path.insert(0, '.')
from utils.func import compute_memory

ROOT = '/home1/leesangjun/SJ/actquant/search'
ARCHIVES = {
    'llama-eps': dict(dir=f'{ROOT}/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep', cfg=f'{ROOT}/config/llama.json',
                      model='Llama-3.1-8B-Instruct', rounds=199,
                      seed_file=f'{ROOT}/save/awq_table/rescored/Llama-3.1-8B-Instruct_seed_grid512_gjsdlogkeep_reg/iter_0.stats'),
    'qwen-genome': dict(dir=f'{ROOT}/save/awq_table/bo3/Qwen3-8B_elites_genome', cfg=f'{ROOT}/config/qwen3.json',
                        model='Qwen3-8B', rounds=200,
                        seed_file=f'{ROOT}/save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats'),
}
CSV = f'{ROOT}/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv'
GS = {'w': 128, 'k': 128, 'v': 128}
MEM_KW = dict(n_token=16384, residual_length=128, think_residual=32, sink=8)
SEED_N = 520
TARGET_CAPS = ('5.155', '5.762')
GIB = 2 ** 30


def cap_bytes_ok(nbytes, cap_str):
    """exact: bytes <= budget_GiB * 2^30 using the decimal string of the CSV budget column"""
    return Fraction(int(nbytes)) <= Fraction(cap_str) * GIB


def canon(arch):
    return json.dumps(arch, sort_keys=True, separators=(',', ':'))


def sha(arch):
    return hashlib.sha256(canon(arch).encode()).hexdigest()


def coord_names(cfg, arch):
    L = len(arch['q']['k'])
    names = [f'w.{lin}.L{i}' for lin in cfg['linear'] for i in range(len(arch['q']['w'][lin]))]
    names += [f'cache.{t}.L{i}' for t in ('k', 'v') for i in range(L)]
    names += [f'prune.{t}.L{i}' for t in ('k', 'v') for i in range(L)]
    return names


def features(cfg, arch):
    f = []
    for lin in cfg['linear']:
        for b in arch['q']['w'][lin]:
            f.append(int(b) if isinstance(b, (int, float)) else int(b[0]) * 100000 + int(b[1]))
    for t in ('k', 'v'):
        f += [int(b) * 100000 + int(g) for b, g in arch['q'][t]]
    for t in ('k', 'v'):
        f += [int(x) for x in arch.get('p', {}).get(t, [0] * len(arch['q'][t]))]
    return f


def legal_sets(X, names):
    """legal values per coordinate type = values the archive's generator ever produced for that type"""
    kinds = np.array([n.split('.')[0] + ('.' + n.split('.')[1] if not n.startswith('w.') else '') for n in names])
    return kinds, {k: set(np.unique(X[:, kinds == k]).tolist()) for k in set(kinds.tolist())}


def is_legal(x, kinds, legal):
    return all(int(v) in legal[k] for v, k in zip(x, kinds))


def match_round(Xc, Bc, hc, idc, x_pt, x_pl, b_pl, cap, prior_hashes, kinds, legal):
    """Locks at most one exact-byte pair. Uses ONLY allocations, bytes, prior history and hashes -- never current scores.
    Returns dict with eligibility counts, opportunity status and chosen pair (indices into the current-round arrays)."""
    n = len(Xc)
    out = {'n_round_rows': n}
    seen, fresh = set(), []
    n_prior_dup = n_inround_dup = 0
    for j in np.argsort(idc, kind='stable'):
        if hc[j] in prior_hashes:
            n_prior_dup += 1; continue
        if hc[j] in seen:
            n_inround_dup += 1; continue
        seen.add(hc[j]); fresh.append(int(j))
    out['excluded_prior_evaluated'] = n_prior_dup
    out['excluded_inround_repeat'] = n_inround_dup
    fit = {j: cap_bytes_ok(Bc[j], cap) for j in fresh}
    leg = {j: is_legal(Xc[j], kinds, legal) for j in fresh}
    dT = {j: int((Xc[j] != x_pt).sum()) for j in fresh}
    dL = {j: int((Xc[j] != x_pl).sum()) for j in fresh}
    larger_exceeds = not cap_bytes_ok(b_pl, cap)
    out['parent_hamming'] = int((x_pt != x_pl).sum())
    out['larger_parent_exceeds_tight_cap'] = bool(larger_exceeds)
    one_T = [j for j in fresh if dT[j] == 1 and fit[j] and leg[j]]
    one_L = [j for j in fresh if dL[j] == 1 and fit[j] and leg[j]] if larger_exceeds else []
    dual = sorted(set(one_T) & set(one_L))
    out['one_edit_from_tight_feasible'] = len(one_T)
    out['one_edit_from_larger_feasible'] = len([j for j in fresh if dL[j] == 1 and fit[j] and leg[j]])
    out['one_edit_from_larger_overcap'] = len([j for j in fresh if dL[j] == 1 and not fit[j]])
    out['excluded_dual_eligible'] = len(dual)
    rep = [j for j in one_L if j not in dual]
    dirc = [j for j in one_T if j not in dual]
    out['eligible_repair'] = len(rep)
    out['eligible_direct'] = len(dirc)
    pairs = [(r, d) for r in rep for d in dirc if int(Bc[r]) == int(Bc[d])]
    out['exact_byte_matches'] = len(pairs)
    if not larger_exceeds:
        out['status'] = 'larger_incumbent_fits_tight_cap'
    elif not rep:
        out['status'] = 'no_one_edit_repair_child'
    elif not dirc:
        out['status'] = 'no_one_edit_direct_child'
    elif not pairs:
        out['status'] = 'no_equal_byte_counterpart'
    else:
        out['status'] = 'matched'
    out['pair'] = min(pairs, key=lambda p: (hc[p[0]], int(idc[p[0]]), hc[p[1]], int(idc[p[1]]))) if pairs else None
    return out


def reveal(pair, Jc, I):
    r, d = pair
    rr, rd = int(Jc[r] < I), int(Jc[d] < I)
    gr, gd = max(0.0, (I - Jc[r]) / I), max(0.0, (I - Jc[d]) / I)
    return {'record_repair': rr, 'record_direct': rd, 'record_diff': rr - rd, 'discordant': int(rr != rd),
            'frac_gain_repair': float(gr), 'frac_gain_direct': float(gd), 'frac_gain_diff': float(gr - gd)}


# ---------------------------------------------------------------- known-answer test
def sanity():
    c = {}
    kinds = np.array(['w'] * 4)
    legal = {'w': {2, 3, 4}}
    cap = '1'                                                   # 1 GiB
    x_pt = np.array([2, 2, 2, 2]); x_pl = np.array([4, 4, 2, 2])
    b_pl = GIB + 100                                            # larger parent above cap
    # child 0: one edit from P_L (coord 0 -> 3), exactly at cap; child 1: one edit from P_T (coord 3 -> 3), exactly at cap
    # child 2: one edit from P_T, other bytes; child 3: two edits from P_L
    Xc = np.array([[3, 4, 2, 2], [2, 2, 2, 3], [2, 2, 3, 2], [3, 3, 2, 2]])
    Bc = np.array([GIB, GIB, GIB - 7, GIB])
    hc = ['h0', 'h1', 'h2', 'h3']; idc = np.array([10, 11, 12, 13])
    m = match_round(Xc, Bc, hc, idc, x_pt, x_pl, b_pl, cap, set(), kinds, legal)
    c['planted_pair_matches'] = m['pair'] == (0, 1) and m['exact_byte_matches'] == 1 and m['status'] == 'matched'
    B2 = Bc.copy(); B2[0] = GIB + 1                            # repair child one byte above cap
    m2 = match_round(Xc, B2, hc, idc, x_pt, x_pl, b_pl, cap, set(), kinds, legal)
    c['one_byte_over_cap_discarded'] = m2['pair'] is None and m2['eligible_repair'] == 0
    X3 = Xc.copy(); X3[0] = [3, 4, 3, 2]                        # second coordinate changed
    m3 = match_round(X3, Bc, hc, idc, x_pt, x_pl, b_pl, cap, set(), kinds, legal)
    c['second_edit_discarded'] = m3['pair'] is None and m3['eligible_repair'] == 0
    X4 = Xc.copy(); X4[1] = [2, 2, 2, 5]                        # illegal value discarded
    m4 = match_round(X4, Bc, hc, idc, x_pt, x_pl, b_pl, cap, set(), kinds, legal)
    c['illegal_value_discarded'] = m4['pair'] is None
    m5 = match_round(Xc, Bc, hc, idc, x_pt, x_pl, b_pl, cap, {'h0'}, kinds, legal)
    c['prior_evaluated_excluded'] = m5['pair'] is None and m5['excluded_prior_evaluated'] == 1
    m6 = match_round(Xc, Bc, hc, idc, x_pt, x_pl, GIB, cap, set(), kinds, legal)
    c['larger_parent_within_cap_skipped'] = m6['pair'] is None and m6['status'] == 'larger_incumbent_fits_tight_cap'
    J = np.array([0.5, 1.5, 9.0, 9.0]); I = 1.0
    a = reveal(m['pair'], J, I)
    Js = J.copy(); Js[0], Js[1] = J[1], J[0]                    # swap current scores
    ms = match_round(Xc, Bc, hc, idc, x_pt, x_pl, b_pl, cap, set(), kinds, legal)   # scores never enter matching
    b = reveal(ms['pair'], Js, I)
    c['score_swap_same_pair'] = ms['pair'] == m['pair']
    c['score_swap_reverses_diff'] = a['record_diff'] == 1 and b['record_diff'] == -1 and a['discordant'] == 1
    c['strict_record'] = reveal((0, 1), np.array([1.0, 1.0]), 1.0)['record_diff'] == 0 and \
        reveal((0, 1), np.array([1.0, 1.0]), 1.0)['record_repair'] == 0
    # dual-eligible exclusion: a child one edit from both parents
    xp1 = np.array([2, 2, 2, 2]); xp2 = np.array([2, 2, 2, 4]); Xd = np.array([[2, 2, 2, 3]])
    md = match_round(Xd, np.array([GIB]), ['hd'], np.array([1]), xp1, xp2, GIB + 1, cap, set(), kinds, legal)
    c['dual_eligible_excluded'] = md['excluded_dual_eligible'] == 1 and md['eligible_repair'] == 0 and md['eligible_direct'] == 0
    # deletion summary on a planted trace
    s = deletion_summary({1: 1, 2: 1, 3: 0}, [1, 2, 3])
    c['deletion_minmax'] = s == {'full': 2, 'min': 1, 'max': 2}
    return {k: bool(v) for k, v in c.items()}


def deletion_summary(diff_by_round, rounds):
    full = sum(diff_by_round.get(k, 0) for k in rounds)
    vals = [full] + [full - diff_by_round.get(k, 0) for k in rounds]
    return {'full': full, 'min': min(vals), 'max': max(vals)}


# ---------------------------------------------------------------- replay of one archive
def load_archive(name, caps_str, rows_csv):
    spec = ARCHIVES[name]
    cfg = json.load(open(spec['cfg']))[spec['model']]
    H = json.load(open(spec['dir'] + '/iter_history.json'))
    S = json.load(open(spec['dir'] + '/iter_200.stats'))
    A = S['archive']
    R = spec['rounds']
    chk = {}
    chk['history_rounds'] = sorted(map(int, H)) == list(range(1, R + 1))
    bnd = [SEED_N] + [int(H[str(k)]['n_archive']) for k in range(1, R + 1)]
    chk['append_boundaries_monotone'] = all(0 < bnd[k + 1] - bnd[k] <= 50 for k in range(R))
    chk['archive_covers_prefix'] = len(A) >= bnd[-1]
    chk['qwen_full_length' if name == 'qwen-genome' else 'llama_unlogged_tail_50'] = \
        (len(A) == bnd[-1]) if name == 'qwen-genome' else (len(A) - bnd[-1] == 50)
    if os.path.exists(spec['seed_file']):
        Sd = json.load(open(spec['seed_file']))['archive']
        chk['seed_520_rows_match_seed_file'] = len(Sd) == SEED_N and all(canon(a[0]) == canon(b[0]) for a, b in zip(Sd, A))
    prot = S['protocol']
    chk['protocol_sink8_residual128'] = prot.get('attn_sink') == 8 and prot.get('residual_length') == 128
    chk['protocol_constant_over_rounds'] = len({json.dumps(H[k]['protocol'], sort_keys=True) if not isinstance(H[k]['protocol'], str)
                                                else H[k]['protocol'] for k in H}) == 1
    A = A[:bnd[-1]]
    archs = [e[0] for e in A]
    J = np.array([float(e[1]) for e in A])
    chk['scores_finite_positive'] = bool(np.all(np.isfinite(J)) and np.all(J > 0))
    Braw = [compute_memory(x, cfg, GS, **MEM_KW) for x in archs]
    chk['bytes_integer'] = all(float(v).is_integer() for v in Braw)
    B = np.array([int(v) for v in Braw], dtype=np.int64)
    X = np.array([features(cfg, x) for x in archs], dtype=np.int64)
    names = coord_names(cfg, archs[0])
    chk['feature_width'] = X.shape[1] == len(names)
    hashes = [sha(x) for x in archs]
    return dict(cfg=cfg, bnd=bnd, R=R, J=J, B=B, X=X, names=names, hashes=hashes, archs=archs, checks=chk)


def replay(name, D, caps_str, rounds):
    J, B, X, hashes, bnd = D['J'], D['B'], D['X'], D['hashes'], D['bnd']
    kinds, legal = legal_sets(X, D['names'])
    rows = []
    prior_hashes = set(hashes[:bnd[rounds[0] - 1]])
    for k in rounds:
        lo, hi = bnd[k - 1], bnd[k]
        for t in TARGET_CAPS:
            ti = caps_str.index(t); L = caps_str[ti + 1]
            okT = [i for i in range(lo) if cap_bytes_ok(B[i], t)]
            okL = [i for i in range(lo) if cap_bytes_ok(B[i], L)]
            pT = min(okT, key=lambda i: (J[i], i)); pL = min(okL, key=lambda i: (J[i], i))
            ids = np.arange(lo, hi)
            m = match_round(X[lo:hi], B[lo:hi], [hashes[i] for i in ids], ids, X[pT], X[pL], B[pL], t, prior_hashes,
                            kinds, legal)
            row = {'archive': name, 'round': k, 'target_cap_gib': t, 'parent_cap_gib': L,
                   'tight_parent_row': pT, 'tight_parent_score': float(J[pT]), 'tight_parent_bytes': int(B[pT]),
                   'larger_parent_row': pL, 'larger_parent_score': float(J[pL]), 'larger_parent_bytes': int(B[pL]),
                   'cap_bytes_exact': str(Fraction(t) * GIB)}
            row.update({kk: v for kk, v in m.items() if kk != 'pair'})
            if m['pair'] is not None:
                r, d = m['pair']
                rid, did = int(ids[r]), int(ids[d])
                er = int(np.flatnonzero(X[rid] != X[pL])[0]); ed = int(np.flatnonzero(X[did] != X[pT])[0])
                row.update({'repair_row': rid, 'direct_row': did, 'repair_hash': hashes[rid][:16], 'direct_hash': hashes[did][:16],
                            'child_bytes': int(B[rid]), 'repair_edit': D['names'][er],
                            'repair_edit_from_to': [int(X[pL][er]), int(X[rid][er])],
                            'direct_edit': D['names'][ed], 'direct_edit_from_to': [int(X[pT][ed]), int(X[did][ed])],
                            'check_repair_fits': bool(cap_bytes_ok(B[rid], t)), 'check_direct_fits': bool(cap_bytes_ok(B[did], t)),
                            'check_equal_bytes': int(B[rid]) == int(B[did]),
                            'check_one_edit': int((X[rid] != X[pL]).sum()) == 1 and int((X[did] != X[pT]).sum()) == 1,
                            'check_not_dual': int((X[rid] != X[pT]).sum()) != 1 and int((X[did] != X[pL]).sum()) != 1,
                            'check_parent_above_cap': not cap_bytes_ok(B[pL], t)})
                # ---- reveal (after the pair is locked) ----
                row.update(reveal((rid, did), J, float(J[pT])))
                row['repair_score'] = float(J[rid]); row['direct_score'] = float(J[did])
            rows.append(row)
        prior_hashes.update(hashes[lo:hi])       # common history advances with the whole round
    return rows


def summarize(name, rows, rounds):
    out = {'archive': name, 'rounds': [rounds[0], rounds[-1]], 'n_rounds': len(rounds)}
    m = [r for r in rows if 'record_diff' in r]
    out['matched_pairs'] = len(m)
    out['pair_checks_pass'] = all(r['check_repair_fits'] and r['check_direct_fits'] and r['check_equal_bytes'] and
                                  r['check_one_edit'] and r['check_not_dual'] and r['check_parent_above_cap'] for r in m)
    per_cap = {}
    for t in TARGET_CAPS:
        rc = [r for r in rows if r['target_cap_gib'] == t]
        mc = [r for r in rc if 'record_diff' in r]
        st = {}
        for r in rc: st[r['status']] = st.get(r['status'], 0) + 1
        per_cap[t] = {'round_opportunities': len(rc), 'status_counts': st, 'matched_pairs': len(mc),
                      'exact_byte_match_total': sum(r['exact_byte_matches'] for r in rc),
                      'eligible_repair_total': sum(r['eligible_repair'] for r in rc),
                      'eligible_direct_total': sum(r['eligible_direct'] for r in rc),
                      'excluded_dual_eligible_total': sum(r['excluded_dual_eligible'] for r in rc),
                      'excluded_prior_evaluated_total': sum(r['excluded_prior_evaluated'] for r in rc),
                      'rounds_with_any_repair_child': sum(r['eligible_repair'] > 0 for r in rc),
                      'records_repair': sum(r['record_repair'] for r in mc), 'records_direct': sum(r['record_direct'] for r in mc),
                      'discordant': sum(r['discordant'] for r in mc),
                      'discordant_repair_only': sum(r['record_diff'] == 1 for r in mc),
                      'discordant_direct_only': sum(r['record_diff'] == -1 for r in mc),
                      'net_record_diff': sum(r['record_diff'] for r in mc),
                      'frac_gain_diff_sum': sum(r['frac_gain_diff'] for r in mc),
                      'frac_gain_diff_mean': (float(np.mean([r['frac_gain_diff'] for r in mc])) if mc else None)}
    out['per_cap'] = per_cap
    diff = {}
    for r in m: diff[r['round']] = diff.get(r['round'], 0) + r['record_diff']
    out['record_diff_by_round'] = {str(k): v for k, v in sorted(diff.items())}
    out['deletion'] = deletion_summary(diff, rounds)
    out['discordant_each_target_cap'] = all(per_cap[t]['discordant'] >= 1 for t in TARGET_CAPS)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', default='both', choices=['both'] + list(ARCHIVES))
    ap.add_argument('--round', type=int, default=None)
    ap.add_argument('--all-rounds', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default='/home1/leesangjun/SJ/actquant/rloop/experiments/E-0041/results')
    a = ap.parse_args()
    assert a.all_rounds or a.round, 'need --round K or --all-rounds'
    out = a.out if a.all_rounds else os.path.join(a.out, f'smoke_{a.archive}_round{a.round}')
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    rows_csv = list(csv.DictReader(open(CSV)))
    caps_str = [r['budget'] for r in rows_csv]
    checks = {'csv_ten_caps_sorted': len(caps_str) == 10 and caps_str == sorted(caps_str, key=Fraction),
              'targets_have_larger_cap': all(t in caps_str[:-1] for t in TARGET_CAPS)}
    qcfg = json.load(open(ARCHIVES['qwen-genome']['cfg']))['Qwen3-8B']
    checks['csv_memory_reproduced'] = all(abs(compute_memory(json.loads(r['arch_json']), qcfg, GS, **MEM_KW) / GIB -
                                              float(r['memory_gib'])) < 1e-3 for r in rows_csv)
    san = sanity()
    print('sanity', json.dumps(san), flush=True)
    names = list(ARCHIVES) if a.archive == 'both' else [a.archive]
    all_rows, summ = [], {'sanity_checks': san, 'sanity_passed': all(san.values()), 'input_checks': checks,
                          'caps_gib': caps_str, 'target_caps_gib': list(TARGET_CAPS), 'memory_params': MEM_KW, 'group_size': GS,
                          'archives': {}}
    for nm in names:
        D = load_archive(nm, caps_str, rows_csv)
        rounds = list(range(1, D['R'] + 1)) if a.all_rounds else [a.round]
        print(f'{nm}: loaded {len(D["J"])} rows, {D["X"].shape[1]} coordinates, {time.time() - t0:.1f}s', flush=True)
        rows = replay(nm, D, caps_str, rounds)
        all_rows += rows
        s = summarize(nm, rows, rounds)
        s['input_checks'] = D['checks']
        s['integrity_pass'] = all(D['checks'].values()) and all(checks.values()) and s['pair_checks_pass']
        summ['archives'][nm] = s
        print(f'{nm}: {len(rows)} round-cap rows, {s["matched_pairs"]} pairs, {time.time() - t0:.1f}s', flush=True)
    # guarded decision indicators
    A_ = summ['archives']
    ok_all = summ['sanity_passed'] and len(A_) == 2 and all(s['integrity_pass'] and s['discordant_each_target_cap'] for s in A_.values())
    summ['decision_guard_pass'] = bool(ok_all)
    if ok_all:
        summ['robust_extra_record_on_both_traces'] = int(all(s['deletion']['min'] >= 1 for s in A_.values()))
        summ['neither_trace_has_positive_record_advantage'] = int(all(s['deletion']['max'] <= 0 for s in A_.values()))
    summ['runtime_s'] = round(time.time() - t0, 1)
    with open(os.path.join(out, 'round_cap_rows.jsonl'), 'w') as f:
        for r in all_rows: f.write(json.dumps(r) + '\n')
    json.dump(summ, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps({'sanity_passed': summ['sanity_passed'], 'input_checks': checks,
                      'archives': {k: {'integrity_pass': v['integrity_pass'], 'input_checks': v['input_checks'],
                                       'matched_pairs': v['matched_pairs'], 'deletion': v['deletion'],
                                       'discordant_each_target_cap': v['discordant_each_target_cap']} for k, v in A_.items()},
                      'decision_guard_pass': summ['decision_guard_pass'], 'runtime_s': summ['runtime_s']}, indent=1))
    if a.smoke:
        for r in all_rows: print(json.dumps(r))


if __name__ == '__main__':
    main()
