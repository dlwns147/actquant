# E-0040 (rloop, C-0139): batch gain at deployment caps -- fixed-stream replay.
# Replays two logged search trajectories (Llama-3.1-8B bo3 eps_moo4_keep, 199 logged rounds; Qwen3-8B elites_genome, 200
# rounds). Per round, every policy commits a shortlist of k = min(25, n_round) rows using only features, bytes and a forecast
# from EARLIER rows; then the full batch is revealed and appended to the common history.
#   cap_gain        greedy max of sum_c max_{i in S} g_ic, g_ic = max(0, 1 - Jhat_i / I_c) if bytes_i <= cap_c else 0
#   cap_gain_rank   singleton rank by sum_c g_ic
#   score_rank      forecast ascending (rows fitting any cap first)
#   cap_proximity   smallest slack to the tightest cap a row fits (rows fitting no cap last)
#   first_k         first k rows in archived order
#   hv_mag          greedy magnitude hypervolume improvement (port of tests/elite_search.py --hvi_value mag, 4-D: attention
#                   bits, MLP bits, effective KV bits, ln score; quantile grid of the candidates' costs, 17 nodes per axis;
#                   prior-only staircase, reference = max prior ln score; Kriging believer; tie 0)
#   bytes_under_cap per-cap control: the k rows with the most bytes <= cap (score blind), own list per cap
# Ties everywhere: SHA-256 of the canonical allocation JSON, then row ID.
# Usage (from search/): python3 -B -u tests/rloop/deployment_cap_gain_replay.py --archive qwen-genome --round 1 --smoke
#                       python3 -B -u tests/rloop/deployment_cap_gain_replay.py --archive all
import os, sys, json, csv, types, hashlib, argparse, time, math, itertools
import numpy as np
try:
    import torch  # noqa: F401
except Exception:
    sys.modules.setdefault('torch', types.ModuleType('torch'))
sys.path.insert(0, '.')
from utils.func import compute_memory

ROOT = '/login2-data/leesangjun/SJ/actquant/search'
ARCH = {
    'llama-moo4': dict(dir=f'{ROOT}/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep', cfg=f'{ROOT}/config/llama.json',
                       model='Llama-3.1-8B-Instruct', n_rounds_expected=199),
    'qwen-genome': dict(dir=f'{ROOT}/save/awq_table/bo3/Qwen3-8B_elites_genome', cfg=f'{ROOT}/config/qwen3.json',
                        model='Qwen3-8B', n_rounds_expected=200),
}
CSV = f'{ROOT}/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv'
GS = {'w': 128, 'k': 128, 'v': 128}
K_MAX, SEED_N = 25, 520
PRIMARY = ('5.155', '5.762')
JOINT = ['cap_gain', 'cap_gain_rank', 'score_rank', 'cap_proximity', 'first_k', 'hv_mag']
RIVALS = JOINT[1:]
ATT = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj']
MLP = ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
HV_NODES = 17


def jd(o):
    return json.dumps(o, default=lambda x: x.item() if hasattr(x, 'item') else str(x))


def canon(a):
    return json.dumps(a, sort_keys=True, separators=(',', ':'))


def sha(a):
    return hashlib.sha256(canon(a).encode()).hexdigest()


def features(a, cfg):
    f = []
    for lin in cfg['linear']:
        for b in a['q']['w'][lin]:
            f.append(int(b) if isinstance(b, (int, float)) else int(b[0]) * 100000 + int(b[1]))
    for t in ('k', 'v'):
        f += [int(b) * 100000 + int(g) for b, g in a['q'][t]]
    for t in ('k', 'v'):
        f += [int(x) for x in a.get('p', {}).get(t, [0] * len(a['q'][t]))]
    return f


def hamming(Xa, Xb, chunk=8):
    out = np.empty((len(Xa), len(Xb)), dtype=np.int32)
    for s in range(0, len(Xa), chunk):
        out[s:s + chunk] = (Xa[s:s + chunk, None, :] != Xb[None, :, :]).sum(-1)
    return out


def tiekey(i, hashes, ids):
    return (hashes[i], int(ids[i]))


# ---------------------------------------------------------------- policies (never see current-round scores)
def greedy_gain(G, k, hashes, ids):
    """G: (n, C) nonnegative gains. Greedy max of sum_c max_{i in S} G[i, c]; ties (incl. zero marginal) by hash, ID."""
    n, C = G.shape
    cur = np.zeros(C); sel = []; total = 0.0
    order = sorted(range(n), key=lambda i: tiekey(i, hashes, ids))
    while len(sel) < min(k, n):
        best, bi = -1.0, None
        for i in order:
            if i in sel: continue
            d = float(np.maximum(G[i] - cur, 0).sum())
            if d > best + 1e-15: best, bi = d, i
        sel.append(bi); total += best; cur = np.maximum(cur, G[bi])
    return sel, total


def rank_by(score, k, hashes, ids):
    """ascending score, ties by hash, ID"""
    return sorted(range(len(score)), key=lambda i: (score[i],) + tiekey(i, hashes, ids))[:k]


def hv_grid(Cc):
    return [np.unique(np.quantile(Cc[:, q], np.linspace(0, 1, HV_NODES))) for q in range(Cc.shape[1])]


def staircase(gr, Cp, yp, yref, normalize=True):
    """elite_search.py staircase R and cell areas AR on grid gr from prior points (costs Cp, values yp)"""
    nax = len(gr)
    ar = [np.diff(np.r_[g, g[-1]]) for g in gr]; AR = ar[0]
    for q in range(1, nax): AR = np.multiply.outer(AR, ar[q])
    if normalize and AR.sum() > 0: AR = AR / AR.sum()
    R = np.full(AR.shape, np.inf)
    ix = [np.searchsorted(gr[q], Cp[:, q], 'left') for q in range(nax)]
    okm = np.all([ix[q] < len(gr[q]) for q in range(nax)], 0)
    if okm.any(): np.minimum.at(R, tuple(ix[q][okm] for q in range(nax)), yp[okm])
    for q in range(nax): R = np.minimum.accumulate(R, q)
    R = np.where(np.isfinite(R), R, yref)
    return AR, R


def hv_select(Cc, mu, Cp, yp, k, hashes, ids):
    """greedy magnitude HVI (tie 0) with Kriging believer; zero-value fill by hash, ID"""
    gr = hv_grid(Cc); nax = len(gr)
    AR, R = staircase(gr, Cp, yp, float(yp.max()))
    ci = [np.minimum(np.searchsorted(gr[q], Cc[:, q], 'left'), len(gr[q]) - 1) for q in range(nax)]
    sel = []
    order = sorted(range(len(mu)), key=lambda i: tiekey(i, hashes, ids))
    while len(sel) < min(k, len(mu)):
        best, bi = -1.0, None
        for i in order:
            if i in sel: continue
            sl = tuple(slice(ci[q][i], None) for q in range(nax))
            v = float((AR[sl] * np.maximum(R[sl] - mu[i], 0)).sum())
            if v > best + 1e-18: best, bi = v, i
        sel.append(bi)
        sl = tuple(slice(ci[q][bi], None) for q in range(nax)); R[sl] = np.minimum(R[sl], mu[bi])
    return sel


def forecast(Xb, Xh, Jh):
    Hh = hamming(Xb, Xh); mn = Hh.min(1)
    return np.array([Jh[Hh[i] == mn[i]].mean() for i in range(len(Xb))])


def select_all(Xb, Bb, Cb, hb, ids, capB, inc_score, Xh, Jh, Ch, k):
    """all shortlists for one round. Uses features, bytes, costs of the batch and PRIOR rows/scores only."""
    tm = {}
    t = time.process_time(); pred = forecast(Xb, Xh, Jh); t_fc = time.process_time() - t
    fits = Bb[:, None] <= capB[None, :]                               # (n, C)
    G = np.where(fits, np.maximum(0.0, 1.0 - pred[:, None] / inc_score[None, :]), 0.0)
    S = {}
    t = time.process_time(); S['cap_gain'], gval = greedy_gain(G, k, hb, ids); tm['cap_gain'] = time.process_time() - t
    t = time.process_time(); S['cap_gain_rank'] = rank_by(-G.sum(1), k, hb, ids); tm['cap_gain_rank'] = time.process_time() - t
    t = time.process_time(); S['score_rank'] = rank_by([(0 if fits[i].any() else 1, pred[i]) for i in range(len(pred))], k, hb, ids)
    tm['score_rank'] = time.process_time() - t
    slack = np.where(fits, capB[None, :] - Bb[:, None], np.inf).min(1)
    t = time.process_time(); S['cap_proximity'] = rank_by(slack, k, hb, ids); tm['cap_proximity'] = time.process_time() - t
    S['first_k'] = list(np.argsort(ids, kind='stable')[:k]); tm['first_k'] = 0.0
    t = time.process_time(); S['hv_mag'] = hv_select(Cb, np.log(pred), Ch, np.log(Jh), k, hb, ids); tm['hv_mag'] = time.process_time() - t
    t = time.process_time()
    S['bytes_under_cap'] = {c: rank_by([(0, -Bb[i]) if fits[i, c] else (1, 0) for i in range(len(Bb))], k, hb, ids)
                            for c in range(len(capB))}
    tm['bytes_under_cap'] = time.process_time() - t
    return S, dict(pred=pred, fits=fits, G=G, greedy_value=gval, cpu_s=tm, forecast_cpu_s=t_fc)


# ---------------------------------------------------------------- timing / decisions
def first_hit(hit_rounds_cum):
    """hit_rounds_cum: list of (hit: bool, cum_evals) per round in order -> T or None"""
    for h, T in hit_rounds_cum:
        if h: return T
    return None


def cell_lead(T_cg, T_rivals, H):
    """lead of cap_gain over the fastest rival; None when cap_gain misses (no win possible)"""
    if T_cg is None: return None, None
    fin = {p: T for p, T in T_rivals.items() if T is not None}
    if fin:
        p = min(fin, key=lambda q: (fin[q], RIVALS.index(q)))
        return fin[p] - T_cg, p
    return H - T_cg, 'all_censored'


def decide(cells, checks_ok):
    """cells: list of dicts with informative, T_cg, lead. Returns indicators or None (withheld)."""
    if not checks_ok or len(cells) != 4 or not all(c['informative'] for c in cells):
        return None
    win = int(all(c['T_cap_gain'] is not None and c['lead'] is not None and c['lead'] >= K_MAX for c in cells))
    kill = int(all(not (c['lead'] is not None and c['lead'] > 0) for c in cells))
    return {'both_targets_both_traces_save_one_batch': win, 'no_target_cell_has_evaluation_lead': kill}


def hv_exact_union(C, y, cref, yref):
    """exact hypervolume of union of boxes [C_p, cref] x [y_p, yref] by inclusion-exclusion"""
    n = len(y); tot = 0.0
    for r in range(1, n + 1):
        for sub in itertools.combinations(range(n), r):
            lo = C[list(sub)].max(0); yl = y[list(sub)].max()
            v = np.prod(np.maximum(cref - lo, 0)) * max(yref - yl, 0)
            tot += (-1) ** (r + 1) * v
    return tot


def sanity_tests():
    ck = {}
    G = np.array([[0.9, 0.0], [0.8, 0.0], [0.0, 0.7]])
    s, v = greedy_gain(G, 2, ['a', 'b', 'c'], [0, 1, 2])
    ck['known_answer_greedy_picks_0_2'] = sorted(s) == [0, 2]
    ck['known_answer_value_1.6'] = abs(v - 1.6) < 0.1 and abs(float(G[s].max(0).sum()) - 1.6) < 0.1
    Bb = np.array([100, 101, 50]); capB = np.array([100, 120])
    fits = Bb[:, None] <= capB[None, :]
    ck['exact_cap_inclusion'] = bool(fits[0, 0]) and not bool(fits[1, 0]) and bool(fits[1, 1])
    # planted late hit vs right-censored miss: 10 rounds of 25, cap_gain hits in round 9, rivals never
    cum = list(np.cumsum([25] * 10)); H = int(cum[-1])
    T_cg = first_hit([(r == 8, int(cum[r])) for r in range(10)])
    lead, who = cell_lead(T_cg, {p: None for p in RIVALS}, H)
    ck['planted_late_hit_lead_25'] = T_cg == 225 and lead == 25 and who == 'all_censored'
    lead2, _ = cell_lead(None, {p: (100 if p == 'first_k' else None) for p in RIVALS}, H)
    ck['censored_miss_cannot_win'] = lead2 is None
    cells = [dict(informative=True, T_cap_gain=225, lead=25)] * 4
    ck['decision_boundary_inclusive'] = decide(cells, True) == {'both_targets_both_traces_save_one_batch': 1,
                                                                 'no_target_cell_has_evaluation_lead': 0}
    ck['decision_withheld_if_uninformative'] = decide(cells[:3] + [dict(informative=False, T_cap_gain=None, lead=None)], True) is None
    # hypervolume: grid quadrature equals exact union of boxes when the grid nodes are the coordinates + reference
    C = np.array([[1.0, 3.0, 2.0], [2.0, 1.0, 3.0], [3.0, 2.0, 1.0], [2.5, 2.5, 2.5]]); y = np.array([0.5, 1.0, 1.5, 0.2])
    cref = np.array([4.0, 4.0, 4.0]); yref = 2.0
    gr = [np.unique(np.r_[C[:, q], cref[q]]) for q in range(3)]
    AR, R = staircase(gr, C, y, yref, normalize=False)
    hq = float((AR * (yref - R)).sum()); he = hv_exact_union(C, y, cref, yref)
    ck['hv_quadrature_equals_exact_union'] = abs(hq - he) < 1e-9
    ck['hv_values'] = [hq, he]
    return ck


# ---------------------------------------------------------------- archive
def load_archive(name, caps_gib, log):
    P = ARCH[name]; ck = {}
    cfg = json.load(open(P['cfg']))[P['model']]
    S = json.load(open(P['dir'] + '/iter_200.stats')); Hh = json.load(open(P['dir'] + '/iter_history.json'))
    A = S['archive']; N = len(A)
    keys = sorted((k for k in Hh if k.isdigit()), key=int)
    na = [int(Hh[k]['n_archive']) for k in keys]
    nr = len(keys)
    ck['logged_rounds_expected'] = nr == P['n_rounds_expected'] and keys == [str(i) for i in range(1, nr + 1)]
    ck['protocol_constant'] = all(Hh[k]['protocol'] == S['protocol'] for k in keys)
    bnd = [SEED_N] + na
    ck['append_boundaries_increasing'] = all(bnd[i + 1] > bnd[i] for i in range(nr))
    lens = [bnd[i + 1] - bnd[i] for i in range(nr)]
    ck['round_lengths_le_50'] = max(lens) <= 50
    # seed boundary: the seed file named inside the archive itself
    try:
        seedf = os.path.join(ROOT, S['elite_search']['seed_stats'][0]); SA = json.load(open(seedf))['archive']
        ck['seed_rows_520_match_seed_file'] = len(SA) == SEED_N and all(canon(SA[i][0]) == canon(A[i][0]) for i in range(SEED_N))
    except Exception as e:
        log(f'seed file check failed: {e!r}'); ck['seed_rows_520_match_seed_file'] = False
    ck['first_round_len_50'] = na[0] - SEED_N == 50
    prefix = na[-1]
    ck['archive_rows_vs_prefix'] = (N == prefix) if name == 'qwen-genome' else (N == prefix + 50)
    J = np.array([float(e[1]) for e in A])
    ck['finite_positive_scores'] = bool(np.all(np.isfinite(J)) and np.all(J > 0))
    archs = [e[0] for e in A]
    B = np.array([compute_memory(x, cfg, GS, n_token=16384, residual_length=128, think_residual=32, sink=8) for x in archs], dtype=np.int64)
    numel = {k: int(v[0]) * int(v[1]) for k, v in cfg['linear_shape'].items()}
    tot = sum(numel[n] for n in ATT + MLP) * int(cfg['n_block'])
    ca = np.array([sum(numel[n] * b for n in ATT for b in x['q']['w'][n]) for x in archs]) / tot
    cm = np.array([sum(numel[n] * b for n in MLP for b in x['q']['w'][n]) for x in archs]) / tot
    ckv = np.array([float(e[3]) for e in A])
    ck['wbits_split_matches_archive'] = bool(np.allclose(ca + cm + 32 / GS['w'], [float(e[2]) for e in A], atol=1e-6))  # archived wbits include the g128 scale+zero (0.25 bit)
    C = np.column_stack([ca, cm, ckv])
    X = np.array([features(x, cfg) for x in archs], dtype=np.int64)
    hashes = [sha(x) for x in archs]
    proto = S['protocol']; es = S.get('elite_search', {})
    meta = dict(model=P['model'], rows=N, logged_rounds=nr, prefix_rows=prefix, round_lengths=lens,
                sampler=es.get('sampler'), acq=es.get('acq'), hvi_select=es.get('hvi_select'), hvi_model=es.get('hvi_model'),
                protocol=dict(dataset=proto.get('dataset'), loss_func=proto.get('loss_func'), n_sample=proto.get('n_sample'),
                              attn_sink=proto.get('attn_sink'), residual_length=proto.get('residual_length')),
                kv_groups=sorted({int(g) for x in archs[:SEED_N] for t in ('k', 'v') for _, g in x['q'][t]}),
                w_bits=sorted({int(b) for x in archs for n in ATT + MLP for b in x['q']['w'][n]}))
    return dict(cfg=cfg, A=A, N=N, J=J, B=B, C=C, X=X, hashes=hashes, bnd=bnd, lens=lens, nr=nr, prefix=prefix, checks=ck, meta=meta)


def replay(name, D, capB, caps_str, rounds, log, perm_every=10):
    J, B, C, X, hashes, bnd = D['J'], D['B'], D['C'], D['X'], D['hashes'], D['bnd']
    prefix = D['prefix']; nC = len(capB)
    ck = {'unique_selections': True, 'score_permutation_invariant': True, 'positive_feasible_entering': True,
          'incumbents_within_cap': True}
    # offline targets (verified prefix) and first availability
    tgt, tgt_row, first_avail = {}, {}, {}
    for c in range(nC):
        ok = np.flatnonzero(B[:prefix] <= capB[c]); i = int(ok[np.argmin(J[ok])])
        tgt[c] = float(J[i]); tgt_row[c] = i
        hit_rows = [j for j in ok if J[j] <= tgt[c]]
        fa = None
        for r in range(1, D['nr'] + 1):
            if any(bnd[r - 1] <= j < bnd[r] for j in hit_rows): fa = r; break
        first_avail[c] = dict(round=fa, in_seed=any(j < SEED_N for j in hit_rows), n_tied_rows=len(hit_rows), rows=[int(j) for j in hit_rows])
    tail = {}
    if D['N'] > prefix:
        for c in range(nC):
            ok = np.flatnonzero(B <= capB[c]); tail[caps_str[c]] = dict(full_archive_min=float(J[ok].min()), prefix_min=tgt[c],
                                                                       tail_changes_target=bool(J[ok].min() < tgt[c]))
    pols = JOINT + ['bytes_under_cap', 'oracle', 'full_batch']
    hits = {p: {c: [] for c in range(nC)} for p in pols}
    gain = {p: {c: [] for c in range(nC)} for p in pols}
    best_sel = {p: {c: np.inf for c in range(nC)} for p in pols}
    cpu = {p: 0.0 for p in JOINT + ['bytes_under_cap', 'forecast']}
    sel_rows, round_rows = [], []
    cum = 0; cum_full = 0; rng = np.random.default_rng(0)
    for r in rounds:
        lo, hi = bnd[r - 1], bnd[r]; n = hi - lo; k = min(K_MAX, n)
        ids = np.arange(lo, hi); hb = [hashes[i] for i in ids]
        Bh, Jh = B[:lo], J[:lo]
        inc, inc_s = [], []
        for c in range(nC):
            ok = np.flatnonzero(Bh <= capB[c])
            if len(ok) == 0: ck['positive_feasible_entering'] = False; inc.append(-1); inc_s.append(np.nan); continue
            i = int(ok[np.argmin(Jh[ok])]); inc.append(i); inc_s.append(float(J[i]))
            if not J[i] > 0: ck['positive_feasible_entering'] = False
            if not B[i] <= capB[c]: ck['incumbents_within_cap'] = False
        inc_s = np.array(inc_s)
        S, info = select_all(X[lo:hi], B[lo:hi], C[lo:hi], hb, ids, capB, inc_s, X[:lo], Jh, C[:lo], k)
        for p, t in info['cpu_s'].items(): cpu[p] += t
        cpu['forecast'] += info['forecast_cpu_s']
        lists = {p: S[p] for p in JOINT}
        for p, s in lists.items():
            if len(set(s)) != k: ck['unique_selections'] = False
        for c, s in S['bytes_under_cap'].items():
            if len(set(s)) != k: ck['unique_selections'] = False
        if (r - 1) % perm_every == 0 or len(rounds) == 1:
            # score-permutation invariance: shuffle the current round's and all later scores; selections must not change
            J2 = J.copy(); J2[lo:] = rng.permutation(J2[lo:])
            S2, _ = select_all(X[lo:hi], B[lo:hi], C[lo:hi], hb, ids, capB, inc_s, X[:lo], J2[:lo], C[:lo], k)
            same = all(list(S2[p]) == list(S[p]) for p in JOINT) and all(S2['bytes_under_cap'][c] == S['bytes_under_cap'][c] for c in range(nC))
            if not same: ck['score_permutation_invariant'] = False
        # ---- reveal
        cum += k; cum_full += n
        Jb, Bb = J[lo:hi], B[lo:hi]
        for c in range(nC):
            okc = Bb <= capB[c]; hitmask = okc & (Jb <= tgt[c])
            I = inc_s[c]
            fullbest = float(Jb[okc].min()) if okc.any() else np.inf
            full_g = (I - min(I, fullbest)) / I if okc.any() else 0.0
            def rec(idx):
                m = np.zeros(n, bool); m[list(idx)] = True; m &= okc
                b = float(Jb[m].min()) if m.any() else np.inf
                return b, ((I - min(I, b)) / I if m.any() else 0.0)
            for p in JOINT + ['bytes_under_cap']:
                idx = S['bytes_under_cap'][c] if p == 'bytes_under_cap' else lists[p]
                hits[p][c].append((bool(hitmask[list(idx)].any()), cum))
                b, g = rec(idx); gain[p][c].append(g); best_sel[p][c] = min(best_sel[p][c], b)
            # realized-score oracle: k best realized feasible rows of the full batch
            orc = [i for i in np.argsort(np.where(okc, Jb, np.inf), kind='stable')[:k] if okc[i]]
            hits['oracle'][c].append((bool(hitmask[orc].any()) if orc else False, cum))
            b, g = rec(orc); gain['oracle'][c].append(g); best_sel['oracle'][c] = min(best_sel['oracle'][c], b)
            hits['full_batch'][c].append((bool(hitmask.any()), cum_full))
            gain['full_batch'][c].append(full_g); best_sel['full_batch'][c] = min(best_sel['full_batch'][c], fullbest)
        for p in JOINT:
            sel_rows.append({'archive': name, 'round': r, 'policy': p, 'k': k, 'row_ids': [int(ids[j]) for j in lists[p]]})
        for c in range(nC):
            sel_rows.append({'archive': name, 'round': r, 'policy': 'bytes_under_cap', 'cap_gib': caps_str[c], 'k': k,
                             'row_ids': [int(ids[j]) for j in S['bytes_under_cap'][c]]})
        round_rows.append({'archive': name, 'round': r, 'n_round': n, 'k': k, 'rows': [lo, hi], 'cum_evals': cum,
                           'cum_full': cum_full, 'entering_rows': inc, 'entering_scores': [float(x) for x in inc_s],
                           'greedy_value': info['greedy_value'],
                           'forecast': [float(x) for x in info['pred']], 'candidate_bytes': [int(x) for x in Bb]})
        if len(rounds) == 1:
            smoke_print(name, r, lo, hi, k, n, capB, caps_str, Bb, info, inc, inc_s, S, ids, hits, cum, first_avail, tgt)
        if r % 20 == 0: log(f'{name} round {r} done')
    return dict(checks=ck, tgt=tgt, tgt_row=tgt_row, first_avail=first_avail, tail=tail, hits=hits, gain=gain,
                best_sel=best_sel, cpu=cpu, H=cum, H_full=cum_full, sel_rows=sel_rows, round_rows=round_rows)


def smoke_print(name, r, lo, hi, k, n, capB, caps_str, Bb, info, inc, inc_s, S, ids, hits, cum, first_avail, tgt):
    print(f'archive={name} round={r} seed_bound={SEED_N} append_bounds=[{lo},{hi}) n_round={n} shortlist_size={k}')
    print('cap_bytes=' + jd({caps_str[c]: int(capB[c]) for c in range(len(capB))}))
    print('candidate_bytes=' + jd([int(x) for x in Bb]))
    print('forecast=' + jd([round(float(x), 6) for x in info['pred']]))
    print('entering=' + jd({caps_str[c]: {'row': inc[c], 'score': inc_s[c]} for c in range(len(capB))}))
    for p in JOINT:
        print(f'policy={p} selected_row_ids={[int(ids[j]) for j in S[p]]}')
    for c in range(len(capB)):
        if caps_str[c] in PRIMARY:
            print(f'policy=bytes_under_cap cap={caps_str[c]} selected_row_ids={[int(ids[j]) for j in S["bytes_under_cap"][c]]}')
            print(f'cap={caps_str[c]} target={tgt[c]} first_availability={first_avail[c]["round"]} in_seed={first_avail[c]["in_seed"]} '
                  f'cumulative_evaluations={cum} hit=' + jd({p: hits[p][c][-1][0] for p in hits}))


def summarize(name, D, R_, caps_str):
    out = {}
    nC = len(caps_str)
    for c in range(nC):
        T = {p: first_hit(R_['hits'][p][c]) for p in R_['hits']}
        lead, who = cell_lead(T['cap_gain'], {p: T[p] for p in RIVALS}, R_['H'])
        fa = R_['first_avail'][c]
        informative = (not fa['in_seed']) and fa['round'] is not None and any(T[p] is not None for p in JOINT)
        lead_b = (None if T['cap_gain'] is None else
                  (T['bytes_under_cap'] - T['cap_gain'] if T['bytes_under_cap'] is not None else R_['H'] - T['cap_gain']))
        fullb = R_['gain']['full_batch'][c]; den = sum(fullb)
        out[caps_str[c]] = dict(
            target_score=R_['tgt'][c], target_row=R_['tgt_row'][c], first_available_round=fa['round'], target_in_seed=fa['in_seed'],
            n_tied_target_rows=fa['n_tied_rows'], T=T, censored={p: T[p] is None for p in T}, H=R_['H'], H_full=R_['H_full'],
            fastest_rival=who, lead_vs_fastest=lead, lead_vs_bytes_under_cap=lead_b, informative=informative,
            oracle_headroom=(None if T['cap_gain'] is None or T['oracle'] is None else T['cap_gain'] - T['oracle']),
            final_selected_score={p: (None if not np.isfinite(v) else float(v)) for p, v in R_['best_sel'].items() for v in [v[c]]},
            pooled_gain_recovery_pct=({p: 100 * sum(R_['gain'][p][c]) / den for p in R_['gain']} if den > 0 else None),
            available_gain_sum=den)
    pooled = {}
    den = sum(sum(R_['gain']['full_batch'][c]) for c in range(nC))
    if den > 0:
        pooled = {p: 100 * sum(sum(R_['gain'][p][c]) for c in range(nC)) / den for p in R_['gain']}
    return out, pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', default='all', choices=['all'] + list(ARCH))
    ap.add_argument('--round', type=int, default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0040/results')
    a = ap.parse_args()
    out = os.path.join(a.out, f'smoke_{a.archive}_round{a.round}') if a.smoke else a.out
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f'[{time.time() - t0:7.1f}s] {s}', flush=True)
    st = sanity_tests()
    log('sanity tests: ' + jd(st))
    rows_csv = list(csv.DictReader(open(CSV)))
    caps_str = [r['budget'] for r in rows_csv]
    capB = np.array([math.floor(float(b) * 2 ** 30) for b in caps_str], dtype=np.int64)
    qcfg = json.load(open(ARCH['qwen-genome']['cfg']))['Qwen3-8B']
    csv_mem_ok = all(abs(compute_memory(json.loads(r['arch_json']), qcfg, GS, n_token=16384, residual_length=128, think_residual=32,
                                        sink=8) / 2 ** 30 - float(r['memory_gib'])) < 1e-3 for r in rows_csv)
    glob_ck = {'ten_caps': len(capB) == 10, 'primary_caps_present': all(p in caps_str for p in PRIMARY),
               'csv_memory_recomputed_matches': bool(csv_mem_ok)}
    glob_ck.update({k: v for k, v in st.items() if k != 'hv_values'})
    names = list(ARCH) if a.archive == 'all' else [a.archive]
    res = {'sanity_tests': st, 'global_checks': glob_ck, 'caps_gib': caps_str, 'cap_bytes': [int(x) for x in capB], 'archives': {}}
    cells = []
    for name in names:
        D = load_archive(name, caps_str, log)
        log(f'{name}: {D["N"]} rows, {D["nr"]} logged rounds, prefix {D["prefix"]}; checks {jd(D["checks"])}')
        rounds = [a.round] if a.round else list(range(1, D['nr'] + 1))
        R_ = replay(name, D, capB, caps_str, rounds, log)
        ck = {**D['checks'], **R_['checks']}
        per_cap, pooled = summarize(name, D, R_, caps_str) if not a.smoke else ({}, {})
        res['archives'][name] = dict(checks=ck, meta=D['meta'], tail_sensitivity=R_['tail'], per_cap=per_cap, pooled_gain_recovery_pct=pooled,
                                     cpu_seconds=R_['cpu'], H=R_['H'], H_full=R_['H_full'],
                                     first_availability={caps_str[c]: R_['first_avail'][c] for c in range(len(caps_str))})
        with open(os.path.join(out, f'selections_{name}.jsonl'), 'w') as f:
            for r in R_['sel_rows']: f.write(jd(r) + '\n')
        with open(os.path.join(out, f'rounds_{name}.jsonl'), 'w') as f:
            for r in R_['round_rows']: f.write(jd(r) + '\n')
        with open(os.path.join(out, f'hits_{name}.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['archive', 'round', 'cap_gib', 'policy', 'hit', 'cum_evals', 'recovered_gain'])
            for p in R_['hits']:
                for c in range(len(caps_str)):
                    for j, ((h, T), g) in enumerate(zip(R_['hits'][p][c], R_['gain'][p][c])):
                        w.writerow([name, rounds[j], caps_str[c], p, int(h), T, g])
        if a.smoke:
            print('sanity_checks=' + jd({**glob_ck, **ck}))
        else:
            for cs in PRIMARY:
                pc = per_cap[cs]
                cells.append(dict(archive=name, cap=cs, informative=pc['informative'], T_cap_gain=pc['T']['cap_gain'], lead=pc['lead_vs_fastest']))
    all_ok = all(bool(v) for v in glob_ck.values()) and all(bool(v) for n_ in res['archives'] for v in res['archives'][n_]['checks'].values())
    res['all_checks_passed'] = all_ok
    if not a.smoke and a.archive == 'all':
        res['primary_cells'] = cells
        res['decision'] = decide(cells, all_ok)
        res['decision_withheld'] = res['decision'] is None
        # per-trajectory summary units
        units = {}
        for name in names:
            cc = [c for c in cells if c['archive'] == name]
            units[name] = dict(save_one_batch=int(all(c['T_cap_gain'] is not None and c['lead'] is not None and c['lead'] >= K_MAX for c in cc)),
                               no_lead=int(all(not (c['lead'] is not None and c['lead'] > 0) for c in cc)),
                               informative=all(c['informative'] for c in cc))
        res['trajectory_units'] = units
    res['runtime_s'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, 'summary.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    log(f'all_checks_passed={all_ok} decision={res.get("decision")} runtime {res["runtime_s"]}s')


if __name__ == '__main__':
    main()
