"""E-0116 verdict analyzer (LOCKED before any verdict run; results/verdict_record.json is the verdict of record).

Primary contrast: calibrated SnapKV-D b3 ('snap_b3', seeds k = 0, 1, 2) minus PK (E-0111 results/final/per_unit_final.jsonl, set 'pm', arm 'PK'),
joined on (id, k) over all 1086 pm ids. Rules (prereg Decision table, applied exactly):
  1. completeness: every (id, k) of 1086 ids x 3 seeds needs one PK row and one non-preempted snap_b3 row, and every id an A0 covariate (cov111.json
     a0_len). Any missing / preempted pair -> status 'no_verdict' with the pair list (pairs are re-run, never dropped). Duplicate rows -> error.
  2. d = mean over items of the 3-seed mean difference (unrounded; the cut is evaluated in exact rational arithmetic); SE = sd(item means, ddof 1)
     / sqrt(n). SE > 0.01246 -> 'precision_limited' (no recipe action).
  3. d >= 0.0205 -> 'WIN' (recipe screen) if guards pass: byte audit clean (audit json {"clean": true}) and no A0-length bin with d_bin < -0.03;
     a WIN that fails only a guard -> 'not_advanced' (guard named).  d < 0.0205 -> 'KILL' (scope: calibrated SnapKV-D b3 only, 144.83 MB, fp32
     state, 16K cap).
  4. curve / R-KV (snap_b2, snap_b4, snap_b8, snap_b16, rkv_b3; seed k = 0) vs PK k = 0: paired item differences, normal-approx two-sided p, Holm
     over these 5 pairs at alpha 0.05; an arm with Holm rejection and d > 0 (equivalently its lower bound at its Holm level > 0) is recorded as
     'that recipe open' (never relabels a KILL, never adopted). An incomplete curve arm gets p = 1 and is flagged.
Reported only: item bootstrap 95% CI (10k, seed 116), A0-bin differences (<8K, 8-12K, 12-16K by a0_len), cap-rate differences, b3 seed-0 breakdown.
New-arm rows: jsonl with fields arm, id, k, value (finalize87 score at 16,384), hit_cap, n_gen, preempted (optional n_in, cap, seed).
usage: python verdict116.py --pk per_unit_final.jsonl --cov cov111.json --rows new.jsonl[,more.jsonl] [--audit audit.json] --out verdict_record.json
       python verdict116.py --dry ... (join check on PK rows only; no verdict)"""
import argparse, hashlib, json, math, os
from fractions import Fraction
import numpy as np

WIN_CUT = Fraction(205, 10000)                    # +2.05 points
SE_LIMIT = 0.01246
BIN_LOSS = -0.03
PRIMARY, SEEDS = 'snap_b3', (0, 1, 2)
CURVE = ('snap_b2', 'snap_b4', 'snap_b8', 'snap_b16', 'rkv_b3')
N_IDS = 1086
BINS = (('<8K', 0, 8192), ('8-12K', 8192, 12288), ('12-16K', 12288, 1 << 30))
ALPHA, NBOOT = 0.05, 10000


class JoinError(Exception): pass


def load_pk(rows):
    pk = {}
    for r in rows:
        if r.get('set') != 'pm' or r.get('arm') != 'PK': continue
        key = (r['id'], int(r['k']))
        if key in pk: raise JoinError(f'duplicate PK row {key}')
        pk[key] = r
    return pk


def index_new(rows):
    new = {}
    for r in rows:
        arm = r['arm']
        if arm not in (PRIMARY,) + CURVE and 'scorer' in r and 'b' in r: arm = f'{r["scorer"]}_b{r["b"]}'    # run113 rows: arm 'EV3snap_audit', b 3, scorer snap
        if 'value' not in r and 'correct' in r: r = dict(r, value=r['correct'])                              # score115-style rows
        if arm != r['arm']: r = dict(r, arm=arm)
        key = (arm, r['id'], int(r['k']))
        if key in new: raise JoinError(f'duplicate new row {key}')
        new[key] = r
    return new


def pairs(pk, new, arm, ids, seeds):
    """-> (diffs [n_ids, n_seeds], capdiffs, missing list). A pair is missing if either side is absent or the new row was preempted."""
    D = np.zeros((len(ids), len(seeds))); C = np.zeros_like(D); miss = []
    for i, x in enumerate(ids):
        for j, k in enumerate(seeds):
            a, b = new.get((arm, x, k)), pk.get((x, k))
            if a is None or b is None or a.get('preempted', 0):
                miss.append(dict(id=x, k=k, why='no_new_row' if a is None else ('no_pk_row' if b is None else 'preempted'))); continue
            if a.get('n_in') is not None and b.get('n_in') is not None and int(a['n_in']) != int(b['n_in']):
                raise JoinError(f'prompt length mismatch {arm} {x} k{k}: {a["n_in"]} vs PK {b["n_in"]}')
            if a.get('cap') is not None and int(a['cap']) != 16384: raise JoinError(f'cap {a["cap"]} != 16384 ({arm} {x} k{k})')
            D[i, j] = float(a['value']) - float(b['value']); C[i, j] = float(bool(a['hit_cap'])) - float(bool(b['hit_cap']))
    return D, C, miss


def exact_mean(D):
    """d as an exact rational (values are scores in {0, 1} or finite floats; Fraction(float) is exact)."""
    s = sum(Fraction(float(v)) for v in D.ravel())
    return s / D.size


def se_items(m):
    return float(np.std(m, ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float('nan')


def boot_ci(m, n=NBOOT, seed=116):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(m), size=(n, len(m)))
    bs = m[idx].mean(1); return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def norm_sf(z): return 0.5 * math.erfc(z / math.sqrt(2))


def holm(ps, alpha=ALPHA):
    """Holm step-down: -> (reject flags, adjusted p, per-hypothesis level used)."""
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); rej = [False] * m; adj = [1.0] * m; lev = [alpha / m] * m
    run, stop = 0.0, False
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run; lev[i] = alpha / (m - r)
        if not stop and ps[i] <= alpha / (m - r): rej[i] = True
        else: stop = True
    return rej, adj, lev


def zq(level2):                                    # one-sided normal quantile for a two-sided level (bisection; no scipy dependency)
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 2 * norm_sf(mid) > level2: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def analyze(pk_rows, cov, new_rows, audit=None, ids=None):
    pk = load_pk(pk_rows); new = index_new(new_rows)
    if ids is None: ids = sorted({x for x, _ in pk})
    rec = dict(rules=dict(win_cut=float(WIN_CUT), se_limit=SE_LIMIT, bin_loss=BIN_LOSS, primary=PRIMARY, seeds=list(SEEDS), curve=list(CURVE), alpha=ALPHA,
                          holm_m=len(CURVE), n_ids_required=N_IDS), n_ids=len(ids))
    problems = []
    if len(ids) != N_IDS: problems.append(f'{len(ids)} PK ids, {N_IDS} required')
    nocov = [x for x in ids if x not in cov or cov[x].get('a0_len') is None]
    if nocov: problems.append(f'{len(nocov)} ids without a0_len'); rec['missing_cov'] = nocov
    D, C, miss = pairs(pk, new, PRIMARY, ids, SEEDS)
    rec['primary_missing_pairs'] = miss
    if miss: problems.append(f'{len(miss)} primary pairs missing')
    if problems:
        rec.update(status='no_verdict', reason='; '.join(problems), decision=None); return rec
    m = D.mean(1); d = exact_mean(D); se = se_items(m)
    rec['primary'] = dict(d=float(d), d_exact=f'{d.numerator}/{d.denominator}', net_wins=float(D.sum()), n_pairs=int(D.size), se=se, boot_ci95=boot_ci(m),
                          cap_rate_diff=float(C.mean()), discordance=float((D != 0).mean()),
                          seed_d={int(k): float(D[:, j].mean()) for j, k in enumerate(SEEDS)},
                          b3_seed0_breakdown=dict(d=float(D[:, 0].mean()), se=se_items(D[:, 0])))
    a0 = np.array([cov[x]['a0_len'] for x in ids]); bins = {}
    for name, lo, hi in BINS:
        s = (a0 >= lo) & (a0 < hi)
        bins[name] = dict(n_items=int(s.sum()), d=float(m[s].mean()) if s.any() else None, se=se_items(m[s]) if s.sum() > 1 else None,
                          cap_rate_diff=float(C[s].mean()) if s.any() else None)
    rec['bins'] = bins
    # curve / R-KV (seed 0) with Holm over the 5 pairs
    cur = {}; ps = []
    for arm in CURVE:
        Dc, Cc, mc = pairs(pk, new, arm, ids, (0,))
        if mc:
            cur[arm] = dict(complete=False, n_missing=len(mc)); ps.append(1.0); continue
        v = Dc[:, 0]; dd = float(v.mean()); s = se_items(v); z = dd / s if s > 0 else (math.inf if dd > 0 else (-math.inf if dd < 0 else 0.0))
        p = 2 * norm_sf(abs(z)) if math.isfinite(z) else 0.0
        cur[arm] = dict(complete=True, d=dd, se=s, p=p, cap_rate_diff=float(Cc.mean()), boot_ci95=boot_ci(v)); ps.append(p)
    rej, adj, lev = holm(ps)
    open_ = []
    for i, arm in enumerate(CURVE):
        c = cur[arm]; c.update(holm_reject=rej[i], holm_p=adj[i], holm_level=lev[i])
        if c['complete']: c['lb_at_holm_level'] = c['d'] - zq(lev[i]) * c['se']
        if c['complete'] and rej[i] and c['d'] > 0: open_.append(arm)
    rec['curve'] = cur; rec['open_recipes'] = open_
    rec['curve_incomplete'] = [a for a in CURVE if not cur[a]['complete']]
    # decision
    if se > SE_LIMIT:
        rec.update(status='verdict', decision='precision_limited', action='no recipe action'); return rec
    if d >= WIN_CUT:
        guards = []
        if not (audit or {}).get('clean'): guards.append('byte audit not clean' if audit else 'byte audit record missing')
        bad = [n for n, b in bins.items() if b['d'] is not None and b['d'] < BIN_LOSS]
        if bad: guards.append(f'A0 bin loses > 3 points: {bad}')
        if guards: rec.update(status='verdict', decision='not_advanced', guards_failed=guards, action='WIN not advanced (guard named)')
        else: rec.update(status='verdict', decision='WIN', action='recipe screen WIN: calibrated SnapKV-D b3 advances to the matched-budget control and the charter head-to-head / Suite v1 checks (no D1 adoption)')
        return rec
    rec.update(status='verdict', decision='KILL', action='KILL: retires only calibrated SnapKV-D b3 at 144.83 MB, fp32 state, 16K cap; PK stays'
               + (f'; recipes open (not adopted): {open_}' if open_ else ''))
    return rec


def sha(fn):
    h = hashlib.sha256()
    with open(fn, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''): h.update(ch)
    return h.hexdigest()


def read_jsonl(fns):
    out = []
    for fn in fns:
        with open(fn) as f: out += [json.loads(l) for l in f if l.strip()]
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pk', required=True); p.add_argument('--cov', required=True); p.add_argument('--rows', default=''); p.add_argument('--audit', default='')
    p.add_argument('--out', required=True); p.add_argument('--dry', action='store_true'); p.add_argument('--calib', default=''); p.add_argument('--pool', default='')
    a = p.parse_args()
    pk_rows = read_jsonl([a.pk]); cov = json.load(open(a.cov))
    if a.dry:
        pk = load_pk(pk_rows); ids = sorted({x for x, _ in pk}); per = {}
        for x, k in pk: per.setdefault(x, set()).add(k)
        rec = dict(mode='dry_join', n_pk_rows=len(pk), n_ids=len(ids), ids_with_3_seeds=sum(per[x] == {0, 1, 2} for x in ids),
                   ids_in_cov=sum(x in cov and cov[x].get('a0_len') is not None for x in ids), cov_set_pm=sum(cov.get(x, {}).get('set') == 'pm' for x in ids),
                   preempted=sum(int(r.get('preempted', 0)) > 0 for r in pk.values()), pm_flag=sum(bool(r.get('pm')) for r in pk.values()),
                   max_n_gen=max(r['n_gen'] for r in pk.values()), hit_cap_iff_16384=all((r['n_gen'] >= 16384) == bool(r['hit_cap']) or not r['hit_cap'] for r in pk.values()),
                   n_in_range=[min(r['n_in'] for r in pk.values()), max(r['n_in'] for r in pk.values())],
                   n_in_consistent_across_k=all(len({pk[(x, k)]['n_in'] for k in per[x]}) == 1 for x in ids),
                   pk_acc=float(np.mean([r['value'] for r in pk.values()])),
                   a0_bins={n: sum(lo <= cov[x]['a0_len'] < hi for x in ids) for n, lo, hi in BINS})
        if a.calib:
            cal = []
            for fn in a.calib.split(','): cal += json.load(open(fn))
            rec['calib_ids'] = len(cal); rec['calib_id_overlap'] = len({c['id'] for c in cal} & set(ids))
            if a.pool:
                pool = {x['id']: x for x in json.load(open(a.pool))}
                txt = {pool[x]['user'].strip() for x in ids if x in pool}; rec['pm_ids_in_pool'] = sum(x in pool for x in ids)
                rec['calib_text_overlap'] = sum(c['user'].strip() in txt for c in cal)
        # the analyzer end to end with PK itself as every new arm (d = 0 -> SE 0 -> KILL path), to show the join executes on the real rows
        fake = [dict(arm=arm, id=x, k=k, value=pk[(x, k)]['value'], hit_cap=pk[(x, k)]['hit_cap'], n_gen=pk[(x, k)]['n_gen'], preempted=0, n_in=pk[(x, k)]['n_in'], cap=16384)
                for arm in (PRIMARY,) + CURVE for (x, k) in pk if arm == PRIMARY or k == 0]
        r = analyze(pk_rows, cov, fake, audit=dict(clean=True))
        rec['self_join'] = dict(status=r['status'], decision=r.get('decision'), d=r.get('primary', {}).get('d'), n_pairs=r.get('primary', {}).get('n_pairs'),
                                bins={k: v['n_items'] for k, v in r.get('bins', {}).items()})
    else:
        new_rows = read_jsonl([f for f in a.rows.split(',') if f])
        audit = json.load(open(a.audit)) if a.audit else None
        rec = analyze(pk_rows, cov, new_rows, audit=audit)
        rec['inputs'] = dict(pk=a.pk, pk_sha256=sha(a.pk), cov=a.cov, cov_sha256=sha(a.cov), rows={f: sha(f) for f in a.rows.split(',') if f},
                             audit=a.audit or None, analyzer_sha256=sha(os.path.abspath(__file__)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rec, open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k not in ('primary_missing_pairs', 'curve', 'missing_cov')}, indent=1)[:3000])
