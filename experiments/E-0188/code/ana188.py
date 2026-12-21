"""ana188.py OUT.json ev*.jsonl : E-0188 stage-1 scorer (rules frozen in results/prereg.md before any eval output).
Per history (window, hid) and arm: KL = mean over the W window steps t_b <= n < t_b + W of KL(EX || arm) (st[i][4]); dKL(arm) = KL(R0) - KL(arm)
(positive = better than the deployed HX1017 + quad). Paired history bootstrap (10,000, seed 0) per stratum T / S; ratios = ratio of means.
Arm statistics (arm_stats, pooled over writes / heads / layers): removed share rem/e2, true read-error reduction 1 - rRem/rE (64 recorded future
reads, cross terms included), read share of removed rdE/rE (no cross term, for the E-0185 comparison)."""
import json, sys, numpy as np
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f) if l.strip()]
kl, st = {}, {}
for r in rows:
    m = r['meta']; h = (m['window'], m['hid']); s0 = max(1, r['stat_from']); t_b = m['t_b']; W = m['W']
    w = [r['st'][i][4] for i in range(len(r['st'])) if t_b <= s0 + i < t_b + W]
    kl.setdefault(h, {})[m['arm']] = float(np.mean(w)) if w else np.nan
    if r.get('arm_stats'): st.setdefault(m['window'], {}).setdefault(m['arm'], []).append(r['arm_stats'])
rng = np.random.default_rng(0)


def boot(v, w=None):
    v = np.asarray(v, float)
    if not len(v) or not np.all(np.isfinite(v)): return None
    ix = rng.integers(0, len(v), (10000, len(v))); b = v[ix].mean(1)
    if w is not None:
        w = np.asarray(w, float); b = b / w[ix].mean(1); mm = float(v.mean() / w.mean())
    else: mm = float(v.mean())
    return dict(m=mm, lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v))


ARMS = sorted({a for h in kl for a in kl[h]} - {'R0', 'EX'})
out = {}
for win in ('T', 'S'):
    H = sorted(h for h in kl if h[0] == win)
    if not H: continue
    d = {a: np.array([kl[h]['R0'] - kl[h][a] for h in H]) for a in ARMS if all(a in kl[h] for h in H)}
    diff = lambda x, y: boot(d[x] - d[y]) if x in d and y in d else None
    ratio = lambda x, y: boot(d[x], d[y]) if x in d and y in d else None
    A = {}
    for a in d:
        S = st.get(win, {}).get(a, [])
        agg = lambda k: float(sum(z.get(k, 0.0) for z in S))
        A[a] = dict(dKL=boot(d[a]), over_F=ratio(a, 'F'), rem_share=(agg('rem') / agg('e2')) if agg('e2') else None,
                    read_err_red=(1 - agg('rRem') / agg('rE')) if agg('rE') else None, read_share_removed=(agg('rdE') / agg('rE')) if agg('rE') else None,
                    rem_abs=agg('rem'), target=agg('target'), shortfall_heads=agg('shortfall_heads'), heads=agg('heads'),
                    sc_mismatch=(agg('sc_mis2') / agg('sc_proj2')) ** 0.5 if agg('sc_proj2') else None,
                    h3_res_share=(agg('res2') / agg('c2')) if agg('c2') else None)
    gate = lambda ref, xs: {x: (A[x]['rem_abs'] / A[ref]['rem_abs'] - 1) for x in xs if x in A and ref in A and A[ref]['rem_abs']}
    g_mk = gate('mR', ('mX', 'mV', 'mOB', 'mES', 'mObQ')); g_mv = gate('Lrand', ('Lor', 'Lc', 'Lw'))
    C = {k: v for k, v in {
        'ObQ-ES': diff('ObQ', 'ES'), 'ObQ-Vn': diff('ObQ', 'Vn'), 'ObQ/Xn': ratio('ObQ', 'Xn'), 'ObQ-Vs': diff('ObQ', 'Vs'), 'Vs-Vn': diff('Vs', 'Vn'),
        'OBn-Vn': diff('OBn', 'Vn'), 'CpQ-Vn': diff('CpQ', 'Vn'), 'ObQ-OBn': diff('ObQ', 'OBn'), 'ObQ-CpQ': diff('ObQ', 'CpQ'), 'XQ-Xn': diff('XQ', 'Xn'),
        'Xn-Rn': diff('Xn', 'Rn'), 'ES-Rn': diff('ES', 'Rn'),
        'mX-mR': diff('mX', 'mR'), 'mV-mR': diff('mV', 'mR'), 'mOB-mR': diff('mOB', 'mR'), 'mES-mR': diff('mES', 'mR'), 'mObQ-mR': diff('mObQ', 'mR'),
        'mObQ-mOB': diff('mObQ', 'mOB'), 'mObQ-mV': diff('mObQ', 'mV'),
        'Lor-Lrand': diff('Lor', 'Lrand'), 'Lc-Lrand': diff('Lc', 'Lrand'), 'Lw-Lrand': diff('Lw', 'Lrand'), 'Lc/Lor': ratio('Lc', 'Lor'), 'Lw/Lor': ratio('Lw', 'Lor'),
        'SC8c/SCc': ratio('SC8c', 'SCc'), 'SC8w/SCw': ratio('SC8w', 'SCw'), 'SC8or/SCor': ratio('SC8or', 'SCor'),
        'H3par/F': ratio('H3par', 'F'), 'H3g/F': ratio('H3g', 'F'), 'H3perp/F': ratio('H3perp', 'F'), 'H3g-H3pool': diff('H3g', 'H3pool'),
        'CR': boot(d['CR']) if 'CR' in d else None}.items() if v is not None}
    m_ = lambda k: C[k]['m'] if k in C else np.nan
    mF = A['F']['dKL']['m'] if 'F' in A else np.nan
    # frozen kill rules (prereg.md)
    h1_dead = bool(m_('ObQ-ES') <= 0 or (C.get('ObQ-Vn', {}).get('lo', -1) <= 0) or m_('ObQ/Xn') < 0.5)
    h2_dead = bool(m_('Lor-Lrand') < 0.5 * mF)
    h2_not_dep = bool(m_('Lc/Lor') < 0.7 and m_('Lw/Lor') < 0.7)
    h3_dead = bool(C.get('H3par/F', {}).get('hi', 1) < 0.5)
    h3_nonstat = bool(m_('H3par/F') >= 0.5 and m_('H3g/F') < 0.5)
    dec = dict(F_adequate=bool(A.get('F', {}).get('dKL', {}).get('lo', -1) > 0), gate_mk=g_mk, gate_mk_ok=bool(g_mk) and all(abs(x) <= 0.05 for x in g_mk.values()),
               gate_mv=g_mv, gate_mv_ok=bool(g_mv) and all(abs(x) <= 0.05 for x in g_mv.values()),
               H1_dead=h1_dead, H2_dead=h2_dead, H2_not_deployable=h2_not_dep, H3_dead=h3_dead, H3_not_stationary=h3_nonstat,
               scaling_matches_QERA=bool('ObQ-Vs' in C and C['ObQ-Vs']['lo'] <= 0 <= C['ObQ-Vs']['hi']), QERA_beats_scaling=bool(C.get('ObQ-Vs', {}).get('lo', -1) > 0),
               SC8_realisable={b: bool(m_(f'SC8{b}/SC{b}') >= 0.8) for b in ('c', 'w', 'or') if f'SC8{b}/SC{b}' in C},
               CR_harmful=bool(C.get('CR', {}).get('hi', 1) < 0))
    out[win] = dict(n=len(H), hist=[h[1] for h in H], arms=A, contrasts=C, decisions=dec, per_hist={a: d[a].tolist() for a in d})
for k in ('H1_dead', 'H2_dead', 'H2_not_deployable', 'H3_dead', 'H3_not_stationary'):
    out[k] = any(out[w]['decisions'][k] for w in out if w in ('T', 'S'))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
f3 = lambda c: f"{c['m']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]" if c else '-'
for win in ('T', 'S'):
    if win not in out: continue
    o = out[win]; print(f'== {win} n {o["n"]}')
    print(f'{"arm":7s} {"dKL":28s} {"dKL/F":28s} rem%   readred')
    for a, z in o['arms'].items():
        print(f'{a:7s} {f3(z["dKL"]):28s} {f3(z["over_F"]):28s} {100 * (z["rem_share"] or 0):5.2f} {z["read_err_red"] if z["read_err_red"] is None else round(z["read_err_red"], 3)}'
              + (f' scmis {z["sc_mismatch"]:.3f}' if z['sc_mismatch'] else ''))
    for k, c in o['contrasts'].items(): print(f'   {k:12s} {f3(c)}')
    print('   decisions', json.dumps(o['decisions']))
print({k: out[k] for k in ('H1_dead', 'H2_dead', 'H2_not_deployable', 'H3_dead', 'H3_not_stationary')})
