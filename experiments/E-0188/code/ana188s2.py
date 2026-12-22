"""ana188s2.py OUT.json s2*.jsonl [--stage1 DIR] : E-0188 step-2 scorer (rules frozen in results/prereg_s2.md before any step-2 output).
Arms (per history, same forced window t_b <= n < t_b + W):  A1 = HX1017 R0 (incumbent);  A2 = DPF R0 (width-only DP, full budget);
A3 = DPR R0 (width-only DP, 399,360 B withheld);  A4 = DPR + packed SC8c (SCP);  diagnostics: HXsc = HX1017 + SCP (unfunded), A4i = DPR +
ideal fp64 sidecar (SCI).
Damage of an arm = window-mean KL(ref || arm).  PRIMARY ref = the arm's own job EX (stopq at t_b of the SAME plan: window damage from the plan's
own boundary state, the stage-1 convention, st[i][4]).  SECONDARY ref = the HX1017 job's EX (saved log-probs, klx; E-0187 convention; for HX
rows it is their own EX).
Contrasts (positive = the first-named configuration damages less):
  CB  = 4-3 correction benefit   = D3 - D4         DD = 2-3 donor damage = D3 - D2       EXg = 4-2 exchange = D2 - D4  (= CB - DD)
  INC = 4-1 funded vs incumbent  = D1 - D4         also 2-1 = D1 - D2, 3-1 = D1 - D3, HXsc = D1 - D(HXsc) (stage-1 SC8c reproduction),
  realisability under reduced widths R8 = CB / (D3 - D(A4i)) (ratio of means), relative benefit CB / D3 vs HXsc / D1.
Paired history bootstrap (10,000 resamples, seed 0) within stratum T / S; ratios = ratio of means.
Decisions (primary ref; a rule needs BOTH strata unless stated):
  RETIRE      correction collapses at the reduced widths: CB 95 % CI lo <= 0 in EITHER stratum.
  ADVANCE     not RETIRE, EXg CI lo > 0 and INC CI lo > 0 in both strata, and the secondary ref gives the same sign of the EXg and INC means
              in both strata (else 'reference_sensitive': no advance).
  SELECTIVE   not RETIRE and EXg CI hi < 0 in at least one stratum (donor damage dominates: calibration-only width-conditioned prices next).
  EXCHANGE_NOT_INCUMBENT  not RETIRE, EXg CI lo > 0 in both strata, INC not established (beats the width-only control, not HX1017).
  INCONCLUSIVE otherwise (no directional claim).
  8-bit realisable at reduced widths iff R8 >= 0.8 in both strata (stage-1 rule)."""
import json, sys, os, numpy as np
args = [a for a in sys.argv[1:]]
st1 = None
if '--stage1' in args:
    i = args.index('--stage1'); st1 = args[i + 1]; del args[i:i + 2]
OUT, FILES = args[0], args[1:]
rows = [json.loads(l) for f in FILES for l in open(f) if l.strip()]
ARM = {('HX1017', 'R0'): 'A1', ('DPF', 'R0'): 'A2', ('DPR', 'R0'): 'A3', ('DPR', 'SCP'): 'A4', ('HX1017', 'SCP'): 'HXsc', ('DPR', 'SCI'): 'A4i'}


def win(r):
    m = r['meta']; t_b = r['t_b']; W = m['W']; s0 = max(1, r['stat_from'])
    own = [r['st'][i][4] for i in range(len(r['st'])) if t_b <= s0 + i < t_b + W]
    if r.get('klx') is not None: x = [v for n, v in r['klx'] if t_b <= n < t_b + W]
    elif r['plan'] == 'HX1017': x = own
    else: x = []
    return (float(np.mean(own)) if own else np.nan, len(own)), (float(np.mean(x)) if x else np.nan, len(x))


D = {'own': {}, 'x': {}}; NW = {}
for r in rows:
    a = ARM.get((r['plan'], r['meta']['arm']))
    if a is None: continue
    h = (r['meta']['window'], r['meta']['hid']); (o, no), (x, nx) = win(r)
    D['own'].setdefault(h, {})[a] = o; D['x'].setdefault(h, {})[a] = x; NW[(h, a)] = (no, nx)
rng = np.random.default_rng(0)


def boot(v, w=None):
    v = np.asarray(v, float)
    if not len(v) or not np.all(np.isfinite(v)): return None
    ix = rng.integers(0, len(v), (10000, len(v))); b = v[ix].mean(1)
    if w is not None:
        w = np.asarray(w, float); b = b / w[ix].mean(1); mm = float(v.mean() / w.mean())
    else: mm = float(v.mean())
    return dict(m=mm, lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v))


def stratum(ref, w):
    H = sorted(h for h in D[ref] if h[0] == w and all(a in D[ref][h] for a in ('A1', 'A2', 'A3', 'A4')))
    if not H: return None
    g = lambda a: np.array([D[ref][h].get(a, np.nan) for h in H])
    d = {a: g(a) for a in ('A1', 'A2', 'A3', 'A4', 'HXsc', 'A4i')}
    C = dict(CB=boot(d['A3'] - d['A4']), DD=boot(d['A3'] - d['A2']), EXg=boot(d['A2'] - d['A4']), INC=boot(d['A1'] - d['A4']),
             c21=boot(d['A1'] - d['A2']), c31=boot(d['A1'] - d['A3']), HXsc=boot(d['A1'] - d['HXsc']),
             R8=boot(d['A3'] - d['A4'], d['A3'] - d['A4i']), CB_rel=boot(d['A3'] - d['A4'], d['A3']), HXsc_rel=boot(d['A1'] - d['HXsc'], d['A1']))
    return dict(n=len(H), hist=[h[1] for h in H], damage={a: boot(v) for a, v in d.items()}, contrasts={k: v for k, v in C.items() if v is not None},
                per_hist={a: v.tolist() for a, v in d.items()})


out = {}
for ref in ('own', 'x'):
    out[ref] = {w: stratum(ref, w) for w in ('T', 'S')}
P = out['own']; X = out['x']
ok = all(P[w] is not None for w in ('T', 'S'))
dec = {}
if ok:
    c = lambda w, k, f: P[w]['contrasts'].get(k, {}).get(f, np.nan)
    cx = lambda w, k: (X[w] or {}).get('contrasts', {}).get(k, {}).get('m', np.nan)
    retire = any(c(w, 'CB', 'lo') <= 0 for w in 'TS')
    exg = all(c(w, 'EXg', 'lo') > 0 for w in 'TS'); inc = all(c(w, 'INC', 'lo') > 0 for w in 'TS')
    same = all(np.sign(cx(w, k)) == np.sign(c(w, k, 'm')) for w in 'TS' for k in ('EXg', 'INC'))
    sel = any(c(w, 'EXg', 'hi') < 0 for w in 'TS')
    if retire: v = 'RETIRE'
    elif exg and inc and same: v = 'ADVANCE'
    elif exg and inc: v = 'INCONCLUSIVE_reference_sensitive'
    elif sel: v = 'SELECTIVE'
    elif exg: v = 'EXCHANGE_NOT_INCUMBENT'
    else: v = 'INCONCLUSIVE'
    dec = dict(verdict=v, retire=retire, exchange_both=exg, incumbent_both=inc, secondary_same_sign=same, donor_dominates_any=sel,
               realisable_8bit_reduced=all(c(w, 'R8', 'm') >= 0.8 for w in 'TS'))
out['decision'] = dec
out['window_lengths'] = sorted({v for v in NW.values()})
if st1:      # reproduction: R0 of the HX job vs the stage-1 R0 (same history, plan, forced tokens; different batch composition)
    rep = {}
    for f in sorted(os.listdir(st1)):
        if not (f.startswith('ev') and f.endswith('.jsonl')): continue
        for l in open(f'{st1}/{f}'):
            r = json.loads(l)
            if r['meta']['arm'] in ('R0', 'SC8c'):
                h = (r['meta']['window'], r['meta']['hid']); r['plan'] = 'HX1017'; r['klx'] = None
                rep.setdefault(h, {})[r['meta']['arm']] = win(r)[0][0]
    dd = [abs(D['own'][h]['A1'] - rep[h]['R0']) for h in rep if h in D['own'] and 'A1' in D['own'][h]]
    ds = [(D['own'][h]['A1'] - D['own'][h]['HXsc']) - (rep[h]['R0'] - rep[h]['SC8c']) for h in rep if h in D['own'] and 'HXsc' in D['own'][h] and 'SC8c' in rep[h]]
    out['stage1_reproduction'] = dict(R0_max_abs_diff=max(dd) if dd else None, n=len(dd), sidecar_dKL_diff_mean=float(np.mean(ds)) if ds else None,
                                      sidecar_dKL_diff_maxabs=float(np.max(np.abs(ds))) if ds else None)
json.dump(out, open(OUT, 'w'), indent=1)
f3 = lambda z: f"{z['m']:+.5f} [{z['lo']:+.5f}, {z['hi']:+.5f}]" if z else '-'
for ref in ('own', 'x'):
    for w in ('T', 'S'):
        o = out[ref][w]
        if not o: continue
        print(f'== ref {ref} {w} n {o["n"]}')
        for a, z in o['damage'].items(): print(f'   D({a:4s}) {f3(z)}')
        for k, z in o['contrasts'].items(): print(f'   {k:8s} {f3(z)}')
print('decision', json.dumps(dec)); print('reproduction', json.dumps(out.get('stage1_reproduction')))
