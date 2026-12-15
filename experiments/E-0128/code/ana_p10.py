"""E-0128 p10 analysis (container or login node with numpy; cwd = dir holding p8/ p9/ p10/ cells, e.g. /SSD/actquant_rloop/E-0128).
usage: python3 code/ana_p10.py <out.json> <out.md> [cells_root_prefix='']
JSD_L = mean over traces (gen len >= L/2) of mean JSD over tokens [0, min(L,len)) (cumulative), chunked stride-128, original bf16 teacher (as p8/p9).
Memory(L) = state bytes (+scratch+conv) + KV bytes at L (+QRING+STAGE); J / PK = fixed + kvL(L) from sched121.Sched thresholds at its cap parameter, NOT capped (no eviction).
Families: J = PK-style progressive KV + E-0118 DP state plan (JS*), JG = PK KV + GGA+PW-rule state (JG*), pmkvq = PK + fp32 state, kivi = KV_K4V4 + fp32 state,
gga = GGA+PW K3 (+ its state: E-0118 S20/ALL16 from p8, GGA rule G9/G20/G30 from p10), static = best static joint / state-only / other KV-only (p8 + p9 ST9).
J "table over (M, L)": for each (M, L) the (state, cap-parameter) cell with lowest JSD_L among cells with bytes(L) <= M. Selection on the same 40 traces is optimistic, so every family is also
reported HELD-OUT: choose on odd traces, evaluate on even traces, and vice versa (average of the two)."""
import json, glob, sys, os
import numpy as np
sys.path.insert(0, 'code'); import enc128 as E, sched121 as S, sched118 as S118
E.set_ring('code/reservation.json'); MODEL = json.load(open('code/reservation.json'))['model']; LS = (2048, 4096, 8192, 16384)
lens = np.array(json.load(open('p8/lens40.json'))) if os.path.exists('p8/lens40.json') else np.array(json.load(open('results/p8/lens40.json')))
runs8 = json.load(open('p8/run/runs.json')); idx8 = json.load(open('p8/plans/index.json')); runs10 = json.load(open('p10/run/runs.json'))
JB = {'JS9': 9087840, 'JS15': 14999904, 'JS20': 19999840, 'JS30': 29998688, 'JS40': 39998560, 'JG9': 9088096, 'JG20': 19998304, 'JG30': 29999200}
MS = (40, 48, 56, 64, 80, 96, 128, 160, 200)
def vecs(z, L):
    ids = [i for i in range(len(lens)) if lens[i] >= L // 2]
    return np.array(ids), np.array([z[i, :min(L, lens[i])].mean() for i in ids])
cells = {}
def add(n, fam, lab, z, mem, arm=None, M=None): cells[n] = dict(fam=fam, lab=lab, z=z, mem=mem, arm=arm, M=M)
def pk_mem(M, fixed=None):
    s = S.Sched(MODEL, 'PK', 'PK', M * 1e6, fixed=fixed) if fixed is not None else S.Sched(MODEL, 'PK', 'PK', M * 1e6)
    return lambda L: s.fixed + s.kvL(L) + E.QRING + E.STAGE
def plan_mem(r): return lambda L: r['f3'] + E.RING + E.up(L) * r['f2'] + E.QRING + E.STAGE
def load(f):
    j = json.load(open(f)); z = np.load(f.replace('.json', '.npz'))['jsd']
    return j, z
floor = None
for f in sorted(glob.glob('p8/cells/*.json')):
    j, z = load(f); n = j['id']
    if np.isnan(z.sum()): continue
    if n.startswith('A0'): floor = z; continue
    if n.startswith('PK_'):
        M = int(n.split('_m')[1].split('_')[0]); add('p8:' + n, 'pmkvq', f'PK@{M}', z, pk_mem(M), 'PK', M); continue
    t = n[5:].rsplit('_m1000', 1)[0]
    if t.startswith('U_') or t not in idx8: continue
    fam = idx8[t]['fam']; fam = {'joint': 'static', 'stateonly': 'static', 'kvonly': 'static', 'gga': 'gga'}[fam]
    if t == 'KV_K4V4': fam = 'kivi'
    add('p8:' + n, fam, t, z, plan_mem(runs8[t]))
for f in sorted(glob.glob('p9/cells_sch/SCH_*.json')):
    j, z = load(f); t = j['tag']
    if not t.startswith('ST9') or np.isnan(z.sum()): continue
    m = json.load(open('p9/sch/index.json')).get(t) or json.load(open('p9/schA/index.json')).get(t)
    add('p9:' + t, 'static', t, z, (lambda mm: (lambda L: mm['mem_MB'][str(L)] * 1e6))(m))
for f in sorted(glob.glob('p10/cells/*.json')):
    j, z = load(f); n = j['id']
    if np.isnan(z.sum()): print('NaN', n); continue
    if n.startswith('PLAN_'):
        t = n[5:].rsplit('_m1000', 1)[0]; add('p10:' + n, 'gga', t, z, plan_mem(runs10[t])); continue
    arm = j['arm']; M = j['M']
    if arm == 'PK': add('p10:' + n, 'pmkvq', f'PK@{M}', z, pk_mem(M), 'PK', M)
    elif arm.startswith('JS'): add('p10:' + n, 'J', f'{arm}@{M}', z, pk_mem(M, JB[arm] + S118.SCR + S118.CONV), arm, M)
    elif arm.startswith('JG'): add('p10:' + n, 'JG', f'{arm}@{M}', z, pk_mem(M, JB[arm] + S118.SCR + S118.CONV), arm, M)
assert floor is not None
FAM_ORDER = ['J', 'JG', 'pmkvq', 'kivi', 'gga', 'static']
FAMN = dict(J='J (PK KV + our DP state)', JG='PK KV + GGA+PW-rule state', pmkvq='PM-KVQ (PK, fp32 state)', kivi='KIVI g128 (fp32 state)', gga='GGA+PW K3 (+ its state)', static='best static joint / other fixed')
def best(fams, M, L, sel_idx=None, cache={}):
    """-> (cell name, bytes, per-trace vec over ids (all), ids) lowest mean over sel_idx (subset of positions) among cells with bytes(L) <= M"""
    b = None
    for n, c in cells.items():
        if c['fam'] not in fams: continue
        by = c['mem'](L)
        if by > M * 1e6: continue
        ids, v = vecs(c['z'], L)
        sc = v[sel_idx].mean() if sel_idx is not None else v.mean()
        if b is None or sc < b[0]: b = (sc, n, by, v, ids)
    return b
out = dict(); md = ['# p10: J (progressive KV + our DP state, split chosen per (M, L)) vs fixed-split families at matched memory',
                    '(chunked stride-128 JSD x1e-3 above the W4-only floor, original bf16 teacher, 40 traces, no cap / eviction. "ho" = held-out: choose on one half of the traces, evaluate on the other, averaged; "in" = chosen and evaluated on all.)\n']
for L in LS:
    ids, fv = vecs(floor, L); n = len(ids); a = np.arange(n) % 2 == 0; A = np.where(a)[0]; B = np.where(~a)[0]
    md.append(f'\n## L = {L // 1024}K (n = {n} traces)\n')
    md.append('| M MB | ' + ' | '.join(f'{FAMN[f]} in (MB; cell)' for f in FAM_ORDER) + ' | ho: J | ho: best competitor (fam) | ho gap comp - J (+-SE) | in gap |')
    md.append('|' + '---|' * (len(FAM_ORDER) + 5))
    for M in MS:
        r = {}
        for f in FAM_ORDER:
            r[f] = best((f,), M, L)
        row = [str(M)]
        for f in FAM_ORDER:
            b = r[f]; row.append('—' if b is None else f'{(b[3].mean() - fv.mean()) * 1e3:.3f} ({b[2] / 1e6:.0f}; {cells[b[1]]["lab"]})')
        # held-out
        ho = {}
        for f in FAM_ORDER:
            vals = np.full(n, np.nan)
            for S1, S2 in ((A, B), (B, A)):
                b = best((f,), M, L, S1)
                if b is None: break
                vals[S2] = b[3][S2]
            else: ho[f] = vals
        if 'J' in ho:
            comp = [(f, ho[f]) for f in FAM_ORDER if f != 'J' and f in ho]
            if comp:
                cf, cv = min(comp, key=lambda x: np.nanmean(x[1])); d = cv - ho['J']; se = d.std(ddof=1) / np.sqrt(n)
                row += [f'{(np.nanmean(ho["J"]) - fv.mean()) * 1e3:.3f}', f'{(np.nanmean(cv) - fv.mean()) * 1e3:.3f} ({cf})', f'**{d.mean() * 1e3:+.3f} ± {se * 1e3:.3f}**']
            else: row += ['', '', '']
        else: row += ['—', '', '']
        inn = [(f, r[f]) for f in FAM_ORDER if f != 'J' and r[f] is not None]
        if r['J'] is not None and inn:
            cf, cb = min(inn, key=lambda x: x[1][3].mean()); d = cb[3] - r['J'][3]; row.append(f'{d.mean() * 1e3:+.3f} ± {d.std(ddof=1) / np.sqrt(n) * 1e3:.3f} (vs {cf})')
            out[f'L{L}_M{M}'] = dict(J=dict(cell=r['J'][1], bytes=r['J'][2], excess=float(r['J'][3].mean() - fv.mean())), best=dict(fam=cf, cell=cb[1], bytes=cb[2], excess=float(cb[3].mean() - fv.mean())),
                                  gap_in=float(d.mean()), gap_in_se=float(d.std(ddof=1) / np.sqrt(n)), gap_ho=(float(d.mean()) if False else None),
                                  ho_gap=(float((cv - ho['J']).mean()) if 'J' in ho and comp else None), ho_se=(float((cv - ho['J']).std(ddof=1) / np.sqrt(n)) if 'J' in ho and comp else None),
                                  fam={f: (None if r[f] is None else dict(cell=r[f][1], bytes=r[f][2], excess=float(r[f][3].mean() - fv.mean()))) for f in FAM_ORDER})
        else: row.append('—')
        md.append('| ' + ' | '.join(row) + ' |')
# J split table
md.append('\n## J split table (cell chosen in-sample per (M, L)): state arm, KV cap parameter, KV:state byte ratio at L\n')
md.append('| M MB | ' + ' | '.join(f'L={L // 1024}K' for L in LS) + ' |'); md.append('|---|---|---|---|---|')
for M in MS:
    row = [str(M)]
    for L in LS:
        b = best(('J',), M, L)
        if b is None: row.append('—'); continue
        c = cells[b[1]]; fx = JB[c['arm']] + S118.SCR + S118.CONV; kv = b[2] - fx
        row.append(f'{c["lab"]} ({b[2] / 1e6:.0f} MB, KV:state {kv / fx:.2f})')
    md.append('| ' + ' | '.join(row) + ' |')
json.dump(out, open(sys.argv[1], 'w'), indent=1); open(sys.argv[2], 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
