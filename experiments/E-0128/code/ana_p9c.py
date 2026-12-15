"""E-0128 p9 (c) analysis (container, numpy; cwd /SSD/actquant_rloop/E-0128). usage: python3 code/ana_p9c.py <out.json> <out.md>
JSD_L = mean over traces (len >= L/2) of the mean JSD over tokens [0, min(L, len)) (cumulative to length L), as p8. Bytes at L = ledger (plan: f3 + RING + up(L) f2 + QRING + STAGE; PK: fixed + kvL(L) + QRING + STAGE;
schedule / ST9 cells: mem_MB[L] of their json = the plan active at L). Matched memory: comparator bytes(L) <= schedule budget M (and the schedule's own bytes(L) <= M, else 'over').
Comparator families: kvonly (KIVI g128 = KV_K4V4 + fp32 state and the other K/V widths), stateonly, gga (GGA+PW K3), pmkvq (PK@M' progressive, fp32 state), joint8 (p8 static joint picks), joint9 (new static picks ST9_*)."""
import json, glob, sys
import numpy as np
sys.path.insert(0, 'code'); import enc128 as E, sched121 as S
E.set_ring('code/reservation.json'); MODEL = json.load(open('code/reservation.json'))['model']; LS = (2048, 4096, 8192, 16384)
lens = np.array(json.load(open('results/p8/lens40.json'))); runs = json.load(open('p8/run/runs.json')); idx8 = json.load(open('p8/plans/index.json')); import os
PRE = sys.argv[3] if len(sys.argv) > 3 else ''
idx9 = json.load(open('p9/sch/index.json'))
if os.path.exists('p9/schA/index.json'): idx9.update(json.load(open('p9/schA/index.json')))
def vec(z, L): return np.array([z[i, :min(L, lens[i])].mean() for i in range(len(lens)) if lens[i] >= L // 2])
cells = {}
for f in sorted(glob.glob('p8/cells/*.json')):
    j = json.load(open(f)); z = np.load(f.replace('.json', '.npz'))['jsd']
    if np.isnan(z.sum()): continue
    n = j['id']
    if n.startswith('A0'): fam = 'floor'; lab = 'A0'
    elif n.startswith('PK_'): fam = 'pmkvq'; lab = n.split('_s128')[0].replace('PK_m', 'PK@')
    else:
        t = n[5:].rsplit('_m1000', 1)[0]; fam = {'joint': 'joint8'}.get(idx8[t]['fam'], idx8[t]['fam']); lab = t
    cells[n] = dict(fam=fam, lab=lab, z=z, src='p8')
for f in sorted(glob.glob('p9/cells_sch/SCH_*.json')):
    j = json.load(open(f)); z = np.load(f.replace('.json', '.npz'))['jsd']; t = j['tag']; m = idx9[t]
    if m['kind'] == 'sched' and not t.startswith(f'S_{PRE}M'): continue
    fam = {'sched': 'sched', 'static': 'joint9', 'ka': 'ka'}[m['kind']]; cells['SCH_' + t] = dict(fam=fam, lab=t, z=z, src='p9', meta=m)
def mem(n, L):
    c = cells[n]
    if c['src'] == 'p9': return c['meta']['mem_MB'][str(L)] * 1e6
    if c['fam'] == 'pmkvq':
        M = int(n.split('_m')[1].split('_')[0]); s = S.Sched(MODEL, 'PK', 'PK', M * 1e6); return s.fixed + s.kvL(L) + E.QRING + E.STAGE
    r = runs[c['lab']]; return r['f3'] + E.RING + E.up(L) * r['f2'] + E.QRING + E.STAGE
floor = {L: vec(cells['A0_m0_s128']['z'], L) for L in LS}
out = []; md = ['# p9 (c): joint length schedule vs fixed-split families at matched memory (chunked stride-128 JSD x1e-3, original bf16 teacher, no cap / eviction)\n',
                'excess = JSD_L - W4-only floor; gap = best comparator - schedule (positive = schedule better), paired SE over traces; "over" = schedule bytes at L exceed its budget M (no feasible plan)\n']
for L in LS:
    md.append(f'\n## L = {L // 1024}K (n = {len(floor[L])} traces)\n\n| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |\n|---|---|---|---|---|---|---|')
    for M in (40, 60, 90, 130, 200):
        sn = f'SCH_S_{PRE}M{M}'
        if sn not in cells: continue
        sv = vec(cells[sn]['z'], L); sb = mem(sn, L); over = sb > M * 1e6 * 1.0005
        def best(fams):
            b = None
            for n, c in cells.items():
                if c['fam'] not in fams or mem(n, L) > M * 1e6: continue
                v = vec(c['z'], L)
                if b is None or v.mean() < b[1].mean(): b = (n, v, mem(n, L))
            return b
        fx = best(('kvonly', 'stateonly', 'gga', 'pmkvq')); j9 = best(('joint9',)); j8 = best(('joint8',)); jj = min([x for x in (j9, j8) if x], key=lambda x: x[1].mean(), default=None)
        fam_best = {f: best((f,)) for f in ('kvonly', 'stateonly', 'gga', 'pmkvq')}
        ex = lambda v: (v - floor[L]).mean() * 1e3
        row = dict(L=L, M=M, sched=cells[sn]['lab'], sched_ex=ex(sv), sched_MB=sb / 1e6, over=bool(over))
        def gap(b):
            if b is None: return None, None
            d = b[1] - sv; return float(d.mean() * 1e3), float(d.std(ddof=1) / np.sqrt(len(d)) * 1e3)
        g_fx, s_fx = gap(fx); g_j, s_j = gap(jj)
        row.update(fixed=None if fx is None else (cells[fx[0]]['lab'], cells[fx[0]]['fam'], fx[2] / 1e6, ex(fx[1])), gap_fixed=g_fx, se_fixed=s_fx,
                   joint=None if jj is None else (cells[jj[0]]['lab'], jj[2] / 1e6, ex(jj[1])), gap_joint=g_j, se_joint=s_j,
                   fams={f: (None if b is None else (cells[b[0]]['lab'], round(b[2] / 1e6, 1), round(ex(b[1]), 3))) for f, b in fam_best.items()})
        out.append(row)
        f = lambda b: '-' if b is None else f"{cells[b[0]]['lab']} ({b[2] / 1e6:.1f}) {ex(b[1]):.3f}"
        md.append(f"| {M} | {cells[sn]['lab']} ({sb / 1e6:.1f}{' OVER' if over else ''}) {ex(sv):.3f} | {f(j9)} | {f(fx)} | " + ('-' if g_fx is None else f'{g_fx:+.3f} ± {s_fx:.3f}') + ' | ' + ('-' if g_j is None else f'{g_j:+.3f} ± {s_j:.3f}') +
                  ' | ' + '; '.join(f'{k}: {f(b)}' for k, b in fam_best.items() if b) + ' |')
json.dump(out, open(sys.argv[1], 'w'), indent=1, default=float); open(sys.argv[2], 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
