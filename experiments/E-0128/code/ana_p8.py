"""E-0128 p8 analysis (login node, numpy + matplotlib; cwd = experiments/E-0128).
usage: python3 code/ana_p8.py   (reads results/p8/cells/*.json|npz, results/p8/{lens40.json,run/runs.json,plans/index.json}; writes results/p8/{tables.md,jsd_vs_mem.png,ratio_vs_mem.png,summary.json})
JSD_L = mean over traces (gen length >= L/2) of the mean JSD over trace tokens [0, min(L, len)) (cumulative to output length L; n traces reported);
WIN_L = same over the window [L/2, min(L, len)) (0-2K for L = 2K) for traces longer than the window start + 256.
Memory(L) = state bytes (ledger f3: state + scratch + conv) + KV ring + up(L) x f2 + QRING + STAGE  (KIVI g128 incl. scales/min and the bf16 residual ring);
PK (PM-KVQ-style progressive) = FIXED[PK] (fp32 state) + kvL(L) + QRING + STAGE from sched121.Sched at its cap-M thresholds, but NOT capped (no eviction)."""
import json, glob, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, 'code'); import enc128 as E, sched121 as S
E.set_ring('code/reservation.json'); MODEL = json.load(open('code/reservation.json'))['model']
R = 'results/p8'; LS = (2048, 4096, 8192, 16384); lens = np.array(json.load(open(f'{R}/lens40.json')))
runs = json.load(open(f'{R}/run/runs.json')); idx = json.load(open(f'{R}/plans/index.json'))
FAMN = dict(joint='joint DP', kvonly='KV-only (fp32 state)', stateonly='state-only (K4V4)', gga='GGA+PW K3', pmkvq='PM-KVQ progressive (fp32 state)')
cells = {}
for f in sorted(glob.glob(f'{R}/cells/*.json')):
    j = json.load(open(f)); z = np.load(f.replace('.json', '.npz'))['jsd']
    if np.isnan(z[:, :].sum()): print('NaN in', f); continue
    name = j['id']; cells[name] = dict(j=j, jsd=z)
floor = cells['A0_m0_s128']; assert floor is not None


def cum(z, L):
    sel = [i for i in range(len(lens)) if lens[i] >= L // 2]
    return float(np.mean([z[i, :min(L, lens[i])].mean() for i in sel])), len(sel)


def vec(z, L): return np.array([z[i, :min(L, lens[i])].mean() for i in range(len(lens)) if lens[i] >= L // 2])


def win(z, L):
    a = L // 2 if L > 2048 else 0
    sel = [i for i in range(len(lens)) if lens[i] >= a + 256]
    return float(np.mean([z[i, a:min(L, lens[i])].mean() for i in sel])), len(sel)


def bytes_of(name, L):
    """-> (total, kv, state)"""
    if name.startswith('PLAN_'):
        t = name[5:].rsplit('_m1000', 1)[0]; r = runs[t]; kv = E.RING + E.up(L) * r['f2']; st = r['f3']
        return kv + st + E.QRING + E.STAGE, kv + E.QRING + E.STAGE, st
    if name.startswith('PK_'):
        M = int(name.split('_m')[1].split('_')[0]); s = S.Sched(MODEL, 'PK', 'PK', M * 1e6); kv = s.kvL(L)
        return s.fixed + kv + E.QRING + E.STAGE, kv + E.QRING + E.STAGE, s.fixed
    if name.startswith('A0'): return None
    raise KeyError(name)


rows = []
for name, c in cells.items():
    if name.startswith('A0'): continue
    if name.startswith('PLAN_'): t = name[5:].rsplit('_m1000', 1)[0]; fam = idx[t]['fam']; lab = t
    else: fam = 'pmkvq'; lab = name.split('_s128')[0].replace('PK_m', 'PK@')
    row = dict(name=name, lab=lab, fam=fam, last512=c['j']['last512'], whole=c['j']['whole'], top1=c['j']['top1_512'])
    for L in LS:
        b = bytes_of(name, L); row[f'B{L}'] = b[0]; row[f'kv{L}'] = b[1]; row[f'st{L}'] = b[2]; row[f'J{L}'], row[f'n{L}'] = cum(c['jsd'], L); row[f'W{L}'] = win(c['jsd'], L)[0]; row[f'v{L}'] = vec(c['jsd'], L)
    rows.append(row)
fl = dict(last512=floor['j']['last512'], whole=floor['j']['whole'], **{f'J{L}': cum(floor['jsd'], L)[0] for L in LS}, **{f'W{L}': win(floor['jsd'], L)[0] for L in LS})

# JSD -> accuracy slope: p2u table (A0-teacher frame, SnapKV-D compaction cells included; n = cells with accuracy)
xs, ys = [], []
for ln in open('results/p2s/tables.md').read().split('## ')[1].splitlines():
    p = [x.strip() for x in ln.strip('|').split('|')]
    if len(p) == 6 and '@' in p[0]:
        try: ys.append(float(p[1])); xs.append(float(p[2]) * 1e-3)
        except ValueError: pass
xs, ys = np.array(xs), np.array(ys); A = np.vstack([np.ones_like(xs), xs]).T; (a0, b0), *_ = np.linalg.lstsq(A, ys, rcond=None); SL = -b0 * 1e-3   # pt per 1e-3 JSD
fit_n = len(xs); r_fit = float(np.corrcoef(xs, ys)[0, 1])

out = [f'# p8 tables (JSD x1e-3 = milli-nats vs ORIGINAL bf16 Qwen3.5-4B teacher, chunked stride 128, 40 traces, no eviction / no cap)\n',
       f'- W4-only floor (A0 cell, no KV/state quantization): last512 {fl["last512"]*1e3:.3f}, whole {fl["whole"]*1e3:.3f}; cum JSD_L: ' + ', '.join(f'{L//1024}K {fl[f"J{L}"]*1e3:.3f}' for L in LS),
       f'- cells {len(rows)} (+ floor); NaN cells skipped; JSD -> accuracy slope from the p2u table (n={fit_n}, r={r_fit:.2f}, compaction cells included, A0-teacher frame): {SL:.2f} accuracy pt per 1e-3 JSD (applied to JSD DIFFERENCES only)\n']
summ = dict(floor=fl, slope_pt_per_1e3=SL, L={})
fig, axs = plt.subplots(1, 4, figsize=(22, 4.6), sharey=True); fig2, axs2 = plt.subplots(1, 4, figsize=(22, 3.8), sharey=True)
COL = dict(joint='C3', kvonly='C0', stateonly='C2', gga='C1', pmkvq='C4')
for k, L in enumerate(LS):
    ax = axs[k]; fam_pts = {}
    for r in rows:
        ax.scatter(r[f'B{L}'] / 1e6, (r[f'J{L}'] - fl[f'J{L}']) * 1e3, c=COL[r['fam']], s=18, alpha=.75, label=FAMN[r['fam']] if r['fam'] not in fam_pts else None); fam_pts[r['fam']] = 1
    ax.axhline(0, color='k', ls=':', lw=1)
    def env(sel):
        pts = sorted([(r[f'B{L}'], r[f'J{L}']) for r in rows if sel(r)]); e, best = [], 9e9
        for b, j in pts:
            if j < best: best = j; e.append((b / 1e6, (j - fl[f'J{L}']) * 1e3))
        return e
    ej, ef = env(lambda r: r['fam'] == 'joint'), env(lambda r: r['fam'] != 'joint')
    ax.step(*zip(*ej), where='post', color='C3', lw=1.6); ax.step(*zip(*ef), where='post', color='k', lw=1.2, ls='--')
    ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=0.05); ax.set_title(f'L = {L // 1024}K (n = {rows[0][f"n{L}"]} traces)', fontsize=10); ax.set_xlabel('memory at L [MB]'); ax.grid(alpha=.3)
    if k == 0: ax.set_ylabel('cum. JSD above W4-only floor, x1e-3 (red = joint front, dashed = best fixed-split)', fontsize=8); ax.legend(fontsize=7)
    # table at 9 budgets
    Bs = sorted(r[f'B{L}'] for r in rows); Ms = np.exp(np.linspace(np.log(Bs[0] * 1.001), np.log(Bs[-1]), 9))
    out.append(f'## L = {L // 1024}K  (traces with len >= L/2: {rows[0][f"n{L}"]})\n')
    out.append('| budget MB | best joint (JSD x1e-3, KV:state) | best fixed-split (family, plan, JSD x1e-3, KV:state) | gap x1e-3 | predicted acc gap (pt) | best KV-only | best state-only | best GGA | best PM-KVQ |')
    out.append('|---|---|---|---|---|---|---|---|---|')
    res = []
    for M in Ms:
        def best(sel):
            ok = [r for r in rows if sel(r) and r[f'B{L}'] <= M]
            return min(ok, key=lambda r: r[f'J{L}']) if ok else None
        bj = best(lambda r: r['fam'] == 'joint'); bf = best(lambda r: r['fam'] != 'joint'); bfam = {f: best(lambda r, f=f: r['fam'] == f) for f in FAMN}
        fmt = lambda r: '-' if r is None else f'{r["lab"]} {r[f"J{L}"]*1e3:.3f} ({r[f"kv{L}"]/r[f"st{L}"]:.2f})'
        gap = None if (bj is None or bf is None) else (bf[f'J{L}'] - bj[f'J{L}']) * 1e3
        se = None if gap is None else float(np.std(bf[f'v{L}'] - bj[f'v{L}'], ddof=1) / np.sqrt(len(bj[f'v{L}'])) * 1e3)
        pa = None if gap is None else ('n.s.' if abs(gap) < 2 * se else (f'{gap*SL:+.1f}' if abs(gap * SL) <= 20 else f'{gap*SL:+.0f} (>20, outside the linear fit range)'))
        out.append(f'| {M/1e6:.1f} | {fmt(bj)} | {bf["fam"] if bf else "-"} {fmt(bf)} | {"-" if gap is None else f"{gap:+.3f} ± {se:.3f}"} | {pa} | ' + ' | '.join(fmt(bfam[f]) for f in ('kvonly', 'stateonly', 'gga', 'pmkvq')) + ' |')
        res.append(dict(M=M, joint=bj and bj['lab'], fixed=bf and bf['lab'], fixed_fam=bf and bf['fam'], gap=gap, gap_se=se, ratio_joint=bj and bj[f'kv{L}'] / bj[f'st{L}'], ratio_fixed=bf and bf[f'kv{L}'] / bf[f'st{L}'],
                       acc_gap=None if gap is None else gap * SL, jsd_joint=bj and bj[f'J{L}'], jsd_fixed=bf and bf[f'J{L}']))
    out.append('')
    summ['L'][L] = res
    ax2 = axs2[k]; ok = [r for r in res if r['ratio_joint']]
    ax2.plot([r['M'] / 1e6 for r in ok], [r['ratio_joint'] for r in ok], 'o-', color='C3', label='best joint plan'); ok = [r for r in res if r['ratio_fixed']]
    ax2.plot([r['M'] / 1e6 for r in ok], [r['ratio_fixed'] for r in ok], 's--', color='k', label='best fixed-split'); ax2.set_xscale('log'); ax2.set_yscale('log'); ax2.set_xlabel('memory budget [MB]'); ax2.set_title(f'L = {L // 1024}K'); ax2.grid(alpha=.3)
    if k == 0: ax2.set_ylabel('KV : state bytes of the best plan'); ax2.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f'{R}/jsd_vs_mem.png', dpi=110); fig2.tight_layout(); fig2.savefig(f'{R}/ratio_vs_mem.png', dpi=110)
# window JSD table of the interesting plans
out.append('## per-length-window JSD x1e-3 (window = [L/2, L); 0-2K for L = 2K) of selected plans\n')
out.append('| plan | fam | ' + ' | '.join(f'{(0 if L == 2048 else L // 2048)}-{L // 1024}K' for L in LS) + ' | last512 | top1 |'); out.append('|---|---|' + '---|' * 6)
for r in sorted(rows, key=lambda r: (r['fam'], r['B4096'])): out.append(f'| {r["lab"]} | {r["fam"]} | ' + ' | '.join(f'{r[f"W{L}"]*1e3:.3f}' for L in LS) + f' | {r["last512"]*1e3:.3f} | {r["top1"]:.4f} |')
out.append('\n## all cells: bytes (MB) at L = 2K / 4K / 8K / 16K, state MB\n'); out.append('| plan | fam | MB@2K | MB@4K | MB@8K | MB@16K | state MB | cumJSD@2K | @4K | @8K | @16K |'); out.append('|---|---|---|---|---|---|---|---|---|---|---|')
for r in sorted(rows, key=lambda r: (r['fam'], r['B4096'])): out.append(f'| {r["lab"]} | {r["fam"]} | ' + ' | '.join(f'{r[f"B{L}"]/1e6:.1f}' for L in LS) + f' | {r["st4096"]/1e6:.1f} | ' + ' | '.join(f'{r[f"J{L}"]*1e3:.3f}' for L in LS) + ' |')
open(f'{R}/tables.md', 'w').write('\n'.join(out)); json.dump(summ, open(f'{R}/summary.json', 'w'), indent=1, default=float); print('\n'.join(out[:60]))
# spot-check pairs (step 4): predicted gap at the pair's output length
byl = {r['lab']: r for r in rows}; pp = {}
for a, b, L in (('J53917', 'ST_K4_u4', 2048), ('J60101', 'GGA_K3_S20', 8192), ('J66350', 'GGA_K3_ALL16', 16384), ('J53917', 'ST_K4_u2', 4096)):
    pp[f'{a}|{b}'] = dict(jj=byl[a][f'J{L}'] * 1e3, jf=byl[b][f'J{L}'] * 1e3, pred=(byl[b][f'J{L}'] - byl[a][f'J{L}']) * 1e3 * SL, MB_joint=byl[a][f'B{L}'] / 1e6, MB_fixed=byl[b][f'B{L}'] / 1e6)
json.dump(pp, open(f'{R}/pairs_pred.json', 'w'), indent=1); print(pp)
