"""E-0129 p1 analysis (CPU, numpy / scipy / matplotlib). Reads stored records only. usage: python3 ana129.py (cwd = experiments/E-0129)
Writes results/fig_*.png, results/*.csv, results/numbers.json."""
import json, os, re, math, collections, csv
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

E = '..'; R = 'results'; os.makedirs(R, exist_ok=True)
N = {}
def wcsv(name, header, rows):
    with open(f'{R}/{name}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

# ------------------------------------------------------------------ constants (E-0128 enc128.py / bytes116.py)
NL, NKV, D, NG, NH = 8, 4, 256, 24, 32
TOK_BF16 = 32768; RING = 8388928
def kv_tok(b): return TOK_BF16 if b == 16 else NL * NKV * D * 2 * b // 8 + NL * NKV * D * 4 // 128 + NL * NKV * 4 * (D // 128)   # = 16384 b/8 + 256 + 64
def up128(n): return (n + 127) // 128 * 128
def kv_bytes(b, L): return TOK_BF16 * L if b == 16 else RING + up128(L) * kv_tok(b)
CONV = 1179648; SCR = 2162688; FP32 = 50331648
STATE = {'fp32': FP32 + CONV, 'bf16 (plain)': FP32 // 2 + CONV, 'ALL16 (fp16 codec)': 26787936 + SCR + CONV, 'S30': 29998688 + SCR + CONV,
         'S20': 19999840 + SCR + CONV, 'SPK (GGA+PW, S-9)': 9088000 + SCR + CONV}
KVW = [16, 4, 3, 2]

# ------------------------------------------------------------------ A1 memory ledger
rows = []
for L in (1024, 2048, 4096, 8192, 16384, 32768):
    for b in KVW:
        for sn, sv in STATE.items():
            kv = kv_bytes(b, L); rows.append([L, b, sn, kv, sv, kv + sv, round(kv / (kv + sv), 4)])
wcsv('A1_ledger', ['L_tokens', 'kv_width', 'state', 'kv_bytes', 'state_bytes(incl conv)', 'total', 'kv_share'], rows)
cross = []
for b in KVW:
    for sn, sv in STATE.items():
        lo, hi = 1, 1 << 20
        while lo < hi:
            m = (lo + hi) // 2
            if kv_bytes(b, m) >= sv: hi = m
            else: lo = m + 1
        cross.append([b, sn, lo])
wcsv('A1_crossover', ['kv_width', 'state', 'L_where_kv_bytes>=state_bytes'], cross)
N['A1_tok_bytes'] = {b: kv_tok(b) for b in KVW}; N['A1_state'] = STATE
N['A1_cross'] = {f'K{b}|{sn}': L for b, sn, L in cross}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
Ls = np.arange(256, 33000, 128)
for b, c in zip(KVW, ['k', 'C0', 'C1', 'C3']): ax[0].plot(Ls, [kv_bytes(b, L) / 1e6 for L in Ls], c, label=f'KV {b}b' if b < 16 else 'KV bf16')
for sn, ls in [('fp32', '-'), ('S30', '--'), ('S20', '-.'), ('SPK (GGA+PW, S-9)', ':')]: ax[0].axhline(STATE[sn] / 1e6, color='gray', ls=ls, label=f'state {sn}')
ax[0].set_xlabel('sequence length L (tokens)'); ax[0].set_ylabel('MB per sequence'); ax[0].legend(fontsize=7); ax[0].set_title('A1 KV bytes vs state bytes (per sequence)')
for b, c in zip(KVW, ['k', 'C0', 'C1', 'C3']):
    ax[1].plot(Ls, [kv_bytes(b, L) / (kv_bytes(b, L) + STATE['fp32']) for L in Ls], c, label=f'KV {b}b + fp32 state')
    ax[1].plot(Ls, [kv_bytes(b, L) / (kv_bytes(b, L) + STATE['S20']) for L in Ls], c, ls='--')
ax[1].set_xlabel('L'); ax[1].set_ylabel('KV share of KV+state'); ax[1].set_title('KV share (solid: fp32 state, dashed: S20)'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{R}/fig_A1_ledger.png', dpi=130); plt.close()
# batch effect: sequences per GB
N['A1_seqs_per_GB'] = {f'L{L}|K{b}|{sn}': round(1e9 / (kv_bytes(b, L) + STATE[sn]), 2) for L in (4096, 16384, 32768) for b in (16, 4, 2) for sn in ('fp32', 'S20')}

# ------------------------------------------------------------------ A2 per-position JSD (E-0118 p6 stored cells)
p6 = json.load(open(f'{E}/E-0118/results/p6/ana118p6.json'))
posb = ['pos0-2K', 'pos2-4K', 'pos4-8K', 'pos8-16K']
rows = [[c['arm'], c['M']] + [c['score'][k] for k in posb] + [c['score']['whole'], c['acc']] for c in p6['cells']]
wcsv('A2_jsd_by_position', ['arm', 'M_MB', *posb, 'whole', 'acc'], rows)
cells = {(c['arm'], c['M']): c for c in p6['cells']}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
x = np.arange(4)
for a, (fam, arms) in zip(ax, [('KV-only (PK, fp32 state)', ['PK']), ('state plan + KV schedule (S15..S50, ALL16)', ['S15', 'S20', 'S25', 'S30', 'S40', 'S50', 'ALL16']), ('joint, extreme state (SPK = S-9)', ['SPK'])]):
    for arm in arms:
        for M, ls in [(112, ':'), (128, '-'), (160, '--')]:
            if (arm, M) in cells:
                a.plot(x, [cells[(arm, M)]['score'][k] * 1e3 for k in posb], ls, marker='o', ms=3, label=f'{arm}@{M}')
    a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels(['0-2K', '2-4K', '4-8K', '8-16K']); a.set_title(fam, fontsize=9); a.legend(fontsize=6, ncol=2); a.set_xlabel('generation position')
ax[0].set_ylabel('teacher-forced JSD x1e-3')
plt.tight_layout(); plt.savefig(f'{R}/fig_A2_jsd_position.png', dpi=130); plt.close()
# growth: late (8-16K) over early (0-2K) and excess over the noise floor 0.059e-3 (PK pos0-2K)
FLOOR = cells[('PK', 128)]['score']['pos0-2K']
g = []
for (arm, M), c in sorted(cells.items()):
    s = c['score']; g.append([arm, M, s['pos0-2K'], s['pos8-16K'], s['pos8-16K'] / s['pos0-2K'], s['pos4-8K'] / s['pos0-2K'], s['pos8-16K'] - FLOOR])
wcsv('A2_growth', ['arm', 'M', 'jsd_0-2K', 'jsd_8-16K', 'ratio_8-16K/0-2K', 'ratio_4-8K/0-2K', 'excess_8-16K_over_floor'], g)
N['A2_floor_PK_pos0_2K'] = FLOOR
N['A2_pos0_2K'] = {arm: cells[(arm, 128)]['score']['pos0-2K'] if (arm, 128) in cells else None for arm in ['PK', 'S15', 'S20', 'S25', 'S30', 'S40', 'S50', 'ALL16', 'SPK']}
N['A2_pos0_2K']['S15'] = cells[('S15', 112)]['score']['pos0-2K']
N['A2_ratio_late_early_M128'] = {arm: cells[(arm, 128)]['score']['pos8-16K'] / cells[(arm, 128)]['score']['pos0-2K'] for arm in ['PK', 'S20', 'S25', 'S30', 'S40', 'SPK', 'ALL16'] if (arm, 128) in cells}
N['A2_late_M128'] = {arm: cells[(arm, 128)]['score']['pos8-16K'] for arm in ['PK', 'S20', 'S25', 'S30', 'S40', 'SPK', 'ALL16'] if (arm, 128) in cells}
N['A2_late_M160'] = {arm: cells[(arm, 160)]['score']['pos8-16K'] for arm in ['PK', 'S20', 'S25', 'S30', 'S40', 'SPK', 'ALL16'] if (arm, 160) in cells}
N['A2_late_M96'] = {arm: cells[(arm, 96)]['score']['pos8-16K'] for arm in ['PK', 'S20', 'S30', 'SPK'] if (arm, 96) in cells}
N['A2_known_answer'] = {k: v['bit_equal'] for k, v in p6['known_answer'].items()}

# ------------------------------------------------------------------ A3 accuracy / unfinished by A0 length bin
# (a) E-0108 MATH rows (math_scores.jsonl): arms R=KV4, K=KV3, K2=KV2 (fp32 state); S5 = GGA+PW state, bf16 KV; K3S5, K2S5 joint
sc = [json.loads(l) for l in open(f'{E}/E-0108/results/gs15/analysis/math_scores.jsonl')]
A0n = {r['key']: (r['n_gen'], r['stopped']) for r in sc if r['arm'] == 'A0'}
def bin108(k):
    n, st = A0n[k]
    return 'cap(A0 unfinished)' if not st else '<4K' if n < 4096 else '4-8K' if n < 8192 else '8-16K'
tab = collections.defaultdict(lambda: [0, 0, 0, 0])      # (arm, bin) -> n, correct, unfinished, sum n_gen
for r in sc:
    if r['key'] not in A0n: continue
    t = tab[(r['arm'], bin108(r['key']))]; t[0] += 1; t[1] += r['correct']; t[2] += (not r['stopped']); t[3] += r['n_gen']
B108 = ['<4K', '4-8K', '8-16K', 'cap(A0 unfinished)']; ARM108 = ['A0', 'R', 'K', 'K2', 'S5', 'K3S5', 'K2S5']
rows = [[a, b, tab[(a, b)][0], tab[(a, b)][1] / tab[(a, b)][0], tab[(a, b)][2] / tab[(a, b)][0], tab[(a, b)][3] / tab[(a, b)][0]] for a in ARM108 for b in B108 if tab[(a, b)][0]]
wcsv('A3_E0108_math', ['arm', 'A0_len_bin', 'n_rows', 'acc', 'unfinished_rate', 'mean_n_gen'], rows)
N['A3_E0108'] = {f'{a}|{b}': dict(n=tab[(a, b)][0], acc=tab[(a, b)][1] / tab[(a, b)][0], unf=tab[(a, b)][2] / tab[(a, b)][0]) for a in ARM108 for b in B108 if tab[(a, b)][0]}
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
fam = {'A0': 'k', 'R': 'C0', 'K': 'C0', 'K2': 'C0', 'S5': 'C2', 'K3S5': 'C3', 'K2S5': 'C3'}; ls = {'A0': '-', 'R': '-', 'K': '--', 'K2': ':', 'S5': '-', 'K3S5': '--', 'K2S5': ':'}
for a in ARM108:
    ax[0].plot(range(4), [tab[(a, b)][1] / tab[(a, b)][0] for b in B108], color=fam[a], ls=ls[a], marker='o', ms=3, label=a)
    ax[1].plot(range(4), [tab[(a, b)][2] / tab[(a, b)][0] for b in B108], color=fam[a], ls=ls[a], marker='o', ms=3, label=a)
for a_, t in zip(ax, ['accuracy', 'unfinished (hit cap 16K) rate']): a_.set_xticks(range(4)); a_.set_xticklabels(B108, fontsize=8); a_.set_title('A3 E-0108 MATH: ' + t + ' by A0 length (blue KV-only, green state-only, red joint)', fontsize=8); a_.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{R}/fig_A3_E0108.png', dpi=130); plt.close()

# (b) E-0121 p1d cells under a memory cap (acc by bin from stored analysis) ; (c) E-0118 p5
p1d = json.load(open(f'{E}/E-0121/results/grid/ana121_p1d.json'))
rows = []
for k, c in p1d['cells'].items():
    arm, M = k.split('@'); b = c['acc_by_bin'] or {}
    rows.append([arm, int(M) // 10**6, c['rows'], c['acc'], c['hit_cap'] / c['rows'], c['evicted_rows'] / c['rows'], c['mean_n_gen']] + [b.get(x) for x in ('2-4K', '4-8K', '8-12K', '12-16K')])
wcsv('A3_E0121_p1d', ['arm', 'M_MB', 'rows', 'acc', 'hit_cap_rate', 'evicted_row_rate', 'mean_n_gen', 'acc_2-4K', 'acc_4-8K', 'acc_8-12K', 'acc_12-16K'], rows)
p5 = []
for l in open(f'{E}/E-0118/results/p5/cells_p5.md'):
    m = re.match(r'\| (\d+) \| (\S+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d,]+) \| (\d+)/(\d+) \| (\d+)/(\d+) \|', l)
    if m: g_ = m.groups(); p5.append([int(g_[0]), g_[1], *[float(x) for x in g_[2:7]], int(g_[7].replace(',', '')), int(g_[8]) / int(g_[9]), int(g_[10]) / int(g_[11])])
wcsv('A3_E0118_p5', ['M_MB', 'arm', 'acc', 'acc_2-4K', 'acc_4-8K', 'acc_8-12K', 'acc_12-16K', 'mean_len', 'cap_hit_rate', 'evicted_row_rate'], p5)
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a_, M in zip(ax, (96, 128, 160)):
    for arm in ['PK-fp32', 'K3-fp32', 'PK-S20', 'K3-S20', 'PK432-SPK', 'K3-SPK']:
        k = f'{arm}@{M * 10**6}'
        if k in p1d['cells']:
            a_.plot(range(4), [p1d['cells'][k]['acc_by_bin'][x] for x in ('2-4K', '4-8K', '8-12K', '12-16K')], marker='o', ms=3, label=arm,
                    ls='-' if 'fp32' in arm else '--', color='C0' if arm.endswith('fp32') else 'C3' if 'S20' in arm else 'C2')
    a_.set_xticks(range(4)); a_.set_xticklabels(['2-4K', '4-8K', '8-12K', '12-16K']); a_.set_title(f'A3 E-0121 p1d cap {M} MB (blue: fp32 state, red: S20, green: SPK)', fontsize=8); a_.legend(fontsize=6)
ax[0].set_ylabel('accuracy')
plt.tight_layout(); plt.savefig(f'{R}/fig_A3_E0121.png', dpi=130); plt.close()
N['A3_p1d_cells'] = {k: dict(acc=c['acc'], hit_cap=c['hit_cap'], by_bin=c['acc_by_bin']) for k, c in p1d['cells'].items()}

# ------------------------------------------------------------------ B1 KV sensitivity (kvcal121 cost, 64 units x widths 2,3,4)
kc = np.load(f'{E}/E-0128/results/kvcal121_cost.npz')['cost']                 # u = (l*4+h)*2+kv
C = kc.reshape(NL, NKV, 2, 3)                                               # [layer, head, K/V, width(2,3,4)]
fit = json.load(open(f'{E}/E-0121/results/anchors/fit121b.json')); ALPHA, BETA = fit['alpha'], fit['beta']
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for i, w in enumerate((2, 3, 4)):
    m = C[:, :, :, i].sum(1)                                                # layer x K/V (sum of 4 heads)
    im = ax[i].imshow(m, aspect='auto', cmap='viridis'); ax[i].set_title(f'B1 KV cost, width {w}b (sum 4 heads) [JSD nats]', fontsize=8)
    ax[i].set_yticks(range(NL)); ax[i].set_yticklabels([f'attn{l}' for l in range(NL)], fontsize=7); ax[i].set_xticks([0, 1]); ax[i].set_xticklabels(['K', 'V']); plt.colorbar(im, ax=ax[i])
plt.tight_layout(); plt.savefig(f'{R}/fig_B1_kv_layer_heatmap.png', dpi=130); plt.close()
rows = []
for l in range(NL):
    for kv, nm in ((0, 'K'), (1, 'V')): rows.append([l, nm] + [C[l, :, kv, i].sum() for i in range(3)])
wcsv('B1_kv_layer_cost', ['attn_layer', 'K_or_V', 'cost_2b', 'cost_3b', 'cost_4b'], rows)
N['B1_total_cost_by_width'] = {w: float(kc[:, i].sum()) for i, w in enumerate((2, 3, 4))}
N['B1_K_over_V_ratio'] = {w: float(kc[0::2, i].sum() / kc[1::2, i].sum()) for i, w in enumerate((2, 3, 4))}
exc = kc[:, 0] - kc[:, 2]                                                   # excess of 2b over 4b (removes the shared noise floor)
N['B1_excess2b_over4b_K_V'] = [float(exc[0::2].sum()), float(exc[1::2].sum())]
N['B1_floor_4b_mean_unit'] = float(kc[:, 2].mean()); N['B1_se_note'] = 'cost_se in kvcal121.pt (not read: no torch on login node)'
layer_exc = exc.reshape(NL, NKV, 2).sum((1, 2)); N['B1_layer_rank_by_excess2b'] = [int(i) for i in np.argsort(-layer_exc)]; N['B1_layer_excess2b'] = [float(x) for x in layer_exc]
N['B1_top_layer_share_excess2b'] = float(layer_exc.max() / layer_exc.sum()); N['B1_top3_layer_share'] = float(np.sort(layer_exc)[-3:].sum() / layer_exc.sum())
ue = np.sort(exc)[::-1]; N['B1_top_units_share_excess2b'] = {k: float(ue[:k].sum() / ue.sum()) for k in (1, 6, 13, 32)}
N['B1_spearman_exc2_vs_exc3'] = float(spearmanr(exc, kc[:, 1] - kc[:, 2])[0])
kmix = json.load(open(f'{E}/E-0121/results/plans/kv_mix25.json')); Wm = np.array(kmix['W'])   # [l][h][K,V]
N['B1_kmix25_mean_width_by_layer'] = [float(Wm[l].mean()) for l in range(NL)]; N['B1_kmix25_mean_K_V'] = [float(Wm[:, :, 0].mean()), float(Wm[:, :, 1].mean())]
N['B1_kmix25_hist'] = kmix['hist']
N['B1_spearman_layerexc_vs_kmixwidth'] = float(spearmanr(layer_exc, [Wm[l].mean() for l in range(NL)])[0])
fig, ax = plt.subplots(figsize=(5, 3.4)); im = ax.imshow(Wm[:, :, :].mean(1), aspect='auto', cmap='magma_r'); plt.colorbar(im); ax.set_xticks([0, 1]); ax.set_xticklabels(['K', 'V']); ax.set_title('B1 Kmix25 (E-0121) mean width per layer', fontsize=8)
plt.tight_layout(); plt.savefig(f'{R}/fig_B1_kmix_map.png', dpi=130); plt.close()

# ------------------------------------------------------------------ B2 state sensitivity (calib118 cost, 768 heads x widths [2,4,6,8,16,32])
cal = np.load(f'{E}/E-0128/results/calib128.npz')['cost']; WS = (2, 4, 6, 8, 16, 32)
ab = np.load('results/src/abar.npz')['abar0']                                # [24,32]
c2 = cal[:, 0].reshape(NG, NH); c4 = cal[:, 1].reshape(NG, NH)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a_, c, t in zip(ax, (c2, c4), ('2-bit', '4-bit')):
    im = a_.imshow(np.log10(c + 1e-12), aspect='auto', cmap='viridis'); a_.set_title(f'B2 state head cost at {t} (log10, calib118 Eq.8)', fontsize=8); a_.set_xlabel('head'); a_.set_ylabel('GDN layer'); plt.colorbar(im, ax=a_)
plt.tight_layout(); plt.savefig(f'{R}/fig_B2_state_head_heatmap.png', dpi=130); plt.close()
rows = []
for j in range(NG): rows.append([j] + [cal[j * NH:(j + 1) * NH, i].sum() for i in range(5)] + [float(ab[j].mean())])
wcsv('B2_state_layer_cost', ['gdn_layer', 'cost_2b', 'cost_4b', 'cost_6b', 'cost_8b', 'cost_16b', 'mean_abar'], rows)
def topshare(v, fr): v = np.sort(v.ravel())[::-1]; k = max(1, int(round(fr * len(v)))); return float(v[:k].sum() / v.sum())
N['B2_topshare'] = {f'{w}b': {f'{int(f * 100)}%': topshare(cal[:, i], f) for f in (0.01, 0.05, 0.10)} for i, w in enumerate(WS[:5])}
N['B2_total_cost_by_width'] = {w: float(cal[:, i].sum()) for i, w in enumerate(WS)}
N['B2_layer_share_2b_top3'] = float(np.sort(c2.sum(1))[-3:].sum() / c2.sum()); N['B2_layer_rank_2b'] = [int(i) for i in np.argsort(-c2.sum(1))[:5]]
N['B2_layer0_share_2b'] = float(c2[0].sum() / c2.sum())
N['B2_abar_stats'] = dict(min=float(ab.min()), median=float(np.median(ab)), max=float(ab.max()), frac_gt_0999=float((ab > 0.999).mean()))
rho = {}
for i, w in enumerate(WS[:5]):
    cc = cal[:, i].reshape(NG, NH); rho[f'{w}b_all_heads'] = float(spearmanr(ab.ravel(), cc.ravel())[0])
    rho[f'{w}b_within_layer_mean'] = float(np.mean([spearmanr(ab[j], cc[j])[0] for j in range(NG)]))
N['B2_spearman_abar_vs_cost'] = rho
bins = [0, 0.5, 0.9, 0.99, 0.999, 1.0001]; lab = ['<0.5', '0.5-0.9', '0.9-0.99', '0.99-0.999', '>0.999']
idx = np.digitize(ab.ravel(), bins) - 1
N['B2_cost2b_by_abar_bin'] = {lab[k]: dict(n=int((idx == k).sum()), mean_cost=float(c2.ravel()[idx == k].mean()) if (idx == k).any() else None, share=float(c2.ravel()[idx == k].sum() / c2.sum())) for k in range(5)}
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(ab.ravel(), c2.ravel(), s=4, alpha=0.4); ax[0].set_yscale('log'); ax[0].set_xlabel('decay abar (A_log, dt_bias proxy)'); ax[0].set_ylabel('2-bit cost'); ax[0].set_title(f'B2 abar vs cost (Spearman {rho["2b_all_heads"]:.2f})', fontsize=8)
for i, w in enumerate(WS[:4]):
    v = np.sort(cal[:, i])[::-1]; ax[1].plot(np.arange(1, 769) / 768, np.cumsum(v) / v.sum(), label=f'{w}b')
ax[1].set_xlabel('fraction of heads (sorted by cost)'); ax[1].set_ylabel('cumulative cost share'); ax[1].legend(); ax[1].set_title('B2 heavy tail', fontsize=8)
ax[2].bar(range(NG), c2.sum(1)); ax[2].set_xlabel('GDN layer'); ax[2].set_ylabel('sum 2-bit cost'); ax[2].set_yscale('log'); ax[2].set_title('B2 per-layer 2-bit cost', fontsize=8)
plt.tight_layout(); plt.savefig(f'{R}/fig_B2_state_tail_abar.png', dpi=130); plt.close()
# conv state: bytes only (1,179,648 B per sequence, fixed in every plan); no per-width sensitivity was measured in the stored records
N['B2_conv_bytes'] = CONV; N['B2_conv_share_of_fp32_state'] = CONV / (FP32 + CONV)

# ------------------------------------------------------------------ B3 cross-component cost per MB saved
def head_bytes(b): return 4 * 128 * 128 if b == 32 else 2 * 128 * 128 if b == 16 else b * 128 * 128 // 8 + 2 * 128 + (2 * 128 * 128 // 32 if b == 2 else 2 * 128)
def hull(points):                                   # points (saved_bytes, cost) incl (0,0); lower convex hull by marginal slope
    P = sorted(points); H = []
    for p in P:
        while len(H) >= 2 and (H[-1][1] - H[-2][1]) * (p[0] - H[-1][0]) >= (p[1] - H[-1][1]) * (H[-1][0] - H[-2][0]): H.pop()
        H.append(p)
    return H
def curve(items):                                   # items: list of hulls; greedy by marginal slope
    segs = []
    for H in items:
        for a, b in zip(H[:-1], H[1:]):
            if b[0] > a[0]: segs.append(((b[1] - a[1]) / (b[0] - a[0]), b[0] - a[0], b[1] - a[1]))
    segs.sort(); S = np.cumsum([s[1] for s in segs]); Cc = np.cumsum([s[2] for s in segs]); return np.r_[0, S], np.r_[0, Cc], segs
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); B3 = {}
st_hulls = []
for h in range(NG * NH):
    pts = [(0.0, 0.0)] + [(float(head_bytes(32) - head_bytes(w)), float(ALPHA * cal[h, i] * 1.0)) for i, w in enumerate(WS[:5])]
    st_hulls.append(hull(pts))
Ss, Cs, sseg = curve(st_hulls)
ax[0].plot(Ss / 1e6, Cs, 'g', lw=2, label='state heads (768, fp32 -> w), alpha x calib118')
for Lq, c in ((4096, 'C1'), (8192, 'C2'), (16384, 'C3')):
    for floor_sub, ls in ((False, '-'), (True, '--')):
        kh = []
        for u in range(64):
            ref = kc[u, 2] if floor_sub else 0.0                      # reference width 4 (floor-subtracted) or raw
            pts = [(0.0, 0.0)] + [(float(kv_tok(4) - kv_tok(w)) / 64 * Lq, float(BETA * (kc[u, i] - ref))) for i, w in ((0, 2), (1, 3))]
            pts = [(s, max(cst, 0.0)) for s, cst in pts]
            kh.append(hull(pts))
        Sk, Ck, kseg = curve(kh)
        ax[0].plot(Sk / 1e6, Ck, color=c, ls=ls, label=f'KV units (64, 4b -> w) L={Lq}' + (' floor-subtracted' if floor_sub else ' raw'))
        B3[f'KV_L{Lq}_{"sub" if floor_sub else "raw"}'] = dict(max_saving_MB=float(Sk[-1] / 1e6), cost_at_max=float(Ck[-1]), cost_per_MB_median_seg=float(np.median([s[0] for s in kseg]) * 1e6),
                                                         cost_half=float(np.interp(Sk[-1] / 2, Sk, Ck)), cost_at_8MB=float(np.interp(8e6, Sk, Ck)) if Sk[-1] >= 8e6 else None)
ax[0].set_xlabel('bytes saved (MB per sequence)'); ax[0].set_ylabel('predicted cost (alpha/beta-scaled)'); ax[0].set_yscale('log'); ax[0].legend(fontsize=6); ax[0].set_title('B3 cost vs bytes saved (greedy marginal order)', fontsize=8)
B3['state'] = dict(max_saving_MB=float(Ss[-1] / 1e6), cost_at_max=float(Cs[-1]), cost_per_MB_median_seg=float(np.median([s[0] for s in sseg]) * 1e6),
                   cost_half=float(np.interp(Ss[-1] / 2, Ss, Cs)), cost_at_8MB=float(np.interp(8e6, Ss, Cs)))
for mb in (2, 4, 8, 16, 24, 32, 40):
    B3[f'state_cost_at_{mb}MB'] = float(np.interp(mb * 1e6, Ss, Cs)) if Ss[-1] >= mb * 1e6 else None
for Lq in (4096, 8192, 16384):
    for tag in ('raw', 'sub'):
        kh = []
        for u in range(64):
            ref = kc[u, 2] if tag == 'sub' else 0.0
            kh.append(hull([(0.0, 0.0)] + [(float(kv_tok(4) - kv_tok(w)) / 64 * Lq, max(float(BETA * (kc[u, i] - ref)), 0.0)) for i, w in ((0, 2), (1, 3))]))
        Sk, Ck, _ = curve(kh)
        for mb in (2, 4, 8, 16, 32):
            B3[f'KV_L{Lq}_{tag}_cost_at_{mb}MB'] = float(np.interp(mb * 1e6, Sk, Ck)) if Sk[-1] >= mb * 1e6 else None
# per-MB ratio at the first (cheapest) steps and spearman between head cost and ratio
ratio_state = np.array([cal[h, 0] * ALPHA / (head_bytes(32) - head_bytes(2)) * 1e6 for h in range(768)])          # cost / MB, fp32 -> 2b
ratio_kv16 = np.array([BETA * (kc[u, 0] - kc[u, 2]) / ((kv_tok(4) - kv_tok(2)) / 64 * 16384) * 1e6 for u in range(64)])     # cost / MB, 4b -> 2b at L = 16K
N['B3_ratio_cost_per_MB'] = dict(state_fp32_to_2b_median=float(np.median(ratio_state)), state_p10=float(np.percentile(ratio_state, 10)), state_p90=float(np.percentile(ratio_state, 90)),
                                  kv_4_to_2b_L16K_median=float(np.median(ratio_kv16)), kv_p10=float(np.percentile(ratio_kv16, 10)), kv_p90=float(np.percentile(ratio_kv16, 90)))
ax[1].hist(np.log10(ratio_state + 1e-12), bins=40, alpha=0.6, color='g', label='state head fp32->2b'); ax[1].hist(np.log10(np.maximum(ratio_kv16, 1e-12)), bins=20, alpha=0.6, color='C3', label='KV unit 4b->2b, L=16K (floor-sub.)')
ax[1].set_xlabel('log10 cost per MB saved'); ax[1].legend(fontsize=7); ax[1].set_title('B3 distribution of bytes-normalized cost', fontsize=8)
plt.tight_layout(); plt.savefig(f'{R}/fig_B3_cost_per_MB.png', dpi=130); plt.close()
N['B3'] = B3
# scatter abar vs cost per MB (state heads)
fig, ax = plt.subplots(figsize=(5.5, 4)); ax.scatter(ab.ravel(), ratio_state, s=4, alpha=0.4); ax.set_yscale('log'); ax.set_xlabel('abar'); ax.set_ylabel('cost / MB (fp32->2b)')
r_ = spearmanr(ab.ravel(), ratio_state)[0]; ax.set_title(f'B2/B3 abar vs bytes-normalized cost, Spearman {r_:.2f}', fontsize=8); N['B3_spearman_abar_vs_ratio'] = float(r_)
plt.tight_layout(); plt.savefig(f'{R}/fig_B3_abar_scatter.png', dpi=130); plt.close()

# ------------------------------------------------------------------ C why joint
caps = (96, 128, 160); BINS = ('2-4K', '4-8K', '8-12K', '12-16K')
best = {}
for k, v in p1d['best'].items():
    best[k] = dict(best=v['best'], acc=v['acc'], ties=v.get('ties', []), runner_up=v.get('runner_up'))
wcsv('C_best_p1d', ['cap|bin', 'best_arm', 'acc', 'ties'], [[k, v['best'], v['acc'], ' '.join(v.get('ties', []))] for k, v in best.items()])
N['C_best_p1d'] = best
# interaction (2x2): acc(K3,S20) - acc(K3,fp32) - acc(PK,S20) + acc(PK,fp32) per cap (state effect with K3 minus state effect with PK)
def acc(arm, M): return p1d['cells'].get(f'{arm}@{M * 10**6}', {}).get('acc')
inter = {}
for M in caps:
    for s in ('S20', 'S30', 'SPK'):
        v = [acc('K3', M) if False else acc(f'K3-{s}', M), acc('K3-fp32', M), acc(f'PK-{s}', M) if s != 'SPK' else acc('PK432-SPK', M), acc('PK-fp32', M) if s != 'SPK' else acc('PK432-fp32', M)]
        if all(x is not None for x in v): inter[f'{M}MB|{s}'] = dict(state_gain_with_K3=v[0] - v[1], state_gain_with_PK=v[2] - v[3], interaction=(v[0] - v[1]) - (v[2] - v[3]))
N['C_interaction_2x2'] = inter
# separate vs joint at equal cap: best KV-only (X-fp32), best state-only family (PK-S*, PK432-S*), best joint (K3-/Kmix-S*, JNT)
sep = {}
for M in caps:
    cs = {a: acc(a, M) for a in p1d['arms'] if acc(a, M) is not None}
    kvo = {a: v for a, v in cs.items() if a.endswith('fp32')}
    sto = {a: v for a, v in cs.items() if a.startswith('PK-') and not a.endswith('fp32')}
    jnt = {a: v for a, v in cs.items() if a.split('-')[0] in ('K3', 'Kmix', 'PK432', 'JNT') and not a.endswith('fp32')}
    sep[f'{M}MB'] = dict(best_kv_only=max(kvo.items(), key=lambda t: t[1]), best_state_plan_PK_KV=max(sto.items(), key=lambda t: t[1]) if sto else None, best_joint=max(jnt.items(), key=lambda t: t[1]), all=cs)
N['C_separate_vs_joint'] = sep
rows = [[M, k, v[0], v[1]] for M in caps for k, v in sep[f'{M}MB'].items() if k != 'all' and v]
wcsv('C_separate_vs_joint', ['cap_MB', 'family', 'arm', 'acc'], rows)
# paired contrasts already stored: best-joint vs PK-fp32 / PK-S20 (se)
N['C_contrasts_vs_PKfp32'] = {k: dict(mean=v['mean'], se=v['se'], by_bin=v['by_bin']) for k, v in p1d['contrasts'].items() if ' vs PK-fp32@' in k and k.split(' ')[0] in ('K3-S20', 'K3-fp32', 'PK-S20', 'PK432-SPK', 'JNT-JNT', 'K3-SPK')}
# length x cap table of the E-0108 best cell (stored) and best arm per (cap, bin) heatmap
arms_all = sorted({v['best'] for v in best.values()}); fig, ax = plt.subplots(figsize=(7, 3)); M_ = np.full((3, 4), np.nan)
for i, M in enumerate(caps):
    for j, b in enumerate(BINS): M_[i, j] = arms_all.index(best[f'{M * 10**6}|{b}']['best'])
im = ax.imshow(M_, cmap='tab10', vmin=0, vmax=9)
for i, M in enumerate(caps):
    for j, b in enumerate(BINS): ax.text(j, i, best[f'{M * 10**6}|{b}']['best'], ha='center', va='center', fontsize=7)
ax.set_xticks(range(4)); ax.set_xticklabels(BINS); ax.set_yticks(range(3)); ax.set_yticklabels([f'{M} MB' for M in caps]); ax.set_title('C argmax cell per cap x A0 length (E-0121 p1d, 3 seeds x 120 items; ties exist)', fontsize=8)
plt.tight_layout(); plt.savefig(f'{R}/fig_C_best_cell.png', dpi=130); plt.close()
# E-0108 best cell by bytes budget & length (stored) -> csv
m108 = json.load(open(f'{E}/E-0108/results/gs15/analysis/joint108_math7.json'))['math']
rows = []
for b in ('<4K', '4-8K', '8-16K', 'cap'): rows.append([b, m108[b]['n_common']] + [json.dumps(m108[b]['best'])[:2000]])
N['C_E0108_front'] = {b: m108[b]['front'] for b in m108}
json.dump(N, open(f'{R}/numbers.json', 'w'), indent=1, default=float)
print('ok', len(N))
