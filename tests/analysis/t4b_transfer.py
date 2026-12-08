# REGISTERED 11-22 22:xx (PROJECT.md 'QWEN3-4B TRANSFER CHECK'): is Qwen3-4B a valid development model for the Qwen3 problem?
# (a) HELMET-16K vs LongBench-16K per-GiB cell ranking agreement >= +0.6; (b) J (per-module additive cell J from the 4B table) ranks
# below that agreement; (c) early-third attention cells (q / k, v / o) cost less benchmark damage per unit J than middle-third ones.
# The 4B maps here are VERDICT tasks used only to validate the development model (no rate is built from them).
import os, sys, json, csv, glob, types, numpy as np
from scipy.stats import spearmanr
exec(open('tests/analysis/ctx_an.py').read().split('for m, cf_, KN, kf in')[0])
m = 'Qwen3-4B'; cfg = json.load(open('config/qwen3.json'))[m]
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
AD = f'save/awq_table/2611222200_{m}_{T}_axisalone'; AA = list(csv.DictReader(open(AD + '/archs.csv'))); a0 = json.loads(AA[0]['arch_json'])
H = lambda i: helmet(AD, 'm_helmet50_a100', i, 16384); Lb = lambda i: lb(AD, 'm_lb16k2_a100', i)   # 11-23: m_lb16k_a100 failed (model2maxlen had no Qwen3-4B)
FH, FL = H(0), Lb(0); print(f'FP16 HELMET-16K macro {np.mean(list(FH.values())):.1f}, LongBench-16K macro {np.mean(list(FL.values())):.1f}')
rows = []
for r in AA[1:]:
    h, l = H(int(r['idx'])), Lb(int(r['idx']))
    if h is None or l is None: continue
    g = mem(a0) - mem(json.loads(r['arch_json']))
    rows.append((r['who'], np.mean([FH[k] - h[k] for k in FH]) / g, np.mean([FL[k] - l[k] for k in FL]) / g, g))
print(f'{len(rows)} / 21 cells')
for c, dh, dl, g in rows: print(f'  {c:9s} HELMET per GiB {dh:+6.1f}  LongBench per GiB {dl:+6.1f}')
rho = spearmanr([x[1] for x in rows], [x[2] for x in rows])[0]; print(f'(a) HELMET vs LongBench per-GiB agreement {rho:+.2f} -> {"PASS" if rho >= 0.6 else "FAIL"} (8B Qwen3: +0.85 at HELMET 32K)')
st = glob.glob(f'save/search/mckp/*_{m}_*jsd_gov_report*/iter_mckp.stats')
if not st: print('(b), (c): the 4B per-module JSD table is not finished'); sys.exit(0)
