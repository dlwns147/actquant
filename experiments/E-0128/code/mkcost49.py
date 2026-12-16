"""E-0128 p49 step 1b (container, cwd E-0128): stride-1 unit-cost tables from p49/cells_q{0..3} (32-window quarters; window i = quarter i%4, row i//4) + comparison with stride 128 (p47/cells).
cost = mean over the 128 windows of (JSD_unit - JSD_U_base) (per_item_whole, paired per window), same stride for unit and base. Writes p49/costs_p49.npz (jsd_a [96,6] widths 32,16,8,6,4,2; jsd_se_a) and p49/costs9_p49.npz (kv [1,16,3], kv_se) = mkp46 input format,
p49/units_s1.md (Spearman s1 vs s128 per width / unit type, time per cell, which widths are stride-1 vs stride-128 x ratio). State widths with < 96 stride-1 cells (not measured) use clip(c128, 0) x rho, rho = sum c1 / sum c128 over width-4 groups (clipped >= 0).
usage: python3 code/mkcost49.py"""
import json, os, numpy as np
from scipy.stats import spearmanr
U = json.load(open('p9/uplans/units.json')); SWi = {16: 1, 8: 2, 6: 3, 4: 4, 2: 5}; KVi = {4: 0, 3: 1, 2: 2}
def s1(tag):
    v = np.full(128, np.nan)
    for q in range(4):
        f = f'p49/cells_q{q}/PLAN_{tag}_m1000_s1.json'
        if not os.path.exists(f): return None
        v[q::4] = json.load(open(f))['per_item_whole']
    return v
def s128(tag): return np.array(json.load(open(f'p47/cells/PLAN_{tag}_m1000_s128.json'))['per_item_whole'], float)
b1 = s1('U_base'); b128 = s128('U_base')
b1_p47 = np.full(128, np.nan)
for h in range(4): b1_p47[h::4] = json.load(open(f'p47/cells_whole_s1_h{h}/PLAN_U_base_m1000_s1.json'))['per_item_whole']
print('U_base s1 p49 vs p47 cells: max |diff| per window', float(np.abs(b1 - b1_p47).max()), 'mean', b1.mean(), b1_p47.mean())
kv1 = np.full((16, 3), np.nan); kv1s = np.full((16, 3), np.nan); kv128 = np.zeros((16, 3)); st1 = np.full((96, 6), np.nan); st1s = np.full((96, 6), np.nan); st128 = np.zeros((96, 6)); n1 = 0
def cs(a, b): d = a - b; return d.mean(), d.std(ddof=1) / len(d) ** .5
for tag, m in U.items():
    if tag == 'U_base': continue
    v128 = s128(tag); c128 = cs(v128, b128)[0]; v1 = s1(tag)
    if m['kind'] == 'kv':
        kv128[m['u'], KVi[m['w']]] = c128
        if v1 is not None: kv1[m['u'], KVi[m['w']]], kv1s[m['u'], KVi[m['w']]] = cs(v1, b1); n1 += 1
    else:
        st128[m['u'], SWi[m['w']]] = c128
        if v1 is not None: st1[m['u'], SWi[m['w']]], st1s[m['u'], SWi[m['w']]] = cs(v1, b1); n1 += 1
print('stride-1 cells found', n1)
Z = np.load('p47/costs_p47.npz'); print('recomputed s128 state vs costs_p47 jsd_a: max|diff|', float(np.nanmax(np.abs(st128[:, 1:] - Z['jsd_a'][:, 1:]))), '(bin-0 mean over 512 tokens vs per_item_whole: expect ~0)')
md = ['# p49 단위 비용 표: stride 1 vs stride 128 (×1e-4)\n']
rho = {}
for w in (2, 4):
    k = SWi[w]; ok = ~np.isnan(st1[:, k])
    if ok.sum() == 96:
        rho[w] = float(np.maximum(st1[:, k], 0).sum() / np.maximum(st128[:, k], 0).sum())
        sp = spearmanr(st1[:, k], st128[:, k])[0]; md.append(f'- 상태 폭 {w}: stride 1 96/96칸, 합(클립) s1 {np.maximum(st1[:, k], 0).sum() * 1e4:.2f} vs s128 {np.maximum(st128[:, k], 0).sum() * 1e4:.2f} (비율 {rho[w]:.3f}), 중앙 SE s1 {np.median(st1s[:, k]) * 1e4:.3f}, 음수 비율 s1 {(st1[:, k] < 0).mean():.2f} / s128 {(st128[:, k] < 0).mean():.2f}, **Spearman(s1, s128) {sp:.3f}**')
    else: md.append(f'- 상태 폭 {w}: stride 1 {int(ok.sum())}/96칸만 측정')
for w, lbl in ((4, '4'), (3, '3'), (2, '2')):
    k = KVi[w]; ok = ~np.isnan(kv1[:, k])
    if ok.sum() == 16: md.append(f'- KV 폭 {w}: 16/16칸, 합 s1 {kv1[:, k].sum() * 1e4:.2f} vs s128 {kv128[:, k].sum() * 1e4:.2f} (비율 {kv1[:, k].sum() / kv128[:, k].sum():.3f}), **Spearman {spearmanr(kv1[:, k], kv128[:, k])[0]:.3f}** (16단위), 중앙 SE s1 {np.median(kv1s[:, k]) * 1e4:.3f}')
    else: md.append(f'- KV 폭 {w}: {int(ok.sum())}/16칸만 측정')
# merged tables
r = rho.get(4, np.nan); stm = np.zeros((96, 6)); stse = np.zeros((96, 6)); src = {}
for w in (16, 8, 6, 4, 2):
    k = SWi[w]
    if w in (2, 4) and (~np.isnan(st1[:, k])).all(): stm[:, k] = st1[:, k]; stse[:, k] = st1s[:, k]; src[w] = 'stride 1'
    else:
        f = rho.get(w, r); assert f == f, 'no ratio'; stm[:, k] = np.maximum(st128[:, k], 0) * f; stse[:, k] = 0; src[w] = f'stride 128 x {f:.3f} (width-4 ratio)'
kvm = np.where(np.isnan(kv1), np.maximum(kv128, 0) * (np.nansum(kv1) / max(kv128[~np.isnan(kv1)].sum(), 1e-12)), kv1)
md.append('\n상태 표 출처: ' + json.dumps(src, ensure_ascii=False) + '; KV는 ' + ('48칸 모두 stride 1' if not np.isnan(kv1).any() else 'stride 1 일부만'))
np.savez('p49/costs_p49.npz', jsd_a=stm, jsd_se_a=stse, st1=st1, st128=st128); np.savez('p49/costs9_p49.npz', kv=kvm[None], kv_se=np.nan_to_num(kv1s)[None], kv128=kv128[None])
open('p49/units_s1.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
