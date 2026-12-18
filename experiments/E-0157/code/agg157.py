"""E-0157 C_w per head and width: aggregates out/cw_sK (pulled to <dir>/cw_sK) into results/data/cw_head.npz. cw[j,h,w] = mean over streams of sum_t c_{j,h,t}^2 (uniform-width plan U_w).
Known-answer check: for P138A the per-(layer,token) cw of this run vs E-0154 main_sK; and (sum_h c_h)^2 == cw (ch_check_rel in the cell json)."""
import numpy as np, json, sys, glob
d = sys.argv[1]; W = [2, 3, 4, 6, 8]; tab = []; ks = sorted(int(x.rsplit('_s', 1)[1]) for x in glob.glob(f'{d}/cw_s*'))
for K in ks:
    tab.append(np.stack([np.load(f'{d}/cw_s{K}/U{w}_pert-1_ch.npz')['cw_head_sum'] for w in W], -1))     # [24, 32, 5]
    ji = json.load(open(f'{d}/cw_s{K}/P138A_pert-1.json')); a = np.load(f'{d}/cw_s{K}/P138A_pert-1.npz')['cw']
    try: b = np.load(f'{d}/e154_s{K}_P138A.npz')['cw']; ref = f'max rel diff of per-(layer,token) cw vs E-0154 {np.abs(a - b).max() / np.abs(b).max():.3e}, sum rel diff {abs(a.sum() - b.sum()) / b.sum():.3e}'
    except Exception as e: ref = f'no E-0154 reference ({e})'
    print(f'stream {K}: ch_check_rel (sum_h c_h)^2 vs cw {ji.get("ch_check_rel")}; {ref}')
cw = np.mean(tab, 0); np.savez('results/data/cw_head.npz', cw=cw, streams=np.array(ks), widths=np.array(W), per_stream=np.array(tab))
print('cw shape', cw.shape, 'monotone-in-width fraction (2>=3>=4>=6>=8)', float((np.diff(cw, axis=-1) <= 0).all(-1).mean()))
