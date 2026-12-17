"""p76 analysis (container, numpy only). usage: ana_p76.py smoke <cells dir>... | costs <out.npz> <cells dir>...
Cell npz = per-position JSD [trace, position] + lens. Position bins 0-2K / 2-8K / 8-16K. Cost of a cell = token-weighted mean over all scored tokens;
SE = std over traces of per-trace mean / sqrt(n) (traces are independent prompts)."""
import sys, glob, json, re, numpy as np
BINS = [(0, 2048), (2048, 8192), (8192, 16385)]
def load(dirs):
    out = {}
    for d in dirs:
        for f in glob.glob(d + '/*.npz'):
            m = re.match(r'PLAN_(S_\d+_\d+_\d+|[A-Za-z0-9]+)_m1000_s16', f.split('/')[-1][:-4])
            if not m: continue
            z = np.load(f); sub = int(z['sub']) if 'sub' in z.files else 1; out[m.group(1)] = (z['jsd'], z['lens'], sub)
    return out
def _m(j, L, sub, i, a, b):
    t = np.arange(a, min(b, L[i])); t = t[t % sub == 0]; return j[i, t].mean() if len(t) else np.nan
def stats(j, L, sub=1):
    n = len(L); pt = np.array([_m(j, L, sub, i, 0, L[i]) for i in range(n)])
    bins = [np.array([_m(j, L, sub, i, a, b) if L[i] > a else np.nan for i in range(n)]) for a, b in BINS]
    return pt, bins
def cost(j, L, sub=1):
    tot = 0; s = 0.0
    for i in range(len(L)):
        t = np.arange(L[i]); t = t[t % sub == 0]; s += float(j[i, t].sum()); tot += len(t)
    return s / tot
if __name__ == '__main__':
    mode = sys.argv[1]; C = load(sys.argv[3:] if mode == 'costs' else sys.argv[2:])
    if mode == 'smoke':
        for t in sorted(C, key=lambda s: tuple(int(x) for x in s.split('_')[1:]) if s.startswith('S_') else (-1,)):
            j, L, sb = C[t]; pt, bn = stats(j, L, sb); n = len(L)
            print(f'{t:12s} cost {cost(j, L, sb):.3e} perTraceMean {pt.mean():.3e} SE {pt.std(ddof=1) / np.sqrt(n):.2e} | bins ' + ' '.join(f'{np.nanmean(b):.2e}' for b in bn))
        keys = sorted({tuple(t.split('_')[1:3]) for t in C if t.startswith('S_')})
        for (l, h) in keys:
            ws = sorted(int(t.split('_')[3]) for t in C if t.startswith(f'S_{l}_{h}_'))
            print(f'head L{l} h{h}: widths {ws}')
            for a, b in zip(ws[::-1][1:], ws[::-1][:-1]):   # wide -> narrow: cost(narrow) - cost(wide)
                pa = stats(*C[f'S_{l}_{h}_{a}'])[0]; pb = stats(*C[f'S_{l}_{h}_{b}'])[0]; d = pa - pb
                print(f'   w{b}->w{a} (narrower - wider): {d.mean():+.2e} SE {d.std(ddof=1) / np.sqrt(len(d)):.2e} z {d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-30):+.1f}')
    if mode == 'costs':
        out = sys.argv[2]; W = [2, 3, 4, 6, 8, 16]; nT = None
        mean = np.full((768, 5), np.nan); se = np.full((768, 5), np.nan); bins = np.full((768, 5, 3), np.nan); pt_all = {}; cast = np.full(768, np.nan)
        for t, (j, L, sb) in C.items():
            if not t.startswith('S_'): continue
            _, l, h, w = t.split('_'); l, h, w = int(l), int(h), int(w); hid = l * 32 + h
            pt, bn = stats(j, L, sb); nT = len(L)
            if w == 16: cast[hid] = pt.mean(); continue
            if w not in W[:5]: continue
            k = W.index(w); mean[hid, k] = pt.mean(); se[hid, k] = pt.std(ddof=1) / np.sqrt(len(pt)); bins[hid, k] = [np.nanmean(b) for b in bn]; pt_all[(hid, k)] = pt
        ptm = np.full((768, 5, nT or 1), np.nan)
        for (hid, k), v in pt_all.items(): ptm[hid, k] = v
        z2 = mean[:, 0] / se[:, 0]; flag = z2 > 2
        np.savez(out, mean=mean, se=se, bins=bins, pt=ptm, cast16=cast, z2=z2, flag=flag, meas=~np.isnan(mean))
        print('measured cells', int((~np.isnan(mean)).sum()), 'heads with w2', int((~np.isnan(mean[:, 0])).sum()), 'w2 cost > 2 SE:', int(np.nansum(flag)),
              'by width measured', [int((~np.isnan(mean[:, k])).sum()) for k in range(5)])
