"""E-0157 step 5 summary (login node)."""
import sys, json, numpy as np, hashlib
sys.path.insert(0, 'code'); import lib157 as L, round157 as Rd
R = 'results'; idx = lambda w: L.MENU.index(int(w))
par = {'a': np.load(f'{R}/data/bits_DB7.npy'), 'b': np.load(f'{R}/data/bits_DB7.npy'), 'c': np.load(f'{R}/data/bits_HX1017.npy'), 'd': np.load(f'{R}/data/bits_HX1017.npy')}
def bits(k, r): return par[k] if r == 0 else np.load(f'{R}/plans/{k}_r{r}.npy')
def scr(k, r): return json.load(open(f'{R}/data/screen_{ {"a":"DB7","b":"DB7","c":"HX1017","d":"HX1017"}[k] if r == 0 else f"{k}_r{r}"}.json'))
cost = lambda k, b: float((L.ALPHA * Rd.C7[np.arange(768), [idx(w) for w in b], ][:5] if False else sum(L.ALPHA * Rd.C7[h, idx(b[h])] for h in range(768)))) if k in 'ab' else float(sum(Rd.C69[h, idx(b[h])] for h in range(768)))
out = {}
print('arm round | bytes | Bonf flagged | unc flagged | sum_h max(D,0) | #heads D>0.1 | head22/16 width,D | cost | changed vs parent | (D per 1K tokens)')
for k in 'abcd':
    for r in range(4):
        b = bits(k, r); s = scr(k, r); D = np.array(s['D']); i = 22 * 32 + 16
        o = dict(bytes=L.by(b), bonf=int(sum(s['flag_bonf'])), unc=int(sum(s['flag_unc'])), pos_sum=float(np.maximum(D, 0).sum()), big=int((D > 0.1).sum()), w2216=int(b[i]), D2216=float(D[i]), cost=cost(k, b),
                 changed_vs_parent=int((b != par[k]).sum()), hist={int(w): int((b == w).sum()) for w in L.MENU}); out[f'{k}_r{r}'] = o
        print(k, r, '|', o['bytes'], '|', o['bonf'], '|', o['unc'], '|', round(o['pos_sum'], 2), '|', o['big'], '|', o['w2216'], round(o['D2216'], 3), '|', round(o['cost'], 5), '|', o['changed_vs_parent'])
fa, fb, fc, fd = (bits(k, 3) for k in 'abcd')
ch = lambda x, p: set(np.nonzero(x != p)[0].tolist())
out['final'] = dict(a_vs_b=int((fa != fb).sum()), c_vs_d=int((fc != fd).sum()), a_changed=len(ch(fa, par['a'])), b_changed=len(ch(fb, par['b'])), ab_changed_common=len(ch(fa, par['a']) & ch(fb, par['b'])),
                    c_changed=len(ch(fc, par['c'])), d_changed=len(ch(fd, par['d'])), cd_changed_common=len(ch(fc, par['c']) & ch(fd, par['d'])), a_vs_c_parent=int((par['a'] != par['c']).sum()),
                    a_changed_by_band={f'L{lo}-{lo+5}': int((fa[lo*32:(lo+6)*32] != par['a'][lo*32:(lo+6)*32]).sum()) for lo in range(0, 24, 6)},
                    b_changed_by_band={f'L{lo}-{lo+5}': int((fb[lo*32:(lo+6)*32] != par['b'][lo*32:(lo+6)*32]).sum()) for lo in range(0, 24, 6)},
                    c_changed_by_band={f'L{lo}-{lo+5}': int((fc[lo*32:(lo+6)*32] != par['c'][lo*32:(lo+6)*32]).sum()) for lo in range(0, 24, 6)},
                    d_changed_by_band={f'L{lo}-{lo+5}': int((fd[lo*32:(lo+6)*32] != par['d'][lo*32:(lo+6)*32]).sum()) for lo in range(0, 24, 6)})
print(json.dumps(out['final'], indent=1))
# changed heads that were flagged parent pairs, and mean width change
for k, f in zip('abcd', (fa, fb, fc, fd)):
    p = par[k]; c = f != p; print(k, 'changed', int(c.sum()), 'widened', int((f > p).sum()), 'narrowed', int((f < p).sum()), 'mean |width change| over changed', float(np.abs(f - p)[c].mean()))
json.dump(out, open(f'{R}/data/final.json', 'w'), indent=1)
for k in 'abcd':
    f = f'{R}/plans/plan_{k}_r3.pt'; print(k, 'r3 plan sha256', hashlib.sha256(open(f, 'rb').read()).hexdigest())
