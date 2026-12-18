"""E-0157 step 5 rounds (login node). usage: round157.py <round r> : builds round-r plans of the 4 arms from the state in results/plans/state.json and the replay screens of round r-1.
arms: a = Eq. 8 DP, forbid the Bonferroni-flagged head-widths of the previous replay; b = the same DP, forbid the same NUMBER of head-widths chosen by the largest live readout error C_w(h, w) among the plan's current pairs;
c = HX1017 repaired (lib157.hyb_repair) with the flagged pairs forbidden; d = same with the C_w choice. Forbidden sets accumulate over rounds. Round 0 plans: a, b = DB7; c, d = HX1017."""
import sys, json, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib157 as L
R = 'results'; MENU = L.MENU; idx = lambda w: MENU.index(int(w))
C7 = np.load('../E-0128/results/p52/calib152.npz')['cost'].astype(float)
Z = np.load('../E-0128/results/p69/costs69.npz'); C69 = np.maximum(Z['mean'], 0).astype(float)
for k in range(1, 5): C69[:, k] = np.minimum(C69[:, k], C69[:, k - 1])
FIXED = np.zeros(768, bool); FIXED[10 * 32:18 * 32] = True
def load_state():
    p = f'{R}/plans/state.json'
    if os.path.exists(p): return json.load(open(p))
    return dict(rounds=[], forbid={k: np.zeros((768, 5), bool).tolist() for k in 'abcd'}, bits={'a': np.load(f'{R}/data/bits_DB7.npy').tolist(), 'b': np.load(f'{R}/data/bits_DB7.npy').tolist(),
                'c': np.load(f'{R}/data/bits_HX1017.npy').tolist(), 'd': np.load(f'{R}/data/bits_HX1017.npy').tolist()}, screens={'a': 'DB7', 'b': 'DB7', 'c': 'HX1017', 'd': 'HX1017'}, nreq=[])
def cw_table():
    return np.load(f'{R}/data/cw_head.npz')['cw'].reshape(768, 5)       # mean over streams of sum_t c_{h,t}^2 for head h at uniform width w (cols = MENU)
def build(r):
    S = load_state(); info = dict(round=r)
    scr = {k: json.load(open(f'{R}/data/screen_{S["screens"][k]}.json')) for k in 'abcd'}
    # a, c: flagged pairs of the previous replay (Bonferroni over 768 heads)
    newf = {}
    for k in 'ac':
        f = np.array(scr[k]['flag_bonf']); b = np.array(S['bits'][k]); fb = np.array(S['forbid'][k], bool)
        add = [(h, int(b[h])) for h in np.nonzero(f)[0] if not fb[h, idx(b[h])]]; newf[k] = add
        for h, w in add: fb[h, idx(w)] = True
        S['forbid'][k] = fb.tolist(); info[f'n_new_forbidden_{k}'] = len(add)
    cw = cw_table()
    for k, ref in (('b', 'a'), ('d', 'c')):
        n_r = len(newf[ref]); b = np.array(S['bits'][k]); fb = np.array(S['forbid'][k], bool)
        cand = [(cw[h, idx(b[h])], h) for h in range(768) if not fb[h, idx(b[h])]]; cand.sort(reverse=True)
        for _, h in cand[:n_r]: fb[h, idx(b[h])] = True
        S['forbid'][k] = fb.tolist(); info[f'n_new_forbidden_{k}'] = n_r
    new = {}
    for k in 'ab': new[k] = L.eq8_plan(C7, np.array(S['forbid'][k], bool))
    for k in 'cd': new[k] = L.hyb_repair(np.load(f'{R}/data/bits_HX1017.npy'), C69, np.array(S['forbid'][k], bool), FIXED)
    for k in 'abcd':
        old = np.array(S['bits'][k]); info[f'changed_vs_prev_{k}'] = int((new[k] != old).sum()); info[f'bytes_{k}'] = L.by(new[k]); S['bits'][k] = new[k].tolist()
        np.save(f'{R}/plans/{k}_r{r}.npy', new[k]); S['screens'][k] = f'{k}_r{r}'
    S['rounds'].append(info); json.dump(S, open(f'{R}/plans/state.json', 'w')); print(json.dumps(info))
if __name__ == '__main__':
    os.makedirs(f'{R}/plans', exist_ok=True); build(int(sys.argv[1]))
