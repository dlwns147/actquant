"""E-0128 p27 (aqrl_main, torch): bits_<tag>.npy [768] -> plan_<tag>.pt in the E-0124 GGA format (same as mkrun128). usage: python mkplan27.py <calib118.pt> <dir> <tag> ...  (also --verify <ref bits.npy> <ref plan.pt> to check the writer reproduces an existing plan)"""
import sys, numpy as np, torch
SW = [2, 4, 6, 8, 16, 32]
def write(calib, bits, path):
    Cs = torch.load(calib, weights_only=False); names, Hs = Cs['names'], Cs['H']; assert Cs['widths'] == SW and len(names) == 24
    flat = torch.tensor(np.asarray(bits).reshape(-1)); plan = {}; off = 0
    for nm, H in zip(names, Hs): plan[nm] = (flat[off:off + H].clone(), Cs['w'][nm]); off += H
    d = {'class': 'GGA', 'bits': 4, 'group': Cs['group'], 'pivots': int((flat == 16).sum()), 'candidates': SW, 'plan': plan}
    torch.save(d, path); return d
if sys.argv[1] == '--verify':
    calib, rb, rp = sys.argv[2:5]; d = write(calib, np.load(rb), '/tmp/_v27.pt'); r = torch.load(rp, weights_only=False)
    ok = all(torch.equal(d['plan'][k][0], r['plan'][k][0]) and torch.equal(d['plan'][k][1], r['plan'][k][1]) for k in r['plan']) and r['pivots'] == d['pivots'] and r['group'] == d['group'] and list(r['plan']) == list(d['plan'])
    print('verify', ok, {k: r[k] for k in r if k != 'plan'}.keys()); sys.exit(0 if ok else 1)
calib, dd = sys.argv[1:3]
for tag in sys.argv[3:]: write(calib, np.load(f'{dd}/bits_{tag}.npy'), f'{dd}/plan_{tag}.pt'); print('wrote', tag)
