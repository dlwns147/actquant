"""E-0172 p1 step 2: byte-neutral plan pool. Existing: DB7 HX1017 G7 a b c d RS SHAM (E-0169 p4/PLANS). New: 7 plans drawn with the E-0157 round generators (lib157.eq8_plan / hyb_repair)
with forbidden (head,width) sets drawn at random (seed 172, own rng per plan) instead of Bonferroni/C_w-flagged sets. Prints Eq. 8 (calib152 cost table summed over heads, as E-0169 eq8_candidates169.json), bytes, histogram.
usage (aqrl_main, vllm venv python): mkplans172.py OUTDIR"""
import sys, os, json, hashlib, copy, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib157 as L
X = '/SSD/actquant_rloop'; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
Z = np.load(f'{X}/E-0128/p52/calib152.npz'); W = [int(x) for x in Z['widths']]; col = {w: i for i, w in enumerate(W)}; C7 = Z['cost'].astype(float)
C69 = np.maximum(np.load(os.path.dirname(os.path.abspath(__file__)) + '/data/costs69.npz')['mean'], 0).astype(float)
for k in range(1, 5): C69[:, k] = np.minimum(C69[:, k], C69[:, k - 1])
eq8 = lambda b: float(sum(C7[h, col[int(w)]] for h, w in enumerate(b)))
P = f'{X}/E-0169/p4/PLANS'; names = ['DB7', 'HX1017', 'G7', 'a', 'b', 'c', 'd', 'RS', 'SHAM']
tm = torch.load(f'{P}/DB7.pt', map_location='cpu', weights_only=False); ks = sorted(tm['plan'])
bits = {}
for nm in names:
    e = torch.load(f'{P}/{nm}.pt', map_location='cpu', weights_only=False); bits[nm] = np.concatenate([e['plan'][k][0].numpy() for k in ks]).astype(int); shutil = None
    for k in ks: assert torch.equal(e['plan'][k][1], tm['plan'][k][1]), (nm, k)
MENU = L.MENU; idx = lambda w: MENU.index(int(w)); FIXED = np.zeros(768, bool); FIXED[10 * 32:18 * 32] = True
def rforbid(rng, b, m):
    fb = np.zeros((768, 5), bool); hs = rng.choice(768, m, replace=False)
    for h in hs: fb[h, idx(b[h])] = True
    return fb
new = {}
spec = [('R1', 'eq8', 40), ('R2', 'eq8', 80), ('R3', 'eq8', 160), ('R4', 'eq8', 240), ('R5', 'hyb', 60), ('R6', 'hyb', 120), ('R7', 'hyb', 240)]
for i, (nm, kind, m) in enumerate(spec):
    rng = np.random.default_rng(172000 + i)
    if kind == 'eq8': b = L.eq8_plan(C7, rforbid(rng, bits['DB7'], m))
    else: b = L.hyb_repair(bits['HX1017'], C69, rforbid(rng, bits['HX1017'], m), FIXED)
    new[nm] = b; print(nm, kind, 'forbid', m, 'bytes', L.by(b), 'diff DB7', int((b != bits['DB7']).sum()), 'diff HX1017', int((b != bits['HX1017']).sum()), flush=True)
bits.update(new); res = {}
for nm, b in bits.items():
    assert len(b) == 768
    e = copy.deepcopy(tm)
    for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
    f = f'{OUT}/{nm}.pt'
    if nm in names: f0 = f'{P}/{nm}.pt'; open(f, 'wb').write(open(f0, 'rb').read())      # existing plans: byte copy
    else: torch.save(e, f)
    r = torch.load(f, map_location='cpu', weights_only=False); assert np.array_equal(np.concatenate([r['plan'][k][0].numpy() for k in ks]).astype(int), b)
    hist = {int(w): int((b == w).sum()) for w in np.unique(b)}
    res[nm] = dict(file=f, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), bytes=L.by(b), dbytes=L.by(b) - 6998368, eq8=eq8(b), hist=hist, diff_heads_vs_DB7=int((b != bits['DB7']).sum()), origin='E-0169 p4 PLANS' if nm in names else 'new, seed 172')
for a in names:
    for c in names:
        pass
json.dump(res, open(f'{OUT}/pool172.json', 'w'), indent=1)
for nm, r in res.items(): print(f"{nm:7s} bytes {r['bytes']} ({r['dbytes']:+d}) eq8 {r['eq8']:.4f} diffDB7 {r['diff_heads_vs_DB7']} hist {r['hist']} {r['sha256'][:8]}")
dup = [(a, c) for a in res for c in res if a < c and np.array_equal(bits[a], bits[c])]; print('identical pairs', dup)
