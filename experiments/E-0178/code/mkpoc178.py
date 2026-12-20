"""E-0178 PoC (user G-110/G-111 12-20: PoC size, not verdict size). After the frozen held-out check: 200 MATH items (stratified by length bin,
seed 0, from the E-0169 dev panel MATH_b0+b1 = 930), one seed 162001, cap 16,384 unchanged, quad/PW, K3. Arms: HX1017 (incumbent, run fresh on
the same engine) + every DIFFERENT model allocation among B1, B2 (an arm identical to HX1017 or to an earlier arm is dropped).
usage: python3 mkpoc178.py R  (R = /SSD/actquant_rloop/E-0178)"""
import json, sys, random, collections, numpy as np, torch
R = sys.argv[1]; Q = '/SSD/actquant_rloop/E-0169/p4/queue'; HX = '/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt'
items = json.load(open(f'{Q}/MATH_b0.json')) + json.load(open(f'{Q}/MATH_b1.json'))
by = collections.defaultdict(list)
for it in items: by[it.get('bin', 'na')].append(it)
rng = random.Random(0); N = 200; pick = []
for b in sorted(by):
    k = round(N * len(by[b]) / len(items)); rng.shuffle(by[b]); pick += by[b][:k]
pick = pick[:N]; json.dump(pick, open(f'{R}/poc/math200.json', 'w'))
def bits(f): d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
al = json.load(open(f'{R}/alloc/alloc178.json'))['arms']; seen = {'hx': bits(HX)}; lines = [f'hx_math_s1 quad {HX} math 162001 {R}/poc/math200.json {R}/poc/out']
for nm in ('B1', 'B2'):
    if nm not in al: continue
    b = bits(al[nm]['file']); dup = [k for k, v in seen.items() if np.array_equal(v, b)]
    if dup: print(nm, 'identical to', dup, '-> dropped'); continue
    seen[nm.lower()] = b; lines.append(f'{nm.lower()}_math_s1 quad {al[nm]["file"]} math 162001 {R}/poc/math200.json {R}/poc/out')
import os
if os.path.exists(f'{R}/poc/extra.txt'): lines += [l.strip() for l in open(f'{R}/poc/extra.txt') if l.strip()]   # E-0179 C2DP arm (PI 12-20 19:2x), same items/seed/codec
open(f'{R}/poc/queue.txt', 'w').write('\n'.join(lines) + '\n'); print(len(pick), 'items; bins', collections.Counter(i.get('bin') for i in pick)); print('\n'.join(lines))
