"""E-0128 p66 (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128, needs torch+numpy): random 64-head bundles raised from the all-2-bit base B2 (K3 KV).
Tags R<w>_<i>: cell i of width w in {3,4,8}. Balanced design: each width draws NP permutations of the 768 heads (seed 66+w), each cut into 12 blocks of 64 -> 12 cells per permutation, every head exactly NP times.
Cell order = permutation order, so any prefix of whole permutations is balanced. Shards of 48 cells = 4 permutations (s00..s16 per width, 17*48 = 816 cells; first 13 shards = 624 cells = 'core').
Writes p66/urun/{plan_<tag>.pt, kv_K3.json, runs.json}, p66/design_w<w>.npy (int array [ncells, 64] head ids = j*32+h), p66/shards/s<kk>_w<w>.txt. Plan layout copied from p52/urun/plan_U_st_0_0_3.pt as in p64mk.py."""
import json, os
import numpy as np, torch
D = 128; QPH = 8 * (D + D + 8); NP = 68; WS = (3, 4, 8)
hb = lambda b: 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
out = 'p66/urun'; os.makedirs(out, exist_ok=True); os.makedirs('p66/shards', exist_ok=True)
T = torch.load('p52/urun/plan_U_st_0_0_3.pt', weights_only=False); names = list(T['plan'].keys()); assert len(names) == 24
json.dump(dict(W=[[[3, 3]] * 4] * 8, avg=3.0, note='E-0128 p66 K3'), open(f'{out}/kv_K3.json', 'w'))
base = dict(json.load(open('p9/urun/runs.json'))['U_base']); runs = {}
def put(tag, bits):
    plan = {nm: (torch.tensor(bits[i].copy(), dtype=T['plan'][nm][0].dtype), T['plan'][nm][1]) for i, nm in enumerate(names)}
    torch.save({'class': 'GGA', 'bits': 4, 'group': T['group'], 'pivots': 0, 'candidates': [2, 3, 4, 6, 8, 16, 32], 'plan': plan}, f'{out}/plan_{tag}.pt')
    sb = int(sum(hb(int(x)) for x in bits.reshape(-1)) + 24 * 32 * QPH + 4 * 24)
    r = dict(base); r.update(kvplan='kv_K3.json', state='P66' + tag.replace('_', ''), s32=f'plan_{tag}.pt', state_bytes=sb, idx=tag, ledger_ok=True); runs[tag] = r
tags = {}
for w in WS:
    rng = np.random.default_rng(66 + w); des = np.concatenate([rng.permutation(768).reshape(12, 64) for _ in range(NP)])
    np.save(f'p66/design_w{w}.npy', des); tags[w] = []
    for i, hs in enumerate(des):
        b = np.full(768, 2); b[hs] = w; put(f'R{w}_{i}', b.reshape(24, 32)); tags[w].append(f'R{w}_{i}')
json.dump(runs, open(f'{out}/runs.json', 'w'), indent=1)
for k in range(NP // 4):
    for w in WS: open(f'p66/shards/s{k:02d}_w{w}.txt', 'w').write('\n'.join(tags[w][48 * k:48 * (k + 1)]) + '\n')
print('cells', sum(len(v) for v in tags.values()), 'shards', len(os.listdir('p66/shards')), 'state_bytes of R3_0/R8_0', runs['R3_0']['state_bytes'], runs['R8_0']['state_bytes'])
