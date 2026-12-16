"""E-0128 p65 step 1 (cwd = E-0128 assets dir, plain python3): p65/urun = K3-KV unit plans for ALL 96 state groups x widths {2,3,4,6,8}.
Reads plan tar extracted at p65/src/{p9,p52}/urun. Writes p65/urun/{plan_*.pt symlink? no: copies by symlink, runs.json, kv_K3.json}, p65/shards/s<i>.txt (U_base in shard 0), p65/cells_all.txt."""
import json, os
out = 'p65/urun'; os.makedirs(out, exist_ok=True); os.makedirs('p65/shards', exist_ok=True)
json.dump(dict(W=[[[3, 3]] * 4] * 8, avg=3.0, note='E-0128 p65 K3'), open(f'{out}/kv_K3.json', 'w'))
R9 = json.load(open('p65/src/p9/urun/runs.json')); R52 = json.load(open('p65/src/p52/urun/runs.json'))
R = {}; tags = []; b = dict(R9['U_base']); b['kvplan'] = 'kv_K3.json'; R['U_base'] = b
for j in range(24):
    for g in range(4):
        for w in (2, 3, 4, 6, 8):
            t = f'U_st_{j}_{g}_{w}'; src, S = ('p65/src/p52/urun', R52) if w == 3 else ('p65/src/p9/urun', R9)
            r = dict(S[t]); r['kvplan'] = 'kv_K3.json'; R[t] = r; tags.append(t); dst = f'{out}/plan_{t}.pt'
            if not os.path.lexists(dst): os.symlink(os.path.abspath(f'{src}/plan_{t}.pt'), dst)
json.dump(R, open(f'{out}/runs.json', 'w'), indent=1)
allc = ['U_base'] + tags; open('p65/cells_all.txt', 'w').write('\n'.join(allc) + '\n')
NS = 8; per = (len(allc) + NS - 1) // NS
for i in range(NS): open(f'p65/shards/s{i}.txt', 'w').write('\n'.join(allc[i * per:(i + 1) * per]) + '\n')
print(len(tags), 'unit plans', NS, 'shards of', per)
