"""E-0128 p63 (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128): p63/urun = K3-KV unit plans. Cells = U_base + the 48 groups p61 did NOT measure x {2,3,4} (layer j even -> g in {1,3}, odd -> {0,2}) + all 96 groups x {6,8}.
Writes p63/cells_all.txt, p63/shards/s<i>.txt (24 tags each, U_base in shard 0); copies D=128 traces/items/sub files from p61."""
import json, os, shutil
out = 'p63/urun'; os.makedirs(out, exist_ok=True); os.makedirs('p63/shards', exist_ok=True)
for f in ['traces_D128.json', 'items_D128.json'] + [f'sub_b{h}.json' for h in range(4)]: shutil.copy(f'p61/{f}', f'p63/{f}')
json.dump(dict(W=[[[3, 3]] * 4] * 8, avg=3.0, note='E-0128 p63 K3'), open(f'{out}/kv_K3.json', 'w'))
R9 = json.load(open('p9/urun/runs.json')); R52 = json.load(open('p52/urun/runs.json')); R = {}; tags = []
b = dict(R9['U_base']); b['kvplan'] = 'kv_K3.json'; R['U_base'] = b
for j in range(24):
    for g in range(4):
        meas61 = g in ((0, 2) if j % 2 == 0 else (1, 3))
        for w in (2, 3, 4, 6, 8):
            if w <= 4 and meas61: continue
            t = f'U_st_{j}_{g}_{w}'; src, S = ('p52/urun', R52) if w == 3 else ('p9/urun', R9)
            r = dict(S[t]); r['kvplan'] = 'kv_K3.json'; R[t] = r; tags.append(t)
            dst = f'{out}/plan_{t}.pt'
            if not os.path.lexists(dst): os.symlink(os.path.abspath(f'{src}/plan_{t}.pt'), dst)
json.dump(R, open(f'{out}/runs.json', 'w'), indent=1)
allc = ['U_base'] + tags; open('p63/cells_all.txt', 'w').write('\n'.join(allc) + '\n')
for i in range(0, len(allc), 24): open(f'p63/shards/s{i // 24}.txt', 'w').write('\n'.join(allc[i:i + 24]) + '\n')
print(len(tags), 'unit plans,', (len(allc) + 23) // 24, 'shards')
