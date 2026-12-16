"""E-0128 p61 step 2 (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128): p61/urun = K3-KV unit plans. runs.json: U_base (fp32 state) + U_st_<j>_<g>_<b> (b in 2,3,4) for the selected groups; every entry gets
kvplan kv_K3.json (all KV widths 3). Plan files are symlinked from p9/urun (b=2,4) and p52/urun (b=3). Groups: all 96 (--all) or 48 = layer j even -> g in {0,2}, odd -> g in {1,3} (every impact rank
level once per two layers). Writes p61/cells_all.txt (tags, U_base first), p61/shards/s<i>.txt (24 tags each, U_base in shard 0)."""
import json, os, sys
ALL = '--all' in sys.argv; out = 'p61/urun'; os.makedirs(out, exist_ok=True); os.makedirs('p61/shards', exist_ok=True)
json.dump(dict(W=[[[3, 3]] * 4] * 8, avg=3.0, note='E-0128 p61 K3'), open(f'{out}/kv_K3.json', 'w'))
R9 = json.load(open('p9/urun/runs.json')); R52 = json.load(open('p52/urun/runs.json')); R = {}; tags = []
b = dict(R9['U_base']); b['kvplan'] = 'kv_K3.json'; R['U_base'] = b
for j in range(24):
    for g in range(4):
        if not ALL and g not in ((0, 2) if j % 2 == 0 else (1, 3)): continue
        for w in (2, 3, 4):
            t = f'U_st_{j}_{g}_{w}'; src, S = ('p52/urun', R52) if w == 3 else ('p9/urun', R9)
            r = dict(S[t]); r['kvplan'] = 'kv_K3.json'; R[t] = r; tags.append(t)
            dst = f'{out}/plan_{t}.pt'
            if not os.path.lexists(dst): os.symlink(os.path.abspath(f'{src}/plan_{t}.pt'), dst)
json.dump(R, open(f'{out}/runs.json', 'w'), indent=1)
open('p61/cells_all.txt', 'w').write('\n'.join(['U_base'] + tags) + '\n')
allc = ['U_base'] + tags
for i in range(0, len(allc), 24): open(f'p61/shards/s{i // 24}.txt', 'w').write('\n'.join(allc[i:i + 24]) + '\n')
print(len(tags), 'unit plans,', (len(allc) + 23) // 24, 'shards'); print(R[tags[0]])
