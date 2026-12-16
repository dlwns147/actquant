"""E-0128 p51: single-HEAD state unit plans (mkunits9 format, unit = one head (layer j, head h) at width w, KV 16 everywhere, other state fp32).
usage (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128): python3 code/mkunits51.py <out_dir> pilot | full <widths comma>
pilot: layer 0, the 8 heads of calib128 group 0 (rank[0,0:8]) x widths 2,4,6,8,16. full: all 24x32 heads at the given widths.
writes <out>/<tag>.json (tag H_st_<j>_<h>_<w>), <out>/units.json (tag -> kind st, layer, head, g, w, u=32j+h), <out>/cells_*.txt lists."""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code'); import enc128 as E
out = sys.argv[1]; mode = sys.argv[2]; os.makedirs(out, exist_ok=True); E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz')
W16 = [[[16, 16] for _ in range(4)] for _ in range(8)]
f2 = int(sum(32 * W16[l][h][k] + 8 for l in range(8) for h in range(4) for k in range(2)))
idx = {}; tags = []
def put(j, h, w):
    tag = f'H_st_{j}_{h}_{w}'; b = np.full((24, 32), 32); b[j, h] = w
    json.dump(dict(id=tag, W=W16, state_bits=b.tolist(), f2=f2, f3=E.state_bytes_bits(b)), open(f'{out}/{tag}.json', 'w'))
    g = int(np.where(rank[j] == h)[0][0]) // 8; idx[tag] = dict(kind='st', layer=j, head=h, g=g, w=w, u=32 * j + h); tags.append(tag)
if mode == 'pilot':
    for h in rank[0, 0:8]:
        for w in (2, 4, 6, 8, 16): put(0, int(h), w)
else:
    ws = [int(x) for x in sys.argv[3].split(',')]
    for j in range(24):
        for h in range(32):
            for w in ws: put(j, h, w)
json.dump(idx, open(f'{out}/units_{mode}.json', 'w'), indent=1)
open(f'{out}/tags_{mode}.txt', 'w').write('\n'.join(tags) + '\n'); print(len(tags), 'head unit plans')
