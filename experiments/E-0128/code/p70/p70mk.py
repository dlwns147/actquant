"""E-0128 p70 (container, cwd E-0128, torch only). usage: p70mk.py <taglist> <urun dir>
KV cells: K_<l>_<k|v>_<w> = attention layer l (0..7), K or V of all 4 KV heads at width w, every other unit NOT quantized (W 0 = exact no-op; w 16 = cast-only 16-bit).
 X_<name> = whole-plan cells from <dir>/xplans.json?? -> W given in file xw_<name>.json at <urun>/ (written by caller). State always fp32 (plan_ALL32f), W4 weights, fp32 compute.
runs.json entries: kvplan, state 'fp32', iL = first model layer touched (4*l+3)."""
import json, os, sys
tags = [l.strip() for l in open(sys.argv[1]) if l.strip()]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
rp = f'{out}/runs.json'; runs = json.load(open(rp)) if os.path.exists(rp) else {}
for tag in tags:
    W = [[[0, 0] for _ in range(4)] for _ in range(8)]
    if tag.startswith('K_'):
        _, l, kv, w = tag.split('_'); l = int(l); w = int(w)
        for h in range(4): W[l][h][0 if kv == 'k' else 1] = w
        iL = 4 * l + 3
    elif tag.startswith('U_'):       # U_<w> all units K and V at w (K3-all etc.)
        w = int(tag.split('_')[1]); W = [[[w, w] for _ in range(4)] for _ in range(8)]; iL = 3
    elif tag.startswith('X_'):       # X_<name>: W from <out>/xw_<name>.json
        W = json.load(open(f'p70/xw/xw_{tag[2:]}.json'))['W']
        ls = [l for l in range(8) if any(W[l][h][k] > 0 for h in range(4) for k in range(2))]; iL = 4 * min(ls) + 3 if ls else 3
    elif tag == 'Z_noop': iL = 3
    else: raise SystemExit('bad tag ' + tag)
    json.dump(dict(W=W, note='p70'), open(f'{out}/kv_{tag}.json', 'w'))
    runs[tag] = dict(kvplan=f'kv_{tag}.json', state='fp32', iL=iL, state_bytes=0, idx=tag, ledger_ok=True)
json.dump(runs, open(rp, 'w'), indent=1); print(len(tags), 'plans')
