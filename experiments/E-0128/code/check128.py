"""E-0128 p1: byte ledger of enc128 vs plan124 on the E-0124 plans (container, cwd /SSD/actquant_rloop/E-0124 data). python3 check128.py <joint124.json> <plans_j dir> <calib128.npz> <reservation.json>"""
import json, sys, torch, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__)); import enc128 as E
J = json.load(open(sys.argv[1]))['plans']; enc_ring = E.set_ring(sys.argv[4]); ok = bad = 0
for k, r in J.items():
    if not r.get('M'): continue
    W = r['W'] if 'W' in r else json.load(open(f"{sys.argv[2]}/{r['kv_plan']}"))['W']
    ptok = sum(32 * w + 8 for l in W for h in l for w in h)
    kvb = E.RING + E.up(r['L_used']) * ptok
    if r['state_kind'] == 'plan':
        d = torch.load(f"{sys.argv[2]}/{r['state_plan']}", weights_only=False)['plan']; bits = np.stack([d[j][0].numpy() for j in sorted(d)])
        sb = E.state_bytes_bits(bits)
    else: sb = E.state_bytes_bits(np.full((24, 32), 32))
    tot = sb + kvb + E.QRING + E.STAGE
    good = ptok == r['kv_ptok'] and kvb == r['kv_bytes'] and sb == r['state_bytes'] and tot == r['total']
    ok += good; bad += not good
    print(k, 'OK' if good else f"MISMATCH ptok {ptok}/{r['kv_ptok']} kv {kvb}/{r['kv_bytes']} state {sb}/{r['state_bytes']} total {tot}/{r['total']}")
print('ledger check: ok', ok, 'mismatch', bad)
