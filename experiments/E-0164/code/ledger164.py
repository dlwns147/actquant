"""E-0164 step 4a: live state bytes per sequence of the packed layout (G0.Lay: codes NB + aux 2 NA bytes per layer, queue 8 (K + V + 8) per head) against the plan file ledger."""
import sys, torch, json
import gdn126 as G0
out = {}
for n in ('STEP579', 'GGA579', 'DP579'):
    d = torch.load(f'/SSD/actquant_rloop/E-0164/plans/plan_{n}.pt', map_location='cpu'); tot = 0; fields = dict(codes=0, aux=0, queue=0); nh = 0
    for j, (bits, w) in sorted(d['plan'].items()):
        L = G0.Lay(bits, w, 'cpu'); H = L.H
        fields['codes'] += L.NB * (L.NB > 1 or sum(1 for b in L.bits if b < 16) > 0) if True else 0
        fields['aux'] += 2 * L.NA; fields['queue'] += 8 * (128 + 4 + 128 + 4) * H; nh += H
    fields['counters'] = 4 * len(d['plan']); tot = sum(fields.values())
    out[n] = dict(heads=nh, **fields, total=tot, bits_per_value=tot * 8 / (nh * 128 * 128))
    print(n, out[n])
json.dump(out, open('/SSD/actquant_rloop/E-0164/results/ledger164.json', 'w'), indent=1)
