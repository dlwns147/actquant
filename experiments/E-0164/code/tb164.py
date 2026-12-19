"""list the checkpoints / items / heads with tile_beyond_bound > 0 at quantised widths. usage: tb164.py out.pt..."""
import sys, torch
for f in sys.argv[1:]:
    o = torch.load(f)
    for j, r in o['layers'].items():
        bits = torch.tensor(r['bits'])
        for key in ('tile_beyond_bound', 'tile_beyond_bound_R0row'):
            v = r[key]
            nz = ((v > 0) & (bits < 16)[None, None, :]).nonzero()
            for s, i, h in nz.tolist():
                print(f.split('/')[-1], 'layer', j, key, 't', r['steps'][s], 'item', i, 'head', h, 'bits', int(bits[h]), 'n', int(v[s, i, h]), 'tile_neq', int(r['tile_neq'][s, i, h]), 'e2_code', int(r['e2_code'][s, i, h]), 't64_err_pk', float(r['t64_err_pk'][s, i, h]), 't64_err_ref', float(r['t64_err_ref'][s, i, h]), 't64_absmax', float(r['t64_absmax'][s, i, h]))
