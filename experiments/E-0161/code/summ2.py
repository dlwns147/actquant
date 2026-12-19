import json, glob, sys
keys = ['tile_unequal_packed_vs_scored','tile_max_abs_diff','tile_packed_vs_fp64_max','tile_scored_vs_fp64_max','ulp_S','codes_unequal','rowfac_unequal_rows','colfac_unequal','codec_same_tile_unequal','Sout_packed_vs_scored_max','Sout_max','o_unequal_bf16','o_rel_max','queue_unequal_bytes','Omax','O_below_ulp_frac']
for f in sorted(glob.glob('results/s2_*_*.json')):
    if 'L6_t64' in f: continue
    r = json.load(open(f)); print('##', f.split('/')[-1], 'layer', r['layer'], 't', r['t'])
    for h, v in r['heads'].items():
        print(f' head {h} bits {v["bits"]}')
        for k in keys:
            vals = [v['items'][str(i)][k] for i in range(4)]
            print(f'   {k:32s}', [f'{x:.3g}' if isinstance(x, float) else x for x in vals])
