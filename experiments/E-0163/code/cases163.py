"""stage-A case tables from st163 output files. usage: cases163.py out_prefix  (reads results/D_<plan>_{0-11,12-23}.pt)"""
import sys, torch, json
R = 'results/D_%s_%s.pt'
def load(p):
    o = torch.load(R % (p, '0-11')); o['layers'].update(torch.load(R % (p, '12-23'))['layers']); return o
def worst(r, h, key='e2_code'):
    v = r[key][:, :, h].float().sum(1)            # [S]
    return int(v.argmax()), float(v.max())
CASES = [('DB7', 6, 30), ('b', 5, 21), ('b', 3, 13), ('d', 3, 13), ('b', 23, 12), ('d', 23, 12), ('b', 2, 20), ('d', 2, 20), ('b', 5, 25), ('b', 5, 29)]
out = []
for p in ('DB7', 'b', 'd'):
    o = load(p)
    for (pp, j, h) in CASES:
        if pp != p: continue
        r = o['layers'][j]; b = r['bits'][h]
        # worst checkpoint: by end-to-end codes unequal (E2), tie-break queue bytes
        s, v = worst(r, h, 'e2_code'); sq = int((r['q_bytes_P'][:, :, h] + r['q_bytes_V'][:, :, h]).float().sum(1).argmax())
        for tag, S_ in (('worst e2 codes', s), ('worst queue bytes', sq)):
            g = lambda k: r[k][S_, :, h].tolist()
            out.append(dict(case=f'{p} {j}/{h}', bits=b, which=tag, t=r['steps'][S_], items=4,
                tile64_err_packed=[float(x) for x in r['t64_err_pk'][S_, :, h]], tile64_err_ref=[float(x) for x in r['t64_err_ref'][S_, :, h]], tile_absmax64=[float(x) for x in r['t64_absmax'][S_, :, h]], O_absmax=[float(x) for x in r['O_absmax'][S_, :, h]],
                in_k_neq=g('in_k'), in_a_neq=g('in_a'), in_bk_neq=g('in_bk'), in_rel=[float(x) for x in r['in_rel'][S_, :, h]], tile_neq=g('tile_neq'),
                e1_code=g('e1_code'), e1_row=g('e1_row'), e1_col=g('e1_col'), e2_code=g('e2_code'), e2_row=g('e2_row'), e2_col=g('e2_col'),
                q_bytes_P=g('q_bytes_P'), q_bytes_V=g('q_bytes_V'), q_scale=g('q_scale'), qfill=g('qfill'), state_neq=g('state_neq'), o_neq=g('o_neq'), o_gt1ulp=g('o_gt1ulp'), tile_beyond_bound=g('tile_beyond_bound'), tile_beyond_bound_R0row=g('tile_beyond_bound_R0row'), tile_below_bound=g('tile_below_bound'),
                a2_fq_vs_pk=g('a2_fq_vs_pk'), a2_fq_vs_ref=g('a2_fq_vs_ref')))
json.dump(out, open(sys.argv[1] + '_cases.json', 'w'))
for c in out:
    print(f"== {c['case']} bits {c['bits']} [{c['which']}] t={c['t']}")
    for k, v in c.items():
        if k in ('case', 'bits', 'which', 't', 'items'): continue
        print('  ', k, [round(x, 12) if isinstance(x, float) else x for x in v])
