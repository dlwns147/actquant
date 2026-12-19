"""summaries of st163 output: per-width totals of every stage metric and the classification counts. usage: sum163.py out.pt"""
import sys, torch, collections
o = torch.load(sys.argv[1])
for f in sys.argv[2:]: o['layers'].update(torch.load(f)['layers'])
tot = collections.defaultdict(lambda: collections.defaultdict(float)); nh = collections.Counter()
for j, r in o['layers'].items():
    bits = r['bits']
    for k in ('tile_neq', 'e1_code', 'e1_row', 'e1_col', 'e2_code', 'e2_row', 'e2_col', 'q_bytes_P', 'q_bytes_V', 'q_scale', 'state_neq', 'o_neq', 'o_gt1ulp', 'in_q', 'in_k', 'in_a', 'in_bk', 'tile_beyond_bound', 'tile_beyond_bound_R0row', 'tile_below_bound', 'a2_fq_vs_pk', 'a2_fq_vs_ref', 'a2_ref_vs_pk'):
        if k not in r: continue
        v = r[k].float()                        # [S,R,H]
        for h, b in enumerate(bits): tot[b][k] += float(v[:, :, h].sum())
    for h, b in enumerate(bits): nh[b] += 1
    if 'pe' in r:
        for k, v in r['pe'].items():
            if k == 'cls_idx': continue
            if k == 'cls':
                for kk, vv in v.items():
                    if not kk.startswith('maxd'): tot['prompt_end_cls'][kk] += float(vv.sum())
            else: tot['prompt_end'][k] += float(v.float().sum())
    for k in ('ch_code', 'ch_row', 'ch_col', 'ch_state', 'ch_q_bytes', 'ch_q_scale', 'ch_qfill_neq'):
        if k in r:
            v = r[k].float()
            for h, b in enumerate(bits):
                tot[b][k + '_t_first'] += float(v[0, :, h].sum()); tot[b][k + '_t_mid'] += float(v[len(v) // 2, :, h].sum()); tot[b][k + '_t_last'] += float(v[-1, :, h].sum())
    for k in ('probe_q_bytes', 'probe_q_scale'):
        if k in r: tot['probe'][k] += float(r[k].sum())
    for c in r.get('cls_qb', []):
        for k in ('n', 'unexpl_bound', 'd_le1', 'd_le4', 'd_le16', 'd_gt16'): tot['qb'][k] += c[k]
        tot['max']['qb_dmax'] = max(tot['max']['qb_dmax'], c['dmax']); tot['max']['qb_dap_over_bound'] = max(tot['max']['qb_dap_over_bound'], c['dap_over_bound'])
    for nm in ('cls_q', 'cls_q7'):
      for c in r.get(nm, []):
        for k, v in c.items():
            if k == 't': continue
            if k in ('maxd_byte', 'max_scale_ulp', 'bound_over_ap'): tot['max'][nm + '_' + k] = max(tot['max'][nm + '_' + k], v)
            else: tot[nm][k] += float(v.sum() if hasattr(v, 'sum') else v)
    for c in r['cls']:
        hb = torch.tensor([bits[h] for h in c['head'].tolist()])
        for ev in ('e1', 'e2'):
            for k, v in c[ev].items():
                if k.startswith('maxd'): tot['max'][ev + '_' + k] = max(tot['max'][ev + '_' + k], float(v.max()))
                else:
                    for b in set(bits): tot[b][ev + '_' + k] += float(v[hb == b].sum())
S = len(next(iter(o['layers'].values()))['steps'])
print('checkpoints', S, 'items', len(o['items']), 'layers', list(o['layers']))
for b in sorted((k for k in tot if k not in ('max',)), key=str):
    print('== width', b, 'heads', nh[b]); print({k: (int(v) if v == int(v) else round(v, 3)) for k, v in tot[b].items()})
print('max boundary distance of explained (u=2^-24 units):', dict(tot['max']))
