"""Collect results/smoke/arena_<row>.json (arena137.py) into arena.json {arm: {arena_bytes_2048, kv_bytes_per_token, plan_sha256, state_dtype, buffers, ...}}. usage: mkarena.py <dir> <out>"""
import json, sys
d, out = sys.argv[1], sys.argv[2]; res = {}
for arm, row in (('D93', 'K3D93'), ('G93', 'K3G93'), ('K3', 'K')):
    a = json.load(open(f'{d}/arena_{row}.json')); MF = a['slice_rows_MF']
    bufs = {k: dict(n=v['n'], bytes_per_row=v['bytes'] / MF) for k, v in a['slice_buffers_by_group'].items()}
    bufs['scratch decode SS/SO (fp32, MF rows)'] = dict(n=2 if a['scratch_bytes_per_row'] else 0, bytes_per_row=a['scratch_bytes_per_row'])
    bufs['conv state (bf16 x len 4, 24 GDN layers; from conv1d weight shape)'] = dict(n=24, bytes_per_row=a['conv_state_bytes_per_row'])
    if a['state_kind'] is None: bufs['recurrent fp32 state (HF cache, from H x 128 x 128 x 4)'] = dict(n=24, bytes_per_row=a['recurrent_state_fp32_bytes_per_row_if_dense'])
    res[arm] = dict(arena_bytes_2048=a['arena_bytes_2048'], kv_bytes_per_token=a['kv_bytes_per_token'], plan_sha256=a.get('plan_sha256'), plan_path=a.get('splan') or None, state_dtype=a['state_dtype'], state_kind=a['state_kind'],
                    state_bytes_per_seq=a['state_bytes_per_seq'], plan_head_bits_hist=a.get('plan_head_bits_hist'), buffers=bufs, n_in=a['n_in'], n_gen=a['n_gen'], gpu=a['gpu'], attn_impl=a['attn_impl'], kv_slope_linear_check=a['kv_slope_linear_check'], resident=a['resident'], resident_check_pass=bool(a['resident_check_pass']), resident_layout_sha256=a.get('resident_layout_sha256'), pw_queue=(a['resident'] or {}).get('pw_queue'),
                    components=dict(slice_alloc_per_row=a['slice_alloc_per_row'], scratch_bytes_per_row=a['scratch_bytes_per_row'], conv_state_bytes_per_row=a['conv_state_bytes_per_row'], recurrent_fp32_bytes_per_row=(a['recurrent_state_fp32_bytes_per_row_if_dense'] if a['state_kind'] is None else 0), kv_bytes_at_2048=a['kv_bytes_by_tcap']['2048'], kv_bytes_at_16384=a['kv_bytes_by_tcap']['16384'], kv_endpoint_tokens=[2048, 16384]),
                    arena_row=row, calib_tokens=a['n_in'] + a['n_gen'], calib_tokens_requested=a['Tmax'])
json.dump(res, open(out, 'w'), indent=1); print(json.dumps({k: {x: v[x] for x in ('arena_bytes_2048', 'kv_bytes_per_token', 'plan_sha256', 'state_bytes_per_seq')} for k, v in res.items()}, indent=1))
