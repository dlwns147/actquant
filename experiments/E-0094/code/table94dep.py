"""E-0094 exec_10 table: results/dep/peak_<pick>.json -> results/dep/table.md / table.json. GiB = 2**30.
modeled = Q-038 function (pick 'deployed_gib'; arm 6 T24a: report s = 11,776 figure 18.612229824); tier = deployed / (1 + over_tier_pct / 100) (arm 6: 18.456 per prog_s.json cap / 1.01).
split of modeled: KV = B x 17,216 x kv bytes/token (kvlayout sp3), c = 1,250,426,880 B (Q-038 fit; arm 6 same), weights = modeled - KV - c.
split of measured peak: weights = packed linears + the other bf16 params (SW.weight_bytes); KV = allocator bytes after eng.alloc minus before (all KV buffers incl. raw sink / ring); other = peak - weights - KV
 (activations, CUDA-graph pool, prefill transient, resident non-weight objects of the process)."""
import json, glob, os
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0094/results'; G = 2 ** 30; C = 1250426880; RES = 17216
order = [f'{t}_{a}' for t in ('T1', 'T24a', 'T24c') for a in ('uniform', 'knap', 'grid', 'knap_long', 'knap_short', 'prog')]
rows = []
for name in order:
    f = f'{E}/dep/peak_{name}.json'
    if not os.path.exists(f): continue
    d = json.load(open(f)); pk = d['pick']; B = d['B']; tier = name.split('_')[0]
    if name == 'T24a_prog': mod = 18.612229824066176; tierg = 18.64006813049318 / 1.01
    else: mod = pk['deployed_gib']; tierg = mod / (1 + pk['over_tier_pct'] / 100)
    kvm = B * RES * d['arch_kv_bytes_per_token'] / G if name != 'T24a_prog' else None
    if name == 'T24a_prog': kvm = json.load(open(f'{E}/probes/prog_s.json'))['11776']['kv_formula_24rows'] / G
    xt = json.load(open(f'{E}/probes/prog_s.json'))['11776']['extra_gib'] if name == 'T24a_prog' else 0.0   # arm 6 modeled figure also carries the measured 'extra' (exec_7)
    wm = mod - kvm - C / G - xt; cap = tierg * 1.01
    run = {r['kind']: r for r in d['runs']}; dep = run.get('dep') or run.get('deppg'); ref = run.get('sw') or run.get('pg')
    wb = d['weights']['total']; kvmeas = (dep['after_alloc'] - dep['base']); kk = dep['kv']; kvp = kk.get('packed_total', kk.get('arena_bytes')); kvr = kk.get('raw_total', kk.get('raw_per_row', 0) * kk.get('raw_rows', 1))
    pa, pr = dep['peak_alloc'] / G, dep['peak_reserved'] / G; oth = dep['peak_alloc'] - wb - kvmeas
    rows.append(dict(pick=name, B=B, tier_gib=tierg, cap_gib=cap, modeled=mod, peak_alloc=pa, peak_reserved=pr, slack_alloc=cap - pa, slack_reserved=cap - pr, fits_alloc=pa <= cap, fits_reserved=pr <= cap,
                     fits_modeled=mod <= cap, gap=pa - mod, d_weights=wb / G - wm, d_kv=kvmeas / G - kvm, d_other=oth / G - C / G, w_meas=wb / G, w_mod=wm, kv_meas=kvmeas / G, kv_mod=kvm, other_meas=oth / G, c=C / G,
                     base_resident_extra=(dep['base'] - wb) / G, ctx_proc_used=dep['proc_used_incl_ctx'] / G, ref_kind=ref['kind'] if ref else None, ref_peak_alloc=ref['peak_alloc'] / G if ref else None,
                     ref_peak_reserved=ref['peak_reserved'] / G if ref else None, tmax=dep['tmax'], kv_packed=kvp / G, kv_raw=kvr / G, extra_modeled=xt, engine=dep['kind']))
json.dump(rows, open(f'{E}/dep/table.json', 'w'), indent=1)
h = '| pick | B | engine | modeled GiB | peak alloc GiB | peak reserved GiB | tier x 1.01 | slack (alloc) | slack (reserved) | fits alloc / reserved | modeled fits |\n|---|---|---|---|---|---|---|---|---|---|---|\n'
t1 = h + ''.join(f"| {r['pick']} | {r['B']} | {r['engine']} | {r['modeled']:.3f} | {r['peak_alloc']:.3f} | {r['peak_reserved']:.3f} | {r['cap_gib']:.3f} | {r['slack_alloc']:+.3f} | {r['slack_reserved']:+.3f} | {'yes' if r['fits_alloc'] else 'NO'} / {'yes' if r['fits_reserved'] else 'NO'} | {'yes' if r['fits_modeled'] else 'NO'} |\n" for r in rows)
h2 = '| pick | gap (alloc - modeled) | weights meas / mod / d | KV meas / mod / d | other meas / c / d | KV meas = packed + raw (Tmax) | padded-engine peak alloc / reserved (same process) |\n|---|---|---|---|---|---|---|\n'
t2 = h2 + ''.join(f"| {r['pick']} | {r['gap']:+.3f} | {r['w_meas']:.3f} / {r['w_mod']:.3f} / {r['d_weights']:+.3f} | {r['kv_meas']:.3f} / {r['kv_mod']:.3f} / {r['d_kv']:+.3f} | {r['other_meas']:.3f} / {r['c']:.3f} / {r['d_other']:+.3f} | {r['kv_packed']:.3f} + {r['kv_raw']:.3f} ({r['tmax']}) | {r['ref_peak_alloc']:.3f} / {r['ref_peak_reserved']:.3f} |\n" for r in rows)
open(f'{E}/dep/table.md', 'w').write('## Fit\n' + t1 + '\n## Gap modeled vs measured (GiB)\n' + t2); print(t1); print(t2)
