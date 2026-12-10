"""E-0094 p1 finalizer (CPU): reads results/probes/{p1_cpu.json, gpu94_A..D.json}, writes results/probes/p1_gpu.md (items 4-6) and p1_final.json.
Run: python3 code/final94.py   (no GPU, no torch)."""
import json, os
R = '/SSD/actquant_rloop/work/rloop/experiments/E-0094/results/probes'; GiB = 2 ** 30; L = 36
c = json.load(open(f'{R}/p1_cpu.json')); ld = lambda s: json.load(open(f'{R}/gpu94_{s}.json')) if os.path.exists(f'{R}/gpu94_{s}.json') else {}
A, B_, C, D = ld('A'), ld('B'), ld('C'), ld('D'); cost = c['cost']; const = cost['const']
K = {int(b): v for b, v in cost['K'].items()}; V = {int(b): v for b, v in cost['V'].items()}
mixK, mixV = [4, 2, 8, 4, 2, 4] * 6, [2, 4, 2, 8, 4, 2] * 6
CF = dict(cheapest=(2, [2] * L, [2] * L), w4kv2=(4, [2] * L, [2] * L), w4kv4=(4, [4] * L, [4] * L), mixA=(4, mixK, mixV))
fkv = lambda cf, Bn: Bn * sum(K[k] + V[v] for k, v in zip(CF[cf][1], CF[cf][2]))
fw = lambda cf: const + L * int(cost['W'][str(CF[cf][0])])
md = ['## 4. Measured peak (engine93x packed; prefill P = 832 then decode at lens near the full reservation 17,216)', '']
out = {}
if A:
    wres = A['weights_resident_bytes']
    md += [f'Weights resident in the engine: {wres / GiB:.3f} GiB (dense bf16 fake-quant copy, the same for every W width; the deployed W bytes are the formula\'s).', '',
           '| cfg | B | peak alloc GiB | peak reserved GiB | non-weight peak GiB | formula KV GiB | overhead(B) GiB | formula total GiB (const+W+KV) | deployed peak = formula + overhead GiB |', '|---|---|---|---|---|---|---|---|---|']
    ov = {}
    for r in A['peak']:
        nw = r['peak_alloc'] - wres; fk = fkv(r['cfg'], r['B']); o = nw - fk; ov.setdefault(r['B'], []).append(o); tot = fw(r['cfg']) + fk
        md.append(f"| {r['cfg']} | {r['B']} | {r['peak_alloc'] / GiB:.3f} | {r['peak_reserved'] / GiB:.3f} | {nw / GiB:.3f} | {fk / GiB:.3f} | {o / GiB:.3f} | {tot / GiB:.4f} | {(tot + o) / GiB:.4f} |")
        r.update(overhead=o, deployed=tot + o)
    ovB = {b: sum(v) / len(v) for b, v in ov.items()}; spread = {b: (min(v) / GiB, max(v) / GiB) for b, v in ov.items()}
    md += ['', f'Fit peak = formula + overhead(B): overhead(1) = {ovB.get(1, 0) / GiB:.3f} GiB (range over cfgs {spread.get(1)}), overhead(24) = {ovB.get(24, 0) / GiB:.3f} GiB (range {spread.get(24)}). Max spread = the fit residual (GiB).']
    dep = lambda cf, Bn: fw(cf) + fkv(cf, Bn) + ovB[Bn]
    T = dict(T1=(1, 0.85 * dep('w4kv2', 1)), T24b=(24, dep('w4kv2', 24)), T24c=(24, 0.85 * dep('w4kv2', 24)))
    md += ['', '| tier (measured ceiling) | B | ceiling GiB | formula-only tier GiB | cheapest deployed peak GiB | cheapest fits | W4K4V2-class? (W4+KV4 fits) |', '|---|---|---|---|---|---|---|']
    for t, (Bn, cap) in T.items():
        ch = dep('cheapest', Bn); md.append(f"| {t} | {Bn} | {cap / GiB:.4f} | {c['tiers_formula'][t]['gib']:.4f} | {ch / GiB:.4f} | {ch <= cap} | {dep('w4kv4', Bn) <= cap} |")
    out['tiers'] = {t: dict(B=Bn, cap_gib=cap / GiB, cheapest_fits=dep('cheapest', Bn) <= cap) for t, (Bn, cap) in T.items()}; out['overhead_gib'] = {b: v / GiB for b, v in ovB.items()}
else: md.append('NOT RUN (stage A missing)')
md += ['', '## 5. Throughput', '']
rate = None
if B_:
    md += ['| B | ctx | s/step | tok/s (aggregate) |', '|---|---|---|---|'] + [f"| {r['B']} | {r['ctx']} | {r['sec_per_step']:.4f} | {r['tok_per_s']:.1f} |" for r in B_['step']]
    rate = {(r['B'], r['ctx']): r['tok_per_s'] for r in B_['step']}
else: md.append('decode step timing: NOT RUN')
if C:
    md += ['', '| teacher-forced forward (K/V fake-quant cache path, per-token NLL, 1 trace) | s | peak GiB |', '|---|---|---|'] + [f"| {n} tokens | {v.get('sec', 'OOM'):.2f} | {v.get('peak_gib', 0):.1f} |" for n, v in C['tf'].items() if str(n).isdigit()]
    md.append(f"\nK/V component switch {C['tf'].get('kv_component_switch_s')} s; W component switch (ev.sample, one linear of one layer) {C['tf'].get('w_component_switch_s')} s. The forward is the model's own KIVI-cache prefill path: a lower bound for the decode-exact scorer (the decode-exact simulation is new code and is not timed here).")
else: md.append('teacher-forced timing: NOT RUN')
if D:
    g = D['gen']; md += ['', f"Generation (w4kv2 packed, B = 24 rows, 8 items, cap 16,384, greedy, limit {g['limit_min']} min): finished {len(g['finished'])}/8, total tokens {g['total_tokens']}, wall {g['wall_s']:.0f} s, aggregate {g['tok_per_s']:.1f} tok/s; per finished item (n_tokens, hit_cap): {[(f['n_tokens'], f['hit_cap']) for f in g['finished']]}; unfinished (idx, tokens) {g['unfinished_tokens']}. B = 1 s/item is the per-step timing above x tokens (a real 8-item B = 1 run does not fit the cap)."]
else: md.append('generation run: NOT RUN')
md += ['', '## 6. GPU-h per branch (conservative: every arm distinct; B = 24 aggregate rate at ctx 16,384 for all evaluations; mean 8,000 tokens per item; fp16 gen of 48 calibration traces at 16K x 48; scoring 324 x 48 forwards at the 6K time + 324 x 48 prefix forwards at 1/6 of it + switches)', '']
if rate and C and A:
    r24 = rate.get((24, 16384)); t6 = C['tf']['6144']['sec'] if '6144' in C['tf'] else C['tf'].get(6144, {}).get('sec')
    sw = (C['tf'].get('w_component_switch_s', 0) * 36 * 3 + C['tf'].get('kv_component_switch_s', 0) * 36 * 6)
    calib = 48 * 16384 / r24 / 3600; score = (324 * 48 * t6 * (1 + 1 / 6) + sw) / 3600; per_item = 8000 / r24; surv = [t for t, d in out['tiers'].items() if d['cheapest_fits']]
    narm = dict(T1=5, T24b=6, T24c=6)
    def total(tiers, n): return calib + score + (1 + sum(narm[t] for t in tiers)) * n * per_item / 3600
    br = dict(i=(['T1', 'T24b', 'T24c'], 500), ii=(['T24b', 'T24c'], 500), iii=(['T24b', 'T24c'], 300), iv=(['T24c'], 300))
    md += ['| branch | tiers (surviving) | n | calibration gen h | scoring h | evaluation h | total GPU-h | <= 40 |', '|---|---|---|---|---|---|---|---|']; fit = None
    for k, (ts, n) in br.items():
        ts2 = [t for t in ts if t in surv]; tt = total(ts2, n) if ts2 else None; ev_h = (1 + sum(narm[t] for t in ts2)) * n * per_item / 3600
        md.append(f"| ({k}) | {ts2} | {n} | {calib:.2f} | {score:.2f} | {ev_h:.2f} | {tt and round(tt, 1)} | {tt is not None and tt <= 40} |")
        if fit is None and tt is not None and tt <= 40: fit = k
    md += ['', f'First branch <= 40 GPU-h: **{fit or "none"}**.']; out['branches_fit'] = fit
else: md.append('not computable: stages A-C needed')
open(f'{R}/p1_gpu.md', 'w').write('\n'.join(md) + '\n'); json.dump(out, open(f'{R}/p1_final.json', 'w'), indent=1); print('\n'.join(md))
