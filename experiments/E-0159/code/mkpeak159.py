"""E-0159 p1 step 3/4 tables from results/data/{peak,tp}. usage (experiments/E-0159): python3 code/mkpeak159.py"""
import json, glob, os, collections
G = 2 ** 30
R = {}
for f in sorted(glob.glob('results/data/peak/*.json')):
    r = json.load(open(f)); R[(r['row'], r['B'], r['T'])] = r
rows = [('K3DB7', 'DB7'), ('K3HX1017', 'HX1017'), ('K3a', 'a'), ('K3b', 'b'), ('K3c', 'c'), ('K3d', 'd'), ('K3G7c', 'G7 (= G7c152)')]
print('| plan | live state B / row | ledger B | ledger - live | slice (state + KV at Tcap) MB / row, T 2,048 | T 16,384 | decode scratch MB / row | conv MB / row |'); print('|' + '---|' * 8)
for k, n in rows:
    a = R.get((k, 1, 2048)); b = R.get((k, 1, 16384))
    if not a: continue
    print(f"| {n} | {a['live_state_bytes_per_row']:,.0f} | {a['ledger_bytes']:,} | {a['ledger_minus_live']:.0f} | {a['slice_alloc_per_row'] / 1e6:.3f} | {b['slice_alloc_per_row'] / 1e6:.3f} | {a['scratch_per_row'] / 1e6:.3f} | {a['conv_state_bytes_per_row'] / 1e6:.3f} |" if b else f"| {n} | {a['live_state_bytes_per_row']:,.0f} | {a['ledger_bytes']:,} | {a['ledger_minus_live']:.0f} | {a['slice_alloc_per_row'] / 1e6:.3f} | - | {a['scratch_per_row'] / 1e6:.3f} | {a['conv_state_bytes_per_row'] / 1e6:.3f} |")
print()
print('| plan | T | B | torch peak alloc GiB | device peak GiB | alloc before run GiB | device peak - after-weights, per sequence GiB (/B) | all sequences reached total length T |'); print('|' + '---|' * 8)
for k, n in rows:
    for T in (2048, 16384):
        for B in (1, 120):
            r = R.get((k, B, T))
            if not r: print(f'| {n} | {T} | {B} | missing |'); continue
            ok = r['total_len_min_max'] == [T, T]
            print(f"| {n} | {T} | {B} | {r['peak_alloc'] / G:.2f} | {r['dev_peak_used'] / G:.2f} | {r['alloc_before_run'] / G:.2f} | {r['dev_peak_minus_after_weights_per_seq'] / G:.3f} | {ok} |")
print()
print('marginal per sequence between B=1 and B=120 (device peak, MB) and the per-plan spread')
for T in (2048, 16384):
    vals = {}
    for k, n in rows:
        a, b = R.get((k, 1, T)), R.get((k, 120, T))
        if a and b: vals[n] = (b['dev_peak_used'] - a['dev_peak_used']) / 119 / 1e6
    if vals: print(T, {n: round(v, 2) for n, v in vals.items()}, 'max-min', round(max(vals.values()) - min(vals.values()), 3), 'MB per sequence')
for B in (1, 120):
    for T in (2048, 16384):
        v = {n: R[(k, B, T)]['dev_peak_used'] / G for k, n in rows if (k, B, T) in R}
        pa = {n: R[(k, B, T)]['peak_alloc'] / G for k, n in rows if (k, B, T) in R}
        if v: print(f'B={B} T={T}: device peak GiB', {n: round(x, 3) for n, x in v.items()}, 'max-min', round(max(v.values()) - min(v.values()), 3), '| torch peak alloc max-min', round(max(pa.values()) - min(pa.values()), 3), 'GiB')
print()
print('throughput windows (600 s, pool 2,048, MF tier 512)')
for f in sorted(glob.glob('results/data/tp/timing_*.jsonl')):
    d = json.loads(open(f).readline()); print(os.path.basename(f), {k: d.get(k) for k in ('MF', 'B', 'window', 'peak_gib')}, {k: d.get(k) for k in ('tok', 'tok_per_s', 'calls', 'wall', 'prefill_n', 'per_row_mib')})
