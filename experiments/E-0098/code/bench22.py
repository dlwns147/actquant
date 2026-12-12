"""E-0098 exec_22 throughput table: 512-item MATH workload (bench98t), cap 16,384, 600-s window, one arm per gs15 RTX PRO 6000.
Rows: results/exec_22/gs15/bench/<eng>/timing_<arm>.jsonl (eng u = engine98u, x = engine98x, x_nw2 = engine98x E98X_NW=2) and, for arms
not re-run, exec_19's 20-min engine98u runs cut at their first 600 s (bench98w.x19). usage: python bench22.py <x22 bench dir> <x19 bench/u dir>"""
import json, os, sys
import bench98w as BW

ARMS = ['R', 'K', 'K2', 'S5', 'K3S5', 'K2S5']
out, x19 = sys.argv[1], sys.argv[2]
print('| arm | engine | MF | per-row MiB | peak GiB | window tok/s (600 s) | first 3 intervals >= 95 % live (tok/s) | their ms / step | full-slice tok/s (mean) | first / last full interval | ms / step (full slice) | intervals | prefill s | source |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for a in ARMS:
    for eng, d, src in (('engine98u', f'{out}/u', 'x22'), ('engine98u', x19, 'x19 (first 600 s of 1,200)'), ('engine98x', f'{out}/x', 'x22'), ('engine98x NW 2', f'{out}/x_nw2', 'x22')):
        r = BW.x19(d, a)
        if not r: continue
        tr = [x for x in [json.loads(l) for l in open(f'{d}/timing_{a}.jsonl')][-1]['trace'] if x[0] <= 601][1:]
        e3 = [x for x in tr if x[1] >= 0.95 * r['MF'] and x[2] > 100][:3]          # first 3 intervals with >= 95 % of the slice live
        early = ' / '.join(str(round(x[2])) for x in e3); ems = round(sum(x[1] * 1000 / x[2] for x in e3) / max(1, len(e3)), 1)
        print(f"| {a} | {eng} | {r['MF']} | {r['per_row']} | {r['peak']} | {r['win']} | {early} | {ems} | {r['full']} | {r['first']} / {r['last']} | {r['step']} | {r['n_full']} | {r['prefill_s']} | {src} |")
