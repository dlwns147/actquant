"""E-0118 p2: per-GPU job chains (static list scheduling on estimated GPU-h, PK / SPK cells first so the S20 / S30 smoke can be read before
any S20 / S30 pilot cell starts). Prints 'gpu<TAB>cmd' lines for x118.sh run.
  Diagnostics (fact 0): GPU 0 = PK solo (item 505 only) ; PK 20 smoke items at max-seqs 4; GPU 1 = the same two with plan_ALL32 (cap 2,048, util 0.8 as p1).
  Smoke (fact 1 known-answer): GPU 2 = S20 @ 80 MB, GPU 4 = S30 @ 80 MB (20 smoke items, k 0, cap 16,384, E113_CHECK=1, max-seqs 32, as p1 smokeB).
  Pilot (fact 2): pilot118 x k in {0,1,2} x {PK, SPK, S20, S30} x {80, 96, 128} MB + {S20, S30} x 160 MB; PK / SPK util 0.9 (= p1), S20 / S30 util 0.85
  (room for the fp32 shadow, E118_S32_ROWS=400 rows)."""
R = 'python -u code/run118.py --items items/pilot118.json --out pilot2 --max-seqs 96'
SM = 'python -u code/run118.py --items items/screen118_6981_7001.json --k 0 --max-seqs 32'
D = 'python -u code/run118.py --items items/screen118_6981_7001.json --out s32dbg --k 0 --cap 2048 --util 0.8 --mb 400'
A32 = '--arm SPK --sched-arm PK --s32 plans/plan_ALL32.pt'
EST = dict(PK=0.14, SPK=0.23, S20=0.32, S30=0.32)
pre = {0: [f'{D} --arm PK --ids-file items/ids505.json --max-seqs 32 --tag solo', f'{D} --arm PK --max-seqs 4 --tag ms4'],
       1: [f'E118_S32_ROWS=400 {D} {A32} --ids-file items/ids505.json --max-seqs 32 --tag solo', f'E118_S32_ROWS=400 {D} {A32} --max-seqs 4 --tag ms4'],
       2: [f'E113_CHECK=1 E118_S32_ROWS=400 {SM} --arm SPK --sched-arm S20 --s32 plans/plan_S20.pt --mb 80 --util 0.85 --out smokeC --tag S20m80'],
       4: [f'E113_CHECK=1 E118_S32_ROWS=400 {SM} --arm SPK --sched-arm S30 --s32 plans/plan_S30.pt --mb 80 --util 0.85 --out smokeC --tag S30m80']}
t = {0: 0.1, 1: 0.1, 2: 0.25, 4: 0.25, 5: 0.0, 7: 0.0}
jobs = []
for a in ('SPK', 'PK'):
    for M in (80, 96, 128):
        for k in (0, 1, 2): jobs.append((a, M, k))
for a in ('S20', 'S30'):
    for M in (80, 96, 128, 160):
        for k in (0, 1, 2): jobs.append((a, M, k))
chains = {g: list(pre.get(g, [])) for g in t}
for a, M, k in jobs:
    g = min(t, key=lambda x: (t[x], x)); t[g] += EST[a]
    if a in ('PK', 'SPK'): chains[g].append(f'{R} --util 0.9 --arm {a} --mb {M} --k {k} --tag m{M}k{k}')
    else: chains[g].append(f'E118_S32_ROWS=400 {R} --util 0.85 --arm SPK --sched-arm {a} --s32 plans/plan_{a}.pt --mb {M} --k {k} --tag {a}m{M}k{k}')
if __name__ == '__main__':
    import sys
    for g in sorted(chains):
        print(f'{g}\t' + '; '.join(chains[g]))
        print(f'# gpu {g} est {t[g]:.2f} h, {len(chains[g])} cmds', file=sys.stderr)
