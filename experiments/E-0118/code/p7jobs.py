"""E-0118 p7 production jobs (fact 3): per length (64K, 128K) A0 (no cap) + PK / S-9 / S20 / S30 / ALL16 at the two caps of results/p7/rules.md
(64K: 448 / 512 MB; 128K: 832 / 1024 MB), 50 items (index 0-49) x the given tasks. One job = one engine (arm, cap, length); S20 / S30 split into
two task halves (s32 shadow rows = 3 x requests + 64). All on B200 (Slurm B200-ZT), util 0.75, max-seqs 24, E113_CHECK=1 on capped arms.
  python3 p7jobs.py <task,task,...>  -> lines 'rid<TAB>time<TAB>cmd' (128K first)"""
import sys
tasks = sys.argv[1].split(',')
CAPS = {'128k': (832, 1024), '64k': (448, 512)}
TL = {'128k': '05:00:00', '64k': '02:30:00'}
R = 'python -u code/run118p7.py --out p7 --util 0.75 --max-seqs 24'
ARG = {'PK': '--arm PK', 'S9': '--arm SPK', 'ALL16': '--arm SPK --sched-arm ALL16 --s32 plans/plan_ALL16.pt',
       'S20': '--arm SPK --sched-arm S20 --s32 plans/plan_S20.pt', 'S30': '--arm SPK --sched-arm S30 --s32 plans/plan_S30.pt'}
for L, Ms in CAPS.items():
    cells = ','.join(f'{t}@{L}' for t in tasks); Ln = L[:-1]
    print(f'E-0118-p7-A0-L{Ln}\t{TL[L]}\t{R} --arm A0 --cells {cells} --tag L{Ln}')
    for M in Ms:
        for a in ('PK', 'S9', 'S20', 'S30', 'ALL16'):
            groups = [tasks] if a not in ('S20', 'S30') else [tasks[:(len(tasks) + 1) // 2], tasks[(len(tasks) + 1) // 2:]]
            for gi, g in enumerate(groups):
                h = '' if len(groups) == 1 else 'ab'[gi]
                pre = f'E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS={3 * 50 * len(g) + 64} ' if a in ('S20', 'S30', 'ALL16') else ''
                c = ','.join(f'{t}@{L}' for t in g)
                print(f'E-0118-p7-{a}-m{M}L{Ln}{h}\t{TL[L]}\tE113_CHECK=1 {pre}{R} {ARG[a]} --mb {M} --cells {c} --tag m{M}L{Ln}{h}')
