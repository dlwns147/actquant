"""E-0118 p6: the JSD cells (every measured (cap, state plan) cell of p1-p3 and p5, plus 2 known-answer runs) split into chains (one Slurm job
each), balanced on the p3 tok/s of each arm; p1-p3 cells and the known-answer runs first, p5 cells after.
  python3 p6chains.py <D (output dir under /SSD/actquant_rloop/E-0118, e.g. p6/h200)> <n chains>  -> prints JSON [[cmd, ...], ...]"""
import json, sys
D, NC = sys.argv[1], int(sys.argv[2])
P123 = [(m, a) for m in (80, 96) for a in ('PK', 'SPK', 'S20', 'S30')] + [(m, a) for m in (128, 160) for a in ('PK', 'SPK', 'S20', 'S30', 'ALL16')]
KA = [(128, 'ALL32f'), (192, 'PKref')]
ARMS5 = ('PK', 'SPK', 'S15', 'S20', 'S25', 'S30', 'S40', 'S50')
P5 = [(m, a) for m in (112, 144, 192) for a in ARMS5] + [(m, a) for m in (128, 160) for a in ('S15', 'S25', 'S40', 'S50')]
TOKS = dict(PK=2681, PKref=2681, SPK=1375, S15=1137, S20=1137, S25=1038, S30=1038, S40=950, S50=950, ALL16=1431, ALL32f=921)   # p3 tok/s (S15/S25/S40/S50: nearest measured plan)
S32 = 'env E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=400 '


def cmd(m, a):
    out = f'{D}/cells/{a}_m{m}.pt'; base = f'python -u code/jsd118.py --traces p6/traces118p6.json --teacher-file {D}/teacher_A0.pt --mb {m} --out {out}'
    if a in ('PK', 'SPK', 'PKref'): c = f'{base} --arm {a}'
    elif a == 'ALL32f': c = f'{S32}{base} --arm SPK --sched-arm PK --s32 plans/plan_ALL32f.pt'
    else: c = f'{S32}{base} --arm SPK --sched-arm {a} --s32 plans/plan_{a}.pt'
    return f'[ -e {out} ] || {{ {c} > logs/p6_{a}_m{m}.log 2>&1 || echo "[p6] FAIL {a}_m{m} rc $?"; }}'


chains = [[] for _ in range(NC)]; load = [0.0] * NC
for grp in (KA + P123, P5):
    for m, a in sorted(grp, key=lambda x: -1 / TOKS[x[1]]):
        i = min(range(NC), key=lambda k: load[k]); chains[i].append(cmd(m, a)); load[i] += 1e6 / TOKS[a] + 150
print(json.dumps(dict(chains=chains, est_sec=[round(x) for x in load], cells=len(KA + P123 + P5))))
