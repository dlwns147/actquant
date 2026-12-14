"""E-0118 p4 production chains (fact 2): 5 arms x {8K: 128, 384; 16K: 160, 256; 32K: 256, 384} MB, all 50 instances x 4 RULER-hard tasks.
PK / S-9 / ALL16 jobs combine the lengths that share a cap (one engine per arm x cap); S20 / S30 run one length per job (<= 200 requests ->
<= 600 fp32 shadow rows, E118_S32_ROWS=640). E113_CHECK=1 everywhere (compaction checks + slot consistency). util 0.8, max-seqs 32.
Prints 'gpu<TAB>cmd' lines; static list scheduling on estimated minutes."""
CAPS = {'8k': (128, 384), '16k': (160, 256), '32k': (256, 384)}
T = ['ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2']
EST = {'8k': 1.5, '16k': 3.0, '32k': 6.0}
R = 'E113_CHECK=1 python -u code/run118L.py --out p4'
S32 = 'E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=640'
ARG = {'PK': '--arm PK', 'S-9': '--arm SPK', 'ALL16': '--arm SPK --sched-arm ALL16 --s32 plans/plan_ALL16.pt',
       'S20': '--arm SPK --sched-arm S20 --s32 plans/plan_S20.pt', 'S30': '--arm SPK --sched-arm S30 --s32 plans/plan_S30.pt'}
jobs = []
for a in ('PK', 'S-9', 'ALL16', 'S20', 'S30'):
    byM = {}
    for L, Ms in CAPS.items():
        for M in Ms: byM.setdefault(M, []).append(L)
    for M, Ls in sorted(byM.items()):
        groups = [Ls] if a in ('PK', 'S-9', 'ALL16') else [[L] for L in Ls]
        for g in groups:
            cells = ','.join(f'{t}@{L}' for L in g for t in T); tag = f"m{M}L{'-'.join(x[:-1] for x in g)}"
            pre = f'{S32} ' if a in ('S20', 'S30') else ''
            est = 1.5 + sum(EST[L] for L in g) * (1.3 if a in ('S20', 'S30') else 1.0)
            jobs.append((est, f'{pre}{R} {ARG[a]} --mb {M} --cells {cells} --tag {tag}'))
GPUS = [0, 1, 2, 4, 5, 7]; t = {g: 0.0 for g in GPUS}; ch = {g: [] for g in GPUS}
for est, c in sorted(jobs, key=lambda j: -j[0]):
    g = min(GPUS, key=lambda x: (t[x], x)); t[g] += est; ch[g].append(c)
if __name__ == '__main__':
    import sys
    for g in GPUS:
        print(f'{g}\t' + '; '.join(ch[g])); print(f'# gpu {g} est {t[g]:.0f} min, {len(ch[g])} jobs', file=sys.stderr)
