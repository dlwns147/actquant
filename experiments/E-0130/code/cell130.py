"""E-0130 = COPY of E-0121 cell121.py with state ALL16 (fp16 running state, plans/plan_ALL16.pt) added to the S20/S30 branch. Original: E-0121 p1 (4): grid cell -> run121 arguments.  cell = <kv>:<state>:<M>  with kv in PK, PK432, K3, Kmix, JNT and state in fp32, SPK, S20, S30, JNT.
Kmix width rule (decided before any accuracy row): the largest average width in {3.5, 3.0, 2.5} whose static plan holds L = 8,192 generated
tokens for the largest pilot prompt (P = 400) without compaction (sched121.fits); none -> 2.5. (At L = 16,384 no width fits except 2.5 for
S-9 at 160 MB, so a 16K rule would give 2.5 in every cell.) The width map is plans/kv_mix<avg x 10>.json (plan121 kv).
JNT = the joint knapsack's (KV map, state plan) at L = 16,384 for that cap (plans/kv_J<M>L16.json, plans/plan_J<M>L16.pt, joint121.json).
usage: python cell121.py <cell> -> prints 'TAG|ARGS|ENV'"""
import json, sys
import sched121
kv, st, M = sys.argv[1].split(':'); M = int(M)
model = json.load(open('code/reservation.json'))['model']
args = []; env = ''; tag_kv = kv; tag_st = st
if st == 'JNT' or kv == 'JNT':
    J = json.load(open('anchors/joint121_plans/joint121.json'))['plans'][f'M{M}_L16384']
    args += ['--kv', 'MIX', '--kvplan', f'anchors/joint121_plans/kv_J{M}L16.json']
    if J['state_kind'] == 'fp32': args += ['--state', 'fp32']
    else:
        args += ['--state', f'J{M}', '--s32', f'anchors/joint121_plans/plan_J{M}L16.pt', '--state-bytes', str(J['state_plan_bytes'])]
        env = 'E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520'
    tag = 'JNT-JNT'
else:
    if kv == 'Kmix':
        sarm = {'fp32': 'PK'}.get(st, st); ch = 2.5
        for avg in (3.5, 3.0, 2.5):
            n = int(round(64 * avg)); ws = [2] * 64
            for i in range(n - 128): ws[i % 64] += 1
            W = [[[ws[(l * 4 + h) * 2 + k] for k in range(2)] for h in range(4)] for l in range(8)]
            if sched121.Sched(model, 'static', sarm, M * 1e6, W=W).fits(400, 8192): ch = avg; break
        args += ['--kv', 'MIX', '--kvplan', f'plans/kv_mix{int(ch * 10)}.json']; tag_kv = 'Kmix'
    else: args += ['--kv', kv]
    args += ['--state', st]
    if st in ('S20', 'S30', 'ALL16'):
        args += ['--s32', f'plans/plan_{st}.pt']; env = 'E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520'
    tag = f'{tag_kv}-{tag_st}'
args += ['--mb', str(M)]
import os
if env and os.environ.get('S32_EXTRA'): env += ' ' + os.environ['S32_EXTRA']      # p1d: e.g. E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 (later assignments win in `env`)
print(f"{tag}|{' '.join(args)}|{env}")
