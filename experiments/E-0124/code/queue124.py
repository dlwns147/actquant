"""E-0124 p1 step 2-3: build the JSD job queue (queue_jsd.json) from plans_j/joint124.json: known-answer cells first, corners, then the distinct joint plans.
cwd = gs15 /SSD/actquant_rloop/E-0124 (or any dir with results/joint124.json). Each item: id, est_h, cmd (run inside aqrl_main by job124.sh)."""
import json, sys
J = json.load(open(sys.argv[1]))['plans']; out = sys.argv[2]
ENV = 'E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=400'
BASE = 'python -u code/jsd124.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --util 0.75'
def cmd(tag, kv, mb, state='fp32', kvplan=None, s32=None, sbytes=None):
    c = f'{BASE} --kv {kv} --mb {mb} --state {state}'
    if kvplan: c += f' --kvplan {kvplan}'
    if s32: c += f' --s32 {s32}'
    if sbytes: c += f' --state-bytes {sbytes}'
    c += f' --out cells/{tag}.pt'
    return (ENV + ' ' if s32 else '') + c
Q = []
Q.append(dict(id='j-A0stud', est_h=0.12, kind='kat', cmd=f'{BASE} --kv A0 --state fp32 --out cells/A0stud.pt'))     # A0 as student: JSD must be 0
for M in (128, 96, 160):
    for kv, st in (('PK', 'S20'), ('K3', 'fp32'), ('PK', 'fp32'), ('PK', 'S30')):
        tag = f'{kv}-{st}_m{M}'
        Q.append(dict(id=f'j-{tag}', est_h=0.3 if st != 'fp32' else 0.2, kind='corner', cmd=cmd(tag, kv, M, st, s32=f'plans/plan_{st}.pt' if st != 'fp32' else None)))
for key, r in J.items():
    if not r.get('M') or r.get('sig_dup_of'): continue
    M = r['M']; tag = key
    if r['state_kind'] == 'fp32': c = cmd(tag, 'MIX', M, 'fp32', kvplan=f'plans_j/{r["kv_plan"]}')
    else: c = cmd(tag, 'MIX', M, 'J' + key.replace('_', ''), kvplan=f'plans_j/{r["kv_plan"]}', s32=f'plans_j/{r["state_plan"]}', sbytes=r['state_plan_bytes'])
    Q.append(dict(id=f'j-{tag}', est_h=0.3, kind='joint', cmd=c))
json.dump(Q, open(out, 'w'), indent=1); print(len(Q), 'jobs'); [print(q['id'], q['cmd'][-170:]) for q in Q[:6]]
