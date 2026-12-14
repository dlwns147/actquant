"""E-0118 p6b dispatcher (gs15, RTX PRO 6000 GPUs 0 / 5 / 7; 3 and 6 never; 1 / 2 / 4 are E-0121's): the A0 teacher first, then the JSD cells
(jsd118.py, output /SSD/actquant_rloop/E-0118/p6/gs15/cells/<arm>_m<M>.pt), one cell per free GPU (free = < 1 GiB used, no process, none of our
jobs on it). Cells start only after the teacher file exists.
Order: the 2 known-answer runs + the p1-p3 cells, then the p5 cells that have all 360 accuracy rows, then the 9 cells without complete accuracy
rows (128 / 160 S15, S50; 192 S15, S20, S25, S40, S50) last; longest first inside a group.
Budget: stops launching when GPU-h of ended E-0118-p6b-* jobs + estimate of the running ones + the next estimate would pass LIMIT (default 14).
Estimates: 993,276 tokens / p3 tok/s + 150 s, scaled by (actual / estimate) of the ended cells once there are any.
Restart-safe: run ids with a 'done' end line in gs15 jobs.jsonl are skipped; failed ones are not retried (listed in the poll line).
One line per 60 s poll.   usage: python3 p6disp.py [LIMIT_GPU_H]"""
import json, subprocess, sys, time
X = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118'
SSH = ['ssh', '-n', '-F', '/login2-data/leesangjun/.ssh/origin.conf', 'gs02-gs15']
GPUS = [5, 7, 0]; LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 14.0
D = 'p6/gs15'; NTOK = 993276
TOKS = dict(A0=2681, PK=2681, PKref=2681, SPK=1375, S15=1137, S20=1137, S25=1038, S30=1038, S40=950, S50=950, ALL16=1431, ALL32f=921)
S32 = 'E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=400 '
PRE = 'export E67=/SSD/actquant_rloop/E-0118/p6/e67; '
P123 = [(m, a) for m in (80, 96) for a in ('PK', 'SPK', 'S20', 'S30')] + [(m, a) for m in (128, 160) for a in ('PK', 'SPK', 'S20', 'S30', 'ALL16')]
KA = [(128, 'ALL32f'), (192, 'PKref')]
ARMS5 = ('PK', 'SPK', 'S15', 'S20', 'S25', 'S30', 'S40', 'S50')
P5 = [(m, a) for m in (112, 144, 192) for a in ARMS5] + [(m, a) for m in (128, 160) for a in ('S15', 'S25', 'S40', 'S50')]
NOACC = {(128, 'S15'), (128, 'S50'), (160, 'S15'), (160, 'S50'), (192, 'S15'), (192, 'S20'), (192, 'S25'), (192, 'S40'), (192, 'S50')}


def est_h(a): return (NTOK / TOKS[a] + 150) / 3600


def cmd(m, a):
    base = f'python -u code/jsd118.py --traces p6/traces118p6.json --teacher-file {D}/teacher_A0.pt --mb {m} --out {D}/cells/{a}_m{m}.pt'
    if a in ('PK', 'SPK', 'PKref'): return f'{PRE}{base} --arm {a}'
    if a == 'ALL32f': return f'{PRE}{S32}{base} --arm SPK --sched-arm PK --s32 plans/plan_ALL32f.pt'
    return f'{PRE}{S32}{base} --arm SPK --sched-arm {a} --s32 plans/plan_{a}.pt'


Q = [('E-0118-p6b-teacher', 'A0', f'{PRE}python -u code/jsd118.py --arm A0 --traces p6/traces118p6.json --teacher --out {D}/teacher_A0.pt')]
for grp in (KA + P123, [c for c in P5 if c not in NOACC], [c for c in P5 if c in NOACC]):
    for m, a in sorted(grp, key=lambda x: -est_h(x[1])): Q.append((f'E-0118-p6b-{a}-m{m}', a, cmd(m, a)))
ARM = {r: a for r, a, _ in Q}


def ssh(c): return subprocess.run(SSH + [c], capture_output=True, text=True, timeout=120).stdout
def state():
    mem, proc = {}, set()
    for l in ssh('nvidia-smi --query-gpu=index,memory.used,uuid --format=csv,noheader,nounits').split('\n'):
        if l.strip(): i, m, u = [x.strip() for x in l.split(',')]; mem[int(i)] = (int(m), u)
    uu = set(x.strip() for x in ssh('nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader').split('\n') if x.strip())
    ev = [json.loads(l) for l in ssh(f"grep 'E-0118-p6b-' /SSD/actquant_rloop/E-0118/jobs.jsonl").split('\n') if l.strip().startswith('{')]
    teacher = ssh(f'ls /SSD/actquant_rloop/E-0118/{D}/teacher_A0.pt 2>/dev/null').strip() != ''
    return {g: m for g, (m, u) in mem.items() if u not in uu}, ev, teacher


launched = {}; stopped = []
while True:
    try: free_mem, ev, teacher = state()
    except Exception as e: print('[p6disp] poll error', e, flush=True); time.sleep(60); continue
    ends = {e['run_id']: e for e in ev if e['event'] == 'end'}; subs = {e['run_id']: e for e in ev if e['event'] == 'submitted'}
    done = {r for r, e in ends.items() if e['status'] == 'done'}; failed = sorted(r for r, e in ends.items() if e['status'] != 'done')
    used = sum((e['end'] - e['start']) / 3600 for e in ends.values())
    cal = [((e['end'] - e['start']) / 3600, est_h(ARM[r])) for r, e in ends.items() if r in ARM and r != 'E-0118-p6b-teacher' and e['status'] == 'done']
    ratio = sum(x for x, _ in cal) / sum(y for _, y in cal) if cal else 1.0
    running = {r: s['gpu'] for r, s in subs.items() if r not in ends}; busy = set(running.values())
    est_run = sum(est_h(ARM.get(r, 'S30')) * ratio for r in running)
    todo = [] if stopped else [(r, a, c) for r, a, c in Q if r not in done and r not in subs]
    teacher_failed = 'E-0118-p6b-teacher' in ends and ends['E-0118-p6b-teacher']['status'] != 'done'
    if teacher_failed: print('[p6disp] teacher failed -> stop', flush=True); break
    free = [g for g in GPUS if g in free_mem and free_mem[g] < 1024 and g not in busy and time.time() - max([t for gg, t in launched.values() if gg == g] or [0]) > 90]
    for g in free:
        if not todo: break
        r, a, c = todo[0]
        if r != 'E-0118-p6b-teacher' and not teacher: break
        if used + est_run + est_h(a) * ratio > LIMIT: print(f'[p6disp] budget stop: used {used:.2f} + running {est_run:.2f} + next {est_h(a) * ratio:.2f} > {LIMIT}; not run: {[x[0] for x in todo]}', flush=True); stopped = [x[0] for x in todo]; todo = []; break
        subprocess.run(['bash', f'{X}/code/x118.sh', 'run', r, str(g), c], capture_output=True, text=True)
        launched[r] = (g, time.time()); est_run += est_h(a) * ratio; todo.pop(0); print(f'[p6disp] launched {r} on GPU {g}', flush=True)
    print(f"[p6disp] {time.strftime('%FT%T')} teacher {'yes' if teacher else 'no'} done {len(done)}/{len(Q)} failed {failed} running {sorted(running.items())} todo {len(todo)} used {used:.2f} GPU-h est_run {est_run:.2f} ratio {ratio:.2f}", flush=True)
    if not todo and not running: break
    time.sleep(60)
print('[p6disp] end; not run (budget):', stopped, flush=True)
