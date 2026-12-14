"""E-0118 p5 dispatcher: dynamic job queue over the free gs15 GPUs (GPU 3 / 6 never; a GPU is free when < 1 GiB used and none of our jobs runs on it).
Order: caps 112, 144 first (all 8 arms x k 0,1,2), then 192, then PK/S15/S25/S40/S50 extras at 128 / 160 (S25, S40, S15, S50). Stops launching when
GPU-h of ended jobs + estimate of running jobs + the next job's estimate would pass LIMIT (19.5). Restart-safe: jobs with a 'done' end line in gs15 jobs.jsonl are skipped.
Prints one line per poll.  usage: python3 p5disp.py [LIMIT_GPU_H]"""
import json, subprocess, sys, time
X = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118'
SSH = ['ssh', '-n', '-F', '/login2-data/leesangjun/.ssh/origin.conf', 'gs02-gs15']
GPUS = [0, 1, 2, 4, 5, 7]; LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 19.5
EST = dict(PK=0.11, SPK=0.22, S15=0.22, S20=0.26, S25=0.27, S30=0.29, S40=0.31, S50=0.32)
R = 'python -u code/run118.py --items items/pilot118.json --out pilot5 --max-seqs 96'
FIX = 'E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=369'
UTIL = dict(S15=0.85, S20=0.85, S25=0.85, S30=0.85, S40=0.82, S50=0.78)
def cmd(a, M, k):
    if a == 'PK': return f'{R} --util 0.9 --arm PK --mb {M} --k {k} --tag m{M}k{k}'
    if a == 'SPK': return f'{R} --util 0.9 --arm SPK --mb {M} --k {k} --tag m{M}k{k}'
    pre = '' if a == 'S15' else FIX + ' '
    return f'{pre}{R} --util {UTIL[a]} --arm SPK --sched-arm {a} --s32 plans/plan_{a}.pt --mb {M} --k {k} --tag {a}m{M}k{k}'
ARMS = ['S50', 'S40', 'S30', 'S25', 'S20', 'S15', 'SPK', 'PK']          # long first inside a (cap, k)
Q = []
for M in (112, 144):
    for k in (0, 1, 2):
        for a in ARMS: Q.append((a, M, k))
# p5 re-order at 12-14 11:0x (budget: 112 / 144 take ~24.4 GPU-h-equivalent of the 20): extras S25 / S40 at 128, 160 first, then 192 for PK, S-9, S30, S20 (cells only whole), then the rest
for a in ('S25', 'S40'):
    for M in (160, 128):
        for k in (0, 1, 2): Q.append((a, M, k))
for a in ('PK', 'SPK', 'S30', 'S20'):
    for k in (0, 1, 2): Q.append((a, 192, k))

def ssh(c): return subprocess.run(SSH + [c], capture_output=True, text=True, timeout=120).stdout
def state():
    mem = {}
    for l in ssh('nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits').split('\n'):
        if l.strip(): i, m = l.split(','); mem[int(i)] = int(m)
    ev = [json.loads(l) for l in ssh("grep 'E-0118-p5-' /SSD/actquant_rloop/E-0118/jobs.jsonl").split('\n') if l.strip().startswith('{')]
    return mem, ev
launched = {}                                           # run_id -> (gpu, t0)
while True:
    try: mem, ev = state()
    except Exception as e: print('poll error', e, flush=True); time.sleep(60); continue
    ends = {e['run_id']: e for e in ev if e['event'] == 'end'}; subs = {e['run_id']: e for e in ev if e['event'] == 'submitted'}
    done = {r for r, e in ends.items() if e['status'] == 'done'}; failed = {r for r, e in ends.items() if e['status'] != 'done'}
    used = sum((e['end'] - e['start']) / 3600 for e in ends.values())
    running = {r: s['gpu'] for r, s in subs.items() if r not in ends}
    busy = set(running.values())
    est_run = sum(EST.get(r.split('-')[2], 0.3) for r in running)
    todo = [(a, M, k) for a, M, k in Q if f'E-0118-p5-{a}-m{M}k{k}' not in done and f'E-0118-p5-{a}-m{M}k{k}' not in subs]
    free = [g for g in GPUS if mem.get(g, 9e9) < 1024 and g not in busy and (time.time() - max([t0 for (gg, t0) in launched.values() if gg == g] or [0])) > 90]
    for g in free:
        if not todo: break
        a, M, k = todo[0]
        if used + est_run + EST[a] > LIMIT: print(f'[p5disp] budget stop: used {used:.2f} + running {est_run:.2f} + {EST[a]}', flush=True); todo = []; break
        rid = f'E-0118-p5-{a}-m{M}k{k}'; r = subprocess.run(['bash', f'{X}/code/x118.sh', 'run', rid, str(g), cmd(a, M, k)], capture_output=True, text=True)
        launched[rid] = (g, time.time()); est_run += EST[a]; todo.pop(0); print(f'[p5disp] launched {rid} on GPU {g}', flush=True)
    print(f"[p5disp] {time.strftime('%FT%T')} done {len(done)} failed {sorted(failed)} running {sorted(running)} todo {len(todo)} used {used:.2f} GPU-h est_run {est_run:.2f}", flush=True)
    if not todo and not running and not [r for r in subs if r not in ends]: break
    time.sleep(60)
