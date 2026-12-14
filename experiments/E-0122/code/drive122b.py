"""E-0122 p1b driver = drive122 + wait for E-0121 p1c (no run121.py on gs15) + gen4 ids + fresh GPU check before each launch (one helper, a line per 60 s poll): stages in order, restart-safe (a stage's jobs with a 'done' end line on gs15 are skipped).
 A gen   : 6 shards of gen122 (A0, 1,200 prompts of pool122), each on any free allowed GPU
 B pick  : trace122.py (60 traces 8-12K + 60 traces 12-16K) -> p1/traces122.json, p1/items_sel.json
 C smoke : smk122.sh (8 traces x 1,024 tokens; A0 as student must give JSD 0)
 D cells : teacher, then the p6 cells (cheapest arms first) until the GPU-h budget is used (disp122-style estimate)
Free GPU = < 1 GiB used, no process, none of our jobs on it, allowed set 0 1 2 4 5 7 (3 and 6 are other users').   usage: python3 drive122b.py <TOTAL_GPU_H>"""
import json, subprocess, sys, time
X = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0122'; G = '/SSD/actquant_rloop/E-0122'
SSH = ['ssh', '-n', '-F', '/login2-data/leesangjun/.ssh/origin.conf', 'gs02-gs15']; ALLOW = [2, 4]; TOTAL = float(sys.argv[1])  # PI 12-14 21:5x: GPUs 1,2,4 go to E-0121 p1d
def ssh(c): return subprocess.run(SSH + [c], capture_output=True, text=True, timeout=180).stdout
def ex(c): return ssh(f"docker exec aqrl_main bash -c 'cd {G} && {c}'")
def state():
    mem, proc = {}, set()
    for l in ssh('nvidia-smi --query-gpu=index,memory.used,uuid --format=csv,noheader,nounits').split('\n'):
        if l.strip(): i, m, u = [x.strip() for x in l.split(',')]; mem[int(i)] = (int(m), u)
    uu = set(x.strip() for x in ssh('nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader').split('\n') if x.strip())
    ev = [json.loads(l) for l in ssh(f"grep 'E-0122-p1-' {G}/jobs.jsonl").split('\n') if l.strip().startswith('{')]
    return {g: m for g, (m, u) in mem.items() if u not in uu}, ev
def n121(): 
    o = ssh("ps -eo args | grep -c '[r]un121.py'").strip().split('\n')[-1]
    return int(o) if o.isdigit() else -1
def fresh_free(g):
    m, u = [x.strip() for x in ssh(f'nvidia-smi --query-gpu=memory.used,uuid -i {g} --format=csv,noheader,nounits').strip().split(',')]
    uu = set(x.strip() for x in ssh('nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader').split('\n') if x.strip())
    return int(m) < 1024 and u not in uu
def used_h(ev): return sum((e['end'] - e['start']) / 3600 for e in ev if e['event'] == 'end' and 'start' in e)
def run_stage(name, Q, est=None, budget=None):
    """Q = [(run_id, cmd)]; returns the list not run (budget)."""
    launched = {}; ratio = 1.0
    while True:
        try: free_mem, ev = state()
        except Exception as e: print('[drive122b] poll error', e, flush=True); time.sleep(60); continue
        ends = {e['run_id']: e for e in ev if e['event'] == 'end'}; subs = {e['run_id']: e for e in ev if e['event'] == 'submitted'}
        ends = {r: e for r, e in ends.items() if 'start' in e}
        done = {r for r, e in ends.items() if e['status'] == 'done'}; failed = sorted(r for r, e in ends.items() if e['status'] != 'done' and r in dict(Q))
        run = {r: s['gpu'] for r, s in subs.items() if r not in ends}; run = {r: g for r, g in run.items() if r in dict(Q) or True}
        busy = set(run.values()); todo = [(r, c) for r, c in Q if r not in done and r not in subs and r not in launched]
        if failed: print('[drive122b] FAILED', failed, 'stage', name, flush=True)
        free = [g for g in ALLOW if g in free_mem and free_mem[g] < 1024 and g not in busy and time.time() - max([t for gg, t in launched.values() if gg == g] or [0]) > 90]
        stop = None
        for g in free:
            if not todo: break
            r, c = todo[0]
            try:
                if not fresh_free(g): print(f'[drive122b] skip GPU {g}: E-0121 running or GPU busy at launch time', flush=True); continue
            except Exception as e: print('[drive122b] precheck error', e, flush=True); continue
            if est and budget is not None:
                cal = [((e['end'] - e['start']) / 3600, est(r)) for r, e in ends.items() if r in dict(Q) and r in done and not r.endswith('teacher')]
                ratio = sum(x for x, _ in cal) / sum(y for _, y in cal) if cal else 1.0
                er = sum(est(x) * ratio for x in run if x in dict(Q))
                if used_h(ev) + er + est(r) * ratio > budget: stop = [x[0] for x in todo]; print(f'[drive122b] budget stop: used {used_h(ev):.2f} + running {er:.2f} + next {est(r) * ratio:.2f} > {budget}; not run: {stop}', flush=True); todo = []; break
            subprocess.run(['bash', f'{X}/code/x122.sh', 'run', r, str(g), c], capture_output=True, text=True)
            launched[r] = (g, time.time()); todo.pop(0); print(f'[drive122b] launched {r} on GPU {g}', flush=True)
        print(f"[drive122b] {time.strftime('%FT%T')} stage {name} done {len(done)} running {sorted(run.items())} todo {len(todo)} free {sorted(free_mem)} used {used_h(ev):.2f} GPU-h", flush=True)
        if failed and not run: print('[drive122b] stage failed -> stop', flush=True); sys.exit(3)
        if (not todo and not run) or stop is not None and not run: return stop or []
        time.sleep(60)
GEN = [(f'E-0122-p1-gen4-s{i}', f'python -u code/gen122.py --arm A0 --items items/pool122.json --ids-file items/ids_g1.json --out screen --shard {i}/6 --k 0 --seed-base 122000 --cap 16384 --max-seqs 256 --tag s{i} --res /SSD/actquant_rloop/E-0111/code/reservation.json') for i in range(6)]
while True:
    try: n = n121()
    except Exception as e: n = -1
    print(f"[drive122b] {time.strftime('%FT%T')} waiting for E-0121 p1c: run121.py processes {n}", flush=True)
    try: lt = open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121/results/probes/fin1c.log').read().strip().split('\n')[-1]
    except Exception: lt = ''
    fin = 'workers_finished 6/6' in lt or 'final done' in lt
    print(f'[drive122b] fin1c last: {lt[-60:]}  finished={fin}', flush=True)
    if fin: break  # PI 12-15 02:4x: GPUs 2,4 free; per-launch fresh GPU check guards E-0121 (on GPU 1)
    time.sleep(120)
run_stage('gen', GEN)
print(ex('mkdir -p p1 && python code/trace122.py screen items/pool122.json p1/traces122.json p1/items_sel.json'), flush=True)
if ssh(f'ls {G}/p1/traces122.json').strip() == '': print('[drive122b] not enough traces -> stop', flush=True); sys.exit(4)
SM = [('E-0122-p1-smoke', 'bash code/smk122.sh')]
run_stage('smoke', SM)
if ssh(f'ls {G}/p1/gs15/SMOKE_FAIL 2>/dev/null').strip(): print('[drive122b] smoke failed -> stop', flush=True); sys.exit(5)
NTOK = int(ex("python -c \"import json;print(sum(len(t['gen_ids']) for t in json.load(open('p1/traces122.json'))))\"").strip().split()[-1])
sys.argv = ['disp122', '0', str(NTOK)]
src = open(f'{X}/code/disp122.py').read().split('def ssh')[0]; ns = {}; exec(src, ns)
Q = [(r, c) for r, a, c in ns['Q']]; est = lambda r: ns['est_h'](ns['ARM'][r])
nr = run_stage('cells', Q, est, TOTAL)
print('[drive122b] end; not run (budget):', nr, flush=True)
