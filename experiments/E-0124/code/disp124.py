"""E-0124 p1 dispatcher (login node, started with `bg`). Polls gs15 every 60 s, one line per poll. Phase 1 = queue_jsd.json (JSD cells); when all its jobs ended it runs
--then (a login-node command that writes the phase-2 queue, here ana124 picks), then phase 2 = queue_acc.json; then exits ("all done").
Rules: only GPUs with < 1 GB used; never GPU 3, 6 (other users) or 7 (E-0122's); a GPU this helper did not use needs 3 consecutive free polls (another experiment's worker may be between cells),
a GPU this helper used is reused at once; one job per GPU; budget guard: finished GPU-h + running elapsed + est of the next job <= BUDGET (jobs of this helper only).
A failed job (rc != 0) is not retried. Launch / end lines go to experiments/E-0124/jobs.jsonl.
usage: python3 disp124.py <queue1.json> [--then "<cmd>" --queue2 <queue2.json>] [--budget 20] [--dry]"""
import json, subprocess, sys, time, os
E = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0124'; SSH = ['ssh', '-F', '/login2-data/leesangjun/.ssh/origin.conf', 'gs02-gs15']
A = sys.argv[1:]; DRY = '--dry' in A
def opt(k, d=None): return A[A.index(k) + 1] if k in A else d
Q1 = A[0]; THEN = opt('--then'); Q2 = opt('--queue2'); BUDGET = float(opt('--budget', 20)); BLOCK = {3, 6, 7}
def sh(cmd, t=60): return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=t).stdout
def events():
    st, en = {}, {}
    for l in sh('cat /SSD/actquant_rloop/E-0124/jobs_gs15.jsonl 2>/dev/null').splitlines():
        try: d = json.loads(l)
        except Exception: continue
        if d.get('event') == 'started': st[d['run_id']] = d
        if d.get('event') == 'end': en[d['run_id']] = d
    return st, en
def gpus():
    o = sh('nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits'); r = {}
    for l in o.splitlines():
        i, m = l.split(','); r[int(i)] = int(m)
    return r
def exists(paths): return all(sh(f'test -e /SSD/actquant_rloop/E-0124/{p} && echo y').strip() == 'y' for p in paths)
def jl(d):
    with open(f'{E}/jobs.jsonl', 'a') as f: f.write(json.dumps(d) + '\n')
streak = {}; mine = set(); logged_end = set(); queue = json.load(open(Q1)); phase = 1
while True:
    st, en = events(); g = gpus(); now = time.time()
    for r, e in en.items():
        if r in logged_end or r not in st: continue
        logged_end.add(r); mine.add(e['gpu'])
        if not DRY: jl(dict(run_id=r, event='end', status='done' if e['rc'] == 0 else 'failed', rc=e['rc'], gpu=e['gpu'], start=e['start'], end=e['end'], gpu_h=round((e['end'] - e['start']) / 3600, 3)))
    for r, s in st.items(): mine.add(s['gpu'])
    run = {r: s for r, s in st.items() if r not in en}; busy = {s['gpu'] for s in run.values()}
    used = sum((e['end'] - e['start']) / 3600 for e in en.values()) + sum((now - s['t']) / 3600 for s in run.values())
    todo = [q for q in queue if q['id'] not in st]
    for i in g: streak[i] = streak.get(i, 0) + 1 if g[i] < 1024 else 0
    launched = []
    for i in sorted(g):
        if i in BLOCK or i in busy or not todo or g[i] >= 1024: continue
        if not (streak[i] >= 3 or (i in mine and streak[i] >= 1)): continue
        q = todo[0]
        if used + q['est_h'] * (len(run) + len(launched) + 1) > BUDGET: continue
        if q.get('needs') and not exists(q['needs']): continue
        if DRY: launched.append((q['id'], i)); todo.pop(0); continue
        rc = subprocess.run(['bash', f'{E}/code/x124.sh', 'job', q['id'], str(i), q['cmd']], capture_output=True, text=True)
        if rc.returncode == 0:
            jl(dict(run_id=q['id'], exp='E-0124', event='launch', status='running', host='gs15', gpus=[i], gpu_type='RTX PRO 6000', t=int(now), kind=q.get('kind'), est_h=q['est_h']))
            launched.append((q['id'], i)); todo.pop(0); busy.add(i)
    nd = sum(1 for q in queue if q['id'] in en)
    print(f"{time.strftime('%m-%d %T')} phase {phase} used {used:.2f} GPU-h running {sorted((r, s['gpu']) for r, s in run.items())} launched {launched} done {nd}/{len(queue)} todo {len(todo) - len(launched) if DRY else len(todo)} gpus-free {[i for i in g if g[i] < 1024]}", flush=True)
    if all(q['id'] in en for q in queue) and not DRY:
        if phase == 1 and THEN:
            print('phase 1 done; running --then', THEN, flush=True); r = subprocess.run(THEN, shell=True, capture_output=True, text=True); print(r.stdout[-800:], r.stderr[-800:], flush=True)
            if not os.path.exists(Q2): print('no phase-2 queue; exit', flush=True); break
            queue = json.load(open(Q2)); phase = 2; logged_end |= set(); continue
        print('all done', flush=True); break
    if DRY: break
    time.sleep(60)
