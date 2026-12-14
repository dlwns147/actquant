"""E-0124 p1 dispatcher (login node, started with `bg`). Polls gs15 every 60 s, one line per poll. Phase 1 = queue_jsd.json (JSD cells); when all its jobs ended it runs
--then (a login-node command that writes the phase-2 queue, here ana124 picks), then phase 2 = queue_acc.json; then exits ("all done").
Rules: only GPUs with < 1 GB used; never GPU 3, 6 (other users) or 7 (E-0122's); a GPU this helper did not use needs 3 consecutive free polls (another experiment's worker may be between cells),
a GPU this helper used is reused at once; one job per GPU; budget guard: finished GPU-h + running elapsed + est of the next job <= BUDGET (jobs of this helper only).
A failed job (rc != 0) is not retried. Launch / end lines go to experiments/E-0124/jobs.jsonl.
usage: python3 disp124.py <queue1.json> [--then "<cmd>" --queue2 <queue2.json>] [--budget 20] [--dry]"""
import json, subprocess, sys, time, os, re, shutil
E = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0124'; SSH = ['ssh', '-F', '/login2-data/leesangjun/.ssh/origin.conf', 'gs02-gs15']
A = sys.argv[1:]; DRY = '--dry' in A
def opt(k, d=None): return A[A.index(k) + 1] if k in A else d
Q1 = A[0]; THEN = opt('--then'); Q2 = opt('--queue2'); BUDGET = float(opt('--budget', 20)); BLOCK = {3, 6, 7}
def sh(cmd, t=60): return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=t).stdout
DS = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0124'; PROJ = '/login2-data/leesangjun/SJ/actquant/rloop'  # Slurm RTXPro6000 lane (p1b): workers claim with mkdir DS/claims/<id>, same as this dispatcher
def claim(rid, who):
    try: os.mkdir(f'{DS}/claims/{rid}')
    except FileExistsError: return False
    open(f'{DS}/claims/{rid}/who', 'w').write(who + '\n'); return True
def slurm_events(st, en):
    if not os.path.exists(f'{DS}/jobs_slurm.jsonl'): return
    for l in open(f'{DS}/jobs_slurm.jsonl'):
        try: d = json.loads(l)
        except Exception: continue
        d['gpu'] = 'slurm'
        if d.get('event') == 'started': st[d['run_id']] = d
        if d.get('event') == 'end': en[d['run_id']] = d
def sync_to_gs15(q):
    # bring a Slurm job's outputs to gs15 (ana124 reads gs15): cells/<out>.*, logs/<id>.log, acc/ for accuracy jobs
    m = re.search(r'--out (\S+?)(\.pt)?(\s|$)', q['cmd']); files = [f"logs/{q['id']}.log"]
    if q.get('kind') == 'acc': files.append('acc')
    elif m: files += [f for f in (f'{m.group(1)}.pt', f'{m.group(1)}.json', f'{m.group(1)}.npz') if os.path.exists(f'{DS}/{f}')]
    r = subprocess.run(f"tar cf - -C {DS} {' '.join(files)} | " + ' '.join(SSH) + " 'tar xf - -C /SSD/actquant_rloop/E-0124'", shell=True, capture_output=True, text=True)
    return r.returncode == 0
def squeue_pool():
    o = subprocess.run(['squeue', '-h', '-p', 'RTXPro6000', '-o', '%i %j %T'], capture_output=True, text=True).stdout.splitlines()
    tot = [l.split() for l in o if l.split()[1].startswith('aqrl_')]; mine = [t for t in tot if t[1].startswith('aqrl_E-0124_w')]
    return len(tot), len(mine)
def submit_worker():
    now = int(time.time()); rid = f'slworker-{now}'
    cmd = 'python -u code/slworker124.py $(( $(date +%s) + 8700 ))'
    r = subprocess.run(['sbatch', '--parsable', '-p', 'RTXPro6000', '-q', 'normal', '-t', '2:30:00', '-J', f'aqrl_E-0124_w{now % 100000}', f'--export=ALL,E=E-0124,RID={rid},ENVF=env124v.sh,CMD64=' + __import__('base64').b64encode(cmd.encode()).decode(), f'{PROJ}/tools/slurm/vllm_job.sbatch'], capture_output=True, text=True, cwd=PROJ, env={k: v for k, v in os.environ.items() if k != 'TMPDIR'})
    if r.returncode == 0: jl(dict(run_id=rid, exp='E-0124', event='submitted', kind='slurm-worker', job_id=r.stdout.strip(), pool='RTXPro6000'))
    return r.stdout.strip() or r.stderr[-200:]
def events():
    st, en = {}, {}
    for l in sh('cat /SSD/actquant_rloop/E-0124/jobs_gs15.jsonl 2>/dev/null').splitlines():
        try: d = json.loads(l)
        except Exception: continue
        if d.get('event') == 'started': st[d['run_id']] = d
        if d.get('event') == 'end': en[d['run_id']] = d
    slurm_events(st, en)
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
        if e['gpu'] == 'slurm':
            qq = next((x for x in queue if x['id'] == r), None)
            if qq and not DRY and not sync_to_gs15(qq): continue
        logged_end.add(r); mine.add(e['gpu'])
        if not DRY: jl(dict(run_id=r, event='end', status='done' if e['rc'] == 0 else 'failed', rc=e['rc'], gpu=e['gpu'], ran_on=('slurm RTXPro6000 job ' + str(e.get('slurm'))) if e['gpu'] == 'slurm' else 'gs15 RTX PRO 6000', start=e['start'], end=e['end'], gpu_h=round((e['end'] - e['start']) / 3600, 3)))
    for r, s in st.items():
        mine.add(s['gpu'])
        if not DRY and s['gpu'] != 'slurm': claim(r, 'gs15')
    run = {r: s for r, s in st.items() if r not in en}; busy = {s['gpu'] for s in run.values()}
    used = sum((e['end'] - e['start']) / 3600 for e in en.values()) + sum((now - s['t']) / 3600 for s in run.values())
    todo = [q for q in queue if q['id'] not in st and not os.path.exists(f"{DS}/claims/{q['id']}")]
    for i in g: streak[i] = streak.get(i, 0) + 1 if g[i] < 1024 else 0
    launched = []
    for i in sorted(g):
        if i in BLOCK or i in busy or not todo or g[i] >= 1024 or len(run) + len(launched) >= 1: continue  # PI 12-15 03:5x (user): at most 1 GPU, only free ones
        if not (streak[i] >= 3 or (i in mine and streak[i] >= 1)): continue
        q = todo[0]
        if used + q['est_h'] * (len(run) + len(launched) + 1) > BUDGET: continue
        if q.get('needs') and not exists(q['needs']): continue
        if not DRY and not claim(q['id'], f'gs15 gpu {i}'): todo.pop(0); continue
        if DRY: launched.append((q['id'], i)); todo.pop(0); continue
        rc = subprocess.run(['bash', f'{E}/code/x124.sh', 'job', q['id'], str(i), q['cmd']], capture_output=True, text=True)
        if rc.returncode == 0:
            jl(dict(run_id=q['id'], exp='E-0124', event='launch', status='running', host='gs15', gpus=[i], gpu_type='RTX PRO 6000', t=int(now), kind=q.get('kind'), est_h=q['est_h']))
            launched.append((q['id'], i)); todo.pop(0); busy.add(i)
    wsub = ''
    if not DRY:
        os.makedirs(f'{DS}/queues', exist_ok=True); qn = 'queue_jsd.json' if phase == 1 else 'queue_acc.json'
        shutil.copyfile(Q1 if phase == 1 else Q2, f'{DS}/queues/{qn}')
        left = [q for q in todo if q['id'] not in [x[0] for x in launched]]
        if left:
            try:
                tot, nm = squeue_pool()
                pass  # p2: no Slurm lane
            except Exception as ex: wsub = f'squeue/sbatch error {ex!r}'[:120]
    nd = sum(1 for q in queue if q['id'] in en)
    print(f"{time.strftime('%m-%d %T')} phase {phase} used {used:.2f} GPU-h running {sorted((r, s['gpu']) for r, s in run.items())} launched {launched} done {nd}/{len(queue)} todo {len(todo) - len(launched) if DRY else len(todo)} gpus-free {[i for i in g if g[i] < 1024]} slurm-worker {wsub!r}", flush=True)
    if all(q['id'] in en for q in queue) and not DRY:
        if phase == 1 and THEN:
            print('phase 1 done; running --then', THEN, flush=True); r = subprocess.run(THEN, shell=True, capture_output=True, text=True); print(r.stdout[-800:], r.stderr[-800:], flush=True)
            if not os.path.exists(Q2): print('no phase-2 queue; exit', flush=True); break
            queue = json.load(open(Q2)); phase = 2; logged_end |= set(); continue
        print('all done', flush=True); break
    if DRY: break
    time.sleep(60)
