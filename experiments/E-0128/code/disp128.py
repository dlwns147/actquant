"""E-0128 p1 helper (login node, started with `bg`): keeps eval128 workers on every free gs15 GPU and keeps the search driver alive.
Every 60 s: nvidia-smi on gs15; GPU g (not 3, 6, 7) with < 1 GB used for 3 consecutive polls and no worker of ours -> x128.sh job w128-g<g>-<n>
(eval128 worker on <run>/inbox, cells -> <run>/cells; protocol from <run>/protocol.json {"sub": "sub40.json" or ""}). The search driver (code/search128.py in aqrl_main,
no GPU) is started once and restarted if it exits before <run>/inbox/STOP exists (it resumes from points.jsonl). Launch lines -> experiments/E-0128/jobs.jsonl.
Ends when STOP exists and no worker is running. GPU-h = sum of end lines in gs15 jobs_gs15.jsonl (the driver enforces the 64 GPU-h cap)."""
import json, subprocess, sys, time, os
SSH = ['ssh', '-n', '-F', '/login2-data/leesangjun/.ssh/origin.conf', 'gs02-gs15']
R = '/SSD/actquant_rloop/E-0128'; RUN = f'{R}/run'; JF = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/jobs.jsonl'
FAILS = set(); SKIP = {3, 6, 7}; free_cnt = {}; nwork = 0; DRV = None
DRV_ARGS = sys.argv[1:] or ['--n', '12', '--doe-sobol', '30']
def sh(cmd, t=60):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=t)
def jl(d):
    with open(JF, 'a') as fh: fh.write(json.dumps(d) + '\n')
def gpus():
    r = sh('nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits')
    return {int(a.split(',')[0]): int(a.split(',')[1]) for a in r.stdout.strip().splitlines()}
def workers_running():
    r = sh(f"cat {R}/jobs_gs15.jsonl 2>/dev/null"); st, en = {}, set()
    for ln in r.stdout.splitlines():
        try: d = json.loads(ln)
        except ValueError: continue
        if not d.get('run_id', '').startswith('w128'): continue
        if d['event'] == 'started': st[d['run_id']] = d['gpu']
        else:
            en.add(d['run_id'])
            if d.get('rc') != 0 and d['end'] - d['start'] < 1800: FAILS.add(d['run_id'])
    return {g for k, g in st.items() if k not in en}, sum(1 for k in st)
def driver_alive():
    return sh(f'docker exec aqrl_main bash -c "[ -f {RUN}/driver.pid ] && kill -0 \\$(cat {RUN}/driver.pid) 2>/dev/null && echo yes"').stdout.strip() == 'yes'
def start_driver():
    cmd = f"cd {R} && mkdir -p run && nohup bash -c 'echo \\$\\$ > run/driver.pid; exec python3 code/search128.py --root run --jobs {R}/jobs_gs15.jsonl --calib results/calib128.npz --res code/reservation.json {' '.join(DRV_ARGS)} >> run/search.log 2>&1' > /dev/null 2>&1 &"
    sh(f"docker exec -d aqrl_main bash -c \"{cmd}\""); jl(dict(run_id='E-0128-p1-search', exp='E-0128', event='launch', where='gs15:aqrl_main (no GPU)', cmd='search128.py ' + ' '.join(DRV_ARGS), eta='64 GPU-h cap or HV stop'))
sh(f'mkdir -p {RUN}/inbox {RUN}/cells')
PRE = [('tm-full', 'bash code/tm128.sh full'), ('tm-sub', 'bash code/tm128.sh sub'), ('ka', 'bash code/ka128.sh')]; pre_done = set()
def pre_started():
    r = sh(f"cat {R}/jobs_gs15.jsonl 2>/dev/null"); return {d['run_id'] for d in map(json.loads, [l for l in r.stdout.splitlines() if l.startswith('{')]) if d['event'] == 'started'}
def decide():
    r = sh(f"cd {R} && [ ! -f run/protocol.json ] && ls tm/full/dev*.json tm/sub/dev*.json 2>/dev/null | wc -l").stdout.strip()
    if r == '6':
        out = sh("docker exec aqrl_main bash -c 'cd /SSD/actquant_rloop/E-0128 && source code/env128g.sh && python3 code/decide128.py'").stdout
        print('decision', out.replace('\n', ' '), flush=True)
while True:
    try:
        stop = sh(f'[ -f {RUN}/inbox/STOP ] && echo yes').stdout.strip() == 'yes'
        mine, nstarted = workers_running()
        if not stop and not driver_alive(): start_driver(); time.sleep(5)
        decide(); g = gpus(); sub = ''
        try: sub = json.loads(sh(f'cat {RUN}/protocol.json 2>/dev/null').stdout or '{}').get('sub', '')
        except ValueError: pass
        for i, used in sorted(g.items()):
            if i in SKIP or i in mine: free_cnt[i] = 0; continue
            free_cnt[i] = free_cnt.get(i, 0) + 1 if used < 1024 else 0
            if free_cnt[i] >= 3 and not stop and len(FAILS) < 3 and not os.path.exists(f'{os.path.dirname(os.path.abspath(__file__))}/BLOCK128'):
                ps = pre_started(); nxt = [(n, c) for n, c in PRE if f'w128-{n}' not in ps]
                if nxt:
                    n, c = nxt[0]; rid = f'w128-{n}'; r = subprocess.run(['bash', '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/code/x128.sh', 'job', rid, str(i), c], capture_output=True, text=True)
                    print(time.strftime('%m-%d %H:%M:%S'), rid, r.stdout.strip(), flush=True)
                    if 'started' in r.stdout: jl(dict(run_id=rid, exp='E-0128', event='launch', where=f'gs15 GPU {i}', cmd=c, eta='~40-60 min')); free_cnt[i] = 0
                    continue
            if free_cnt[i] >= 3 and not stop and sh(f'[ -f {RUN}/protocol.json ] && echo y').stdout.strip() == 'y' and len(FAILS) < 3 and not os.path.exists(f'{os.path.dirname(os.path.abspath(__file__))}/BLOCK128'):
                nwork += 1; rid = f'w128-g{i}-{nwork}'
                cmd = f'python -u code/eval128.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --inbox run/inbox --out run/cells --idle-exit 900 --util 0.75 --tag g{i}' + (f' --sub {sub}' if sub else '')
                r = subprocess.run(['bash', '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/code/x128.sh', 'job', rid, str(i), cmd], capture_output=True, text=True)
                print(time.strftime('%m-%d %H:%M:%S'), rid, r.stdout.strip(), r.stderr.strip()[:200], flush=True)
                if 'started' in r.stdout: jl(dict(run_id=rid, exp='E-0128', event='launch', where=f'gs15 GPU {i}', cmd='eval128 worker (inbox run/inbox)', eta='until the search ends (idle exit 15 min)')); free_cnt[i] = 0
        print(time.strftime('%m-%d %H:%M:%S'), 'gpus', {k: v for k, v in g.items()}, 'workers', sorted(mine), 'failed-workers', sorted(FAILS), 'stop', stop, flush=True)
        if stop and not mine: print('all done', flush=True); break
    except Exception as e: print('poll error', repr(e)[:200], flush=True)
    time.sleep(60)
