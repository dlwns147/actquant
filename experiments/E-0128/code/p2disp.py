"""E-0128 p2 helper (login node, via bg): waits for a gs15 GPU (not 3, 6, 7) with < 1 GB used for 2 consecutive polls, then starts ONE job there with x128.sh (which re-checks the GPU).
usage: p2disp.py <run_id> <command string>   (cwd of the command = gs15 /SSD/actquant_rloop/E-0128). Exits after the job started (the job writes its own end line to gs15 jobs_gs15.jsonl)."""
import subprocess, sys, time, json
SSH = ['ssh', '-n', '-F', '/login2-data/leesangjun/.ssh/origin.conf', 'gs02-gs15']; rid, cmd = sys.argv[1], sys.argv[2]; cnt = {}
JF = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/jobs.jsonl'
while True:
    r = subprocess.run(SSH + ['nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
    g = {int(l.split(',')[0]): int(l.split(',')[1]) for l in r.stdout.strip().splitlines()}
    print(time.strftime('%m-%d %H:%M:%S'), g, flush=True)
    for i, u in g.items():
        if i in (3, 6, 7): continue
        cnt[i] = cnt.get(i, 0) + 1 if u < 1024 else 0
        if cnt[i] >= 2:
            o = subprocess.run(['bash', '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/code/x128.sh', 'job', rid, str(i), cmd], capture_output=True, text=True)
            print(o.stdout.strip(), o.stderr.strip()[:200], flush=True)
            if 'started' in o.stdout:
                open(JF, 'a').write(json.dumps(dict(run_id=rid, exp='E-0128', event='launch', where=f'gs15 GPU {i}', cmd=cmd[:200], eta='~15 min')) + '\n'); sys.exit(0)
            cnt[i] = 0
    time.sleep(60)
