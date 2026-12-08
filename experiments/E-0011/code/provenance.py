"""E-0011 run provenance (audit fix 1). Pure file bookkeeping, no compute.

1. Copies every Slurm stdout/stderr log results/jobs/<name>.log to results/job_logs_txt/<name>.log.txt
   (the audit bundler drops files matching *.log, so the original logs never reached the auditor).
2. Reconciles results/jobs.jsonl (one row per completed `rloop job` call) with results/jobs/*.sbatch and the logs, and
   writes results/provenance.json and results/provenance.csv: per job the probe version, arm, Slurm job id, return
   code, recorded seconds and GPU-h, the in-allocation run time from the __RLOOP_T0/__RLOOP_T1 markers, and the failure
   cause read from the log (last Python exception line, Slurm CANCELLED line).
3. Lists every .sbatch without a jobs.jsonl row (an orphan submission) together with the explanation recorded in
   ORPHANS below, which was reconstructed from the executor's own session transcript (squeue/scancel output).
   `sacct` is not permitted for this user on the cluster (`/usr/bin/sacct: Permission denied`), so scheduler
   accounting is limited to the squeue observations quoted there.
"""
import csv, glob, hashlib, json, os, re, shutil, sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'results')
J, OUT = os.path.join(R, 'jobs'), os.path.join(R, 'job_logs_txt')
os.makedirs(OUT, exist_ok=True)

ORPHANS = {
    '20261203-035553_939f05_cpu_job': dict(
        slurm_job_id='1701625', recorded_gpu_h=0.0, ran=False,
        explanation=(
            'First submission of the one-prompt smoke test (knap:5.155, e0011_proj.py --smoke). The executor wrapped the '
            'rloop job command in `timeout 590`; the job was still waiting in the L40S queue when the timeout killed the '
            'wrapper (shell exit 143), so `rloop job` never reached the line that appends a jobs.jsonl row. squeue at '
            '04:05:47 KST showed 1701625 COMPLETING with elapsed 0:00 on n86, and at 04:16:51 KST showed it back in '
            'PENDING (Priority) with elapsed 0:00, i.e. requeued without having run. The executor cancelled it with '
            '`scancel 1701625` at 04:16:54 KST while it was still PENDING. Slurm creates the --output file only when a '
            'job starts, and no 20261203-035553_939f05_cpu_job.log exists, which is consistent with the job never '
            'running. It therefore consumed no GPU time. The smoke test was resubmitted at 04:05:53 KST as '
            '20261203-040553_137536_cpu_job (Slurm job 1701770), which ran and is recorded in jobs.jsonl.')),
}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


rows = [json.loads(l) for l in open(os.path.join(R, 'jobs.jsonl')) if l.strip()]
names = [r['name'] for r in rows]
assert len(names) == len(set(names)), 'duplicate job names in jobs.jsonl'
sbatch = sorted(os.path.basename(p)[:-7] for p in glob.glob(f'{J}/*.sbatch'))
logs = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{J}/*.log'))

out = []
for r in rows:
    n = r['name']; lp = f'{J}/{n}.log'; cmd = r['cmd'][-1]
    m = re.search(r'tests/rloop/(e0011_proj(?:_v\d)?)\.py --arm (\S+)', cmd)
    ver, arm = (m.group(1), m.group(2)) if m else ('analyze.py', '-')
    if '--smoke' in cmd: arm += ' (smoke)'
    e = dict(name=n, slurm_job_id=r.get('job_id'), probe=ver, arm=arm, rc=r['rc'], recorded_secs=r['secs'], gpus=r['gpus'],
             recorded_gpu_h=r['gpu_h'], sbatch_present=n in sbatch, log_present=os.path.exists(lp))
    if e['log_present']:
        txt = open(lp, encoding='utf-8', errors='replace').read()
        t0, t1 = re.findall(r'__RLOOP_T0 (\d+)', txt), re.findall(r'__RLOOP_T1 (\d+)', txt)
        e['in_allocation_secs'] = int(t1[-1]) - int(t0[0]) if t0 and t1 else None
        e['t1_marker_present'] = bool(t1)
        exc = [l for l in txt.splitlines() if re.match(r'^[A-Za-z_.]*(Error|Exception)(:|$)', l)]   # Python exception lines only
        canc = re.findall(r'\*\*\* JOB \d+ ON (\S+) CANCELLED AT (\S+)', txt)
        prog = re.findall(r'\[e0011\] \S+ (\d+)/(\d+) (\d+)s', txt)
        e['last_exception'] = exc[-1][:200] if exc else None
        e['slurm_cancelled'] = f'node {canc[-1][0]} at {canc[-1][1]}' if canc else None
        e['last_progress'] = f'{prog[-1][0]}/{prog[-1][1]} base prompts after {prog[-1][2]} s' if prog else None
        if e['rc'] == 0: e['failure_cause'] = None
        elif 'zebra' in (e['last_exception'] or ''): e['failure_cause'] = ('v1 probe: the retrieval gold word "zebra" is two Qwen3 tokens; '
                                                                         'the single-token assertion stopped the run at base prompt 21-40')
        elif ver == 'e0011_proj_v2' and 'assert len(MAN) == len(BASE)' in txt: e['failure_cause'] = (
            'v2 probe: E-0012 rewrote the shared manifest.json from a list into a dict {letters, values, prompts} while v2 was '
            'queued, so the length check against the old list format failed before any prompt was run; fixed in v3')
        elif e['slurm_cancelled'] and not e['last_exception']: e['failure_cause'] = (
            'v1 probe: cancelled by the executor while still running on n83 (before reaching the two-token gold); '
            'the run would have hit the same two-token assertion as the other v1 jobs')
        else: e['failure_cause'] = 'UNEXPLAINED'
        shutil.copy2(lp, f'{OUT}/{n}.log.txt'); e['log_copy'] = f'job_logs_txt/{n}.log.txt'; e['log_sha256'] = sha(lp)
        if r['rc'] != 0 and not t1:
            e['note'] = ('The T1 marker is missing because the job was cancelled by Slurm; recorded_secs is therefore the '
                         'wall time of the `rloop job` wrapper (queue wait plus run), an over-estimate of GPU use.')
    out.append(e)

orph = []
for n in sbatch:
    if n in names: continue
    o = dict(name=n, sbatch_present=True, log_present=n in logs, sbatch_sha256=sha(f'{J}/{n}.sbatch'))
    o.update(ORPHANS.get(n, dict(explanation='UNEXPLAINED orphan submission')))
    orph.append(o)
assert all('UNEXPLAINED' not in o['explanation'] for o in orph), orph
assert all(e.get('failure_cause') != 'UNEXPLAINED' for e in out), [e['name'] for e in out if e.get('failure_cause') == 'UNEXPLAINED']
assert not [n for n in logs if n not in names and n not in ORPHANS], 'log without jobs.jsonl row'

def grp(e):
    if e['probe'] == 'analyze.py': return 'analysis (CPU)'
    if '(smoke)' in e['arm']: return 'smoke test'
    return {'e0011_proj': 'v1 main attempts (failed: two-token gold)', 'e0011_proj_v2': 'v2 main attempts (failed)',
            'e0011_proj_v3': 'v3 final main runs'}[e['probe']]

tot = {}
for e in out:
    g = tot.setdefault(grp(e), dict(n_jobs=0, n_rc0=0, gpu_h=0.0)); g['n_jobs'] += 1; g['n_rc0'] += e['rc'] == 0; g['gpu_h'] += e['recorded_gpu_h']
for g in tot.values(): g['gpu_h'] = round(g['gpu_h'], 6)
P = dict(n_jobsjsonl_rows=len(rows), n_sbatch=len(sbatch), n_logs=len(logs), jobs=out, orphan_submissions=orph, totals_by_group=tot,
         total_recorded_gpu_h=round(sum(e['recorded_gpu_h'] for e in out), 6),
         failed_attempts_gpu_h=round(sum(e['recorded_gpu_h'] for e in out if e['rc'] != 0), 6),
         sacct='not available: /usr/bin/sacct permission denied for this user; GPU-h are the rloop in-allocation or wrapper times')
json.dump(P, open(f'{R}/provenance.json', 'w'), indent=1)
keys = ['name', 'slurm_job_id', 'probe', 'arm', 'rc', 'recorded_secs', 'in_allocation_secs', 'recorded_gpu_h', 'last_progress',
        'last_exception', 'slurm_cancelled', 'failure_cause', 'log_copy']
with open(f'{R}/provenance.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, keys, extrasaction='ignore'); w.writeheader(); w.writerows(out)
print(json.dumps(dict(rows=len(rows), sbatch=len(sbatch), logs=len(logs), orphans=[o['name'] for o in orph], totals=tot,
                      total=P['total_recorded_gpu_h'], failed=P['failed_attempts_gpu_h']), indent=1))
