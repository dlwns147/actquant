"""Append clearly marked recovered rows to results/jobs.jsonl for E-0009 jobs that ran but have no wrapper row
(audit round 1, provenance finding). Idempotent: a job that already has a row is skipped. Existing rows are never edited.

Which jobs: every results/jobs/<name>.sbatch with a SLURM output file that carries an __RLOOP_T0 and __RLOOP_T1 marker
but no jobs.jsonl row. For E-0009 these are the second design job (1701667) and the GPU smoke test (1701694); their
wrapper processes were killed by the executor's 10-minute shell limit before `sbatch --wait` returned.
Every recovered row carries:
  recovered: true, recovered_by, recovered_at, recovery_basis   -- so it cannot be mistaken for a wrapper measurement;
  rc: null, exit_state: "unknown"                                -- the sbatch script does not echo the exit code;
  secs = T1 - T0 (in-allocation wall clock), gpu_h = secs/3600 * GPUs requested in the sbatch script;
  t = the submission time encoded in the job name (the wrapper's own `t` convention).
Run from the experiment directory:  python3 code/e0009_recover_rows.py
"""
import datetime as dt, glob, json, os, re, shlex

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results'); JOBS = os.path.join(RES, 'jobs')
LEDGER = os.path.join(RES, 'jobs.jsonl')
rows = [json.loads(l) for l in open(LEDGER) if l.strip()]; have = {r['name'] for r in rows}; new = []
for sb in sorted(glob.glob(os.path.join(JOBS, '*.sbatch'))):
    name = os.path.basename(sb)[:-7]; log = os.path.join(JOBS, name + '.log')
    if name in have or not os.path.exists(log):
        continue
    t = open(log, errors='replace').read(); a = re.findall(r'__RLOOP_T0 (\d+)', t); b = re.findall(r'__RLOOP_T1 (\d+)', t)
    if not (a and b):
        continue
    s = open(sb).read(); m = re.search(r'--gres=gpu:(\d+)', s); gpus = int(m.group(1)) if m else 0
    lines = s.splitlines(); i = next(k for k, l in enumerate(lines) if '__RLOOP_T0' in l); cmd = shlex.split(lines[i + 1])
    secs = float(int(b[-1]) - int(a[0])); jid = (re.findall(r'leesangjun_actquant_(\d+)_', t) or [None])[0]
    new.append({"t": dt.datetime.strptime(name[:15], '%Y%m%d-%H%M%S').isoformat(), "name": name, "cmd": cmd, "executor": "slurm",
                "gpus": gpus, "job_id": jid, "rc": None, "secs": secs, "gpu_h": round(secs / 3600 * gpus, 6), "log": name + '.log',
                "recovered": True, "recovered_by": "experiments/E-0009/code/e0009_recover_rows.py",
                "recovered_at": dt.datetime.now().isoformat(timespec='seconds'), "exit_state": "unknown",
                "recovery_basis": ("No wrapper row: the rloop wrapper process was killed by a 10-minute executor shell limit before "
                                   "`sbatch --wait` returned. secs = __RLOOP_T1 - __RLOOP_T0 echoed inside the allocation "
                                   "(results/jobs/" + name + ".log); gpu_h = secs/3600 x GPUs requested in the sbatch script. "
                                   "The exit code was not echoed and SLURM accounting is not readable (sacct root-only), so rc and "
                                   "exit state are unknown; the log ends with the end marker and contains no Python traceback.")})
NOTES = {  # facts from the executor transcript (results/provenance/transcript_excerpts.jsonl), not from SLURM accounting
    '20261203-040023_0429f4_smoke': ("SLURM requeued this job once. squeue showed it COMPLETING on node n86 with 0:00 elapsed at "
        "2026-12-03T04:09:30+09:00 while no output file existed yet (04:09:32), and PENDING again at 04:19:44; the output file "
        "holds only the second attempt (04:37:35-04:49:02). The first attempt's allocation time is unknown; it is bounded above "
        "by submission (04:00:23) to the last COMPLETING observation (04:09:35), 552 s = 0.153 GPU-h, which this row does NOT include.")}
for r in new:
    if r['name'] in NOTES:
        r['note'] = NOTES[r['name']]
with open(LEDGER, 'a') as f:
    for r in new:
        f.write(json.dumps(r) + '\n')
print(json.dumps([{k: r[k] for k in ('name', 'job_id', 'secs', 'gpus', 'gpu_h')} for r in new]))
