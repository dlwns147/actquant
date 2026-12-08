"""Builds results/jobs_manifest.json: for every job in results/jobs.jsonl, the stored log / sbatch (path, bytes, sha256, the
`__RLOOP_T0/T1` markers and the python traceback tail if any) and the output files that job wrote (from the command's output dir).
Reads only files under results/.  python3 code/jobs_manifest.py  (run from experiments/E-0001)"""
import json, os, hashlib, re, shutil
R = 'results'
# round-2 fix: the audit package drops *.log files, so every log is also stored byte-identical as results/jobs_logs/<name>.log.txt
os.makedirs(f'{R}/jobs_logs', exist_ok=True)
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
OUTPUTS = {  # output dir in the command -> files that script writes there; round-0 outputs were moved to results/round0/
    ('e0001_inventory.py', 'results/smoke'): ['round0/smoke/inventory.json', 'round0/smoke/cluster_map.json', 'round0/smoke/helmet_rescore.json'],
    ('e0001_inventory.py', 'results'): ['round0/inventory.json', 'round0/cluster_map.json', 'round0/helmet_rescore.json', 'helmet_rescore.json'],
    ('e0001_audit.py', 'smoke'): ['round0/audit_smoke.json'], ('e0001_audit.py', 'full'): ['round0/audit.json'],
    ('e0001_inventory_v2.py', 'results/smoke_v2'): ['smoke_v2/inventory.json', 'smoke_v2/cluster_map.json'],
    ('e0001_inventory_v2.py', 'results'): ['round1/inventory.json', 'round1/cluster_map.json'],
    ('e0001_audit_v2.py', 'smoke'): ['smoke_v2_audit/audit_smoke.json'], ('e0001_audit_v2.py', 'full'): ['round1/audit.json'],
    ('e0001_inventory_v3.py', 'results/smoke_v3'): ['smoke_v3/inventory.json', 'smoke_v3/cluster_map.json'],
    ('e0001_inventory_v3.py', 'results'): ['inventory.json', 'cluster_map.json'],
    ('e0001_audit_v3.py', 'smoke'): ['smoke_v3_audit/audit_smoke.json'], ('e0001_audit_v3.py', 'full'): ['audit.json'],
}
out = []
for l in open(f'{R}/jobs.jsonl'):
    j = json.loads(l); cmd = j['cmd'][-1]; log = f"{R}/jobs/{j['log']}"; sb = log[:-4] + '.sbatch'
    e = dict(name=j['name'], job_id=j['job_id'], rc=j['rc'], secs=j['secs'], command=cmd)
    if os.path.exists(log):
        txt = open(log, errors='replace').read()
        cp = f"{R}/jobs_logs/{j['log']}.txt"; shutil.copyfile(log, cp); assert sha(cp) == sha(log)
        e['log'] = dict(path=log, copy_in_package=cp, bytes=os.path.getsize(log), sha256=sha(log), copy_sha256=sha(cp), has_T0='__RLOOP_T0' in txt, has_T1='__RLOOP_T1' in txt,
                        traceback_tail=(txt[txt.rfind('Traceback'):][:1500] if 'Traceback' in txt else None),
                        last_progress_line=([x for x in txt.splitlines() if x.startswith('[')] or [None])[-1])
    else: e['log'] = None
    if 'note' in j:   # record not written by the wrapper: rc is NOT scheduler-confirmed
        e['rc_source'] = 'INFERRED, not scheduler-confirmed: wrapper was stopped before `sbatch --wait` returned; rc taken from the observed __RLOOP_T1 completion marker, no traceback in the log, and the output files written. (`sacct` is forbidden on this cluster, so no exit status could be queried.)'
    else:
        e['rc_source'] = 'scheduler-confirmed: exit status of `sbatch --wait`, which returns the batch job exit code (the sbatch script ends with `exit $rc` of the command)'
    e['completion_marker_observed'] = bool(e['log'] and e['log']['has_T1'])
    e['sbatch'] = dict(path=sb, sha256=sha(sb)) if os.path.exists(sb) else None
    script = re.search(r'tests/rloop/(\S+\.py)', cmd).group(1)
    if 'audit' in script: key = (script, 'smoke' if '--smoke' in cmd else 'full')
    elif 'ONLY_TASKS' in cmd: key = (script, 'shard')
    else: key = (script, next((f'results/{d}' for d in ('smoke_v2', 'smoke_v3') if cmd.rstrip().endswith(d)), 'results/smoke' if cmd.rstrip().endswith('/smoke') else 'results'))
    outs = OUTPUTS.get(key, []) if j['rc'] == 0 else []
    e['outputs'] = [dict(path=f'{R}/{p}', sha256=sha(f'{R}/{p}'), bytes=os.path.getsize(f'{R}/{p}')) for p in outs if os.path.exists(f'{R}/{p}')]
    e['note'] = ('rc=0 run; later rc=0 runs of the same script/dir overwrite its outputs, so only the last such run owns the files listed'
                 if j['rc'] == 0 else 'failed run (rc != 0): no outputs kept; see traceback_tail')
    out.append(e)
# the last successful run of each (script, dir) owns its outputs; earlier successful smoke runs are marked superseded
seen = set()
for e in reversed(out):
    k = tuple(p['path'] for p in e['outputs'])
    if k and k in seen: e['outputs'] = []; e['note'] = 'superseded: a later successful run of the same command overwrote its outputs'
    seen.add(k)
json.dump(out, open(f'{R}/jobs_manifest.json', 'w'), indent=1)
for e in out: print(e['name'], e['rc'], 'log' if e['log'] else 'NO LOG', len(e['outputs']), 'outputs')
