"""Reconcile measured compute for E-0009 (audit rounds 0 and 1, provenance finding) -> results/provenance.json.

Sources, in order of authority (SLURM accounting is unavailable: sacct is root-only and scontrol no longer knows the ids;
see results/provenance/slurm_query.txt):
  1. In-allocation wall clock: the __RLOOP_T0 / __RLOOP_T1 markers each sbatch script echoes inside the allocation, in the
     SLURM output file results/jobs/<name>.log (hashes in results/provenance/log_manifest.json).
  2. A "CANCELLED AT <time>" line written by slurmstepd into the same output file.
  3. Verbatim squeue / scancel outputs captured in the executor transcript (results/provenance/transcript_excerpts.jsonl,
     written by code/e0009_evidence.py), each with its source line and timestamp.
  4. The rloop wrapper row in results/jobs.jsonl. Its `secs` is the in-allocation time when markers existed when the
     wrapper returned; otherwise it is submit-to-return time (queue wait), not allocation time.

A missing output file is NOT by itself treated as "never started" (round-1 audit): `started` is
  true     if the output file has a T0 marker;
  false    only if a transcript excerpt shows the job PENDING and a later scancel of that id removed it from the queue,
           and no output file exists (SLURM opens the output file when the batch step starts);
  unknown  otherwise.
For every job, allocation seconds and exit state are either measured, bounded (point estimate + upper bound), or null
("unknown"). GPU-hours are reported as a point total and an upper bound that adds every bound.
Run from the experiment directory:  python3 code/e0009_provenance.py
"""
import datetime as dt, glob, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(HERE, '..', 'results'); J = os.path.join(X, 'jobs')
KST = dt.timezone(dt.timedelta(hours=9))
rows = {r['name']: r for r in map(json.loads, filter(str.strip, open(os.path.join(X, 'jobs.jsonl'))))}
EX = [json.loads(l) for l in open(os.path.join(X, 'provenance', 'transcript_excerpts.jsonl'))]


def ts(s):
    return dt.datetime.fromisoformat(s.replace('Z', '+00:00')) if s else None


def epoch_kst(e):
    return dt.datetime.fromtimestamp(e, KST)


def submit_time(name):
    return dt.datetime.strptime(name[:15], '%Y%m%d-%H%M%S').replace(tzinfo=KST)


def observations(jid):
    """(time, state, ref) for every squeue output line that lists `jid` with a state, plus scancel calls naming it."""
    obs = []
    for e in EX:
        t = ts(e['result_ts_utc']) or ts(e['call_ts_utc'])
        if t is None:
            continue
        ref = f"{e['source']['file']}:{e['call_line']}->{e['result_line']}"
        for line in e['output'].splitlines():
            m = re.match(r'\s*' + jid + r'\s.*?\b(PENDING|RUNNING|COMPLETING|COMPLETED|CANCELLED|FAILED)\b', line)
            if m:
                obs.append(dict(t=t, state=m.group(1), ref=ref, line=line.strip()))
        if re.search(r'\bscancel\b[^\n;]*\b' + jid + r'\b', e['command']):
            obs.append(dict(t=t, state='SCANCEL_ISSUED', ref=ref, line=e['command'].split(';')[0].strip(),
                            queue_after=e['output'].strip()))
    # one entry per (time, state): the same call can appear in two transcripts
    seen, out = set(), []
    for o in sorted(obs, key=lambda o: o['t']):
        k = (o['t'].replace(microsecond=0), o['state'])
        if k not in seen:
            seen.add(k); out.append(o)
    return out


def inspect(name):
    log = os.path.join(J, name + '.log'); sb = os.path.join(J, name + '.sbatch'); r = rows.get(name)
    sbt = open(sb).read() if os.path.exists(sb) else ''
    m = re.search(r'--gres=gpu:(\d+)', sbt); gpus = int(m.group(1)) if m else 0
    d = dict(name=name, in_jobs_jsonl=r is not None, recovered_row=bool(r and r.get('recovered')),
             partition=(re.findall(r'--partition=(\S+)', sbt) or [None])[-1], gpus_requested=gpus, log_present=os.path.exists(log))
    t = open(log, errors='replace').read() if d['log_present'] else ''
    jid = (r or {}).get('job_id') or (re.findall(r'leesangjun_actquant_(\d+)_', t) or [None])[0]
    a = re.findall(r'__RLOOP_T0 (\d+)', t); b = re.findall(r'__RLOOP_T1 (\d+)', t)
    canc = next((l.strip() for l in t.splitlines() if 'CANCELLED AT' in l), None)
    obs = observations(jid) if jid else []
    d.update(job_id=jid, wrapper_rc=None if (r is None or d['recovered_row']) else r['rc'],
             wrapper_secs=None if (r is None or d['recovered_row']) else r['secs'],
             ledger_gpu_h=(r or {}).get('gpu_h'), cancelled_line=canc, python_traceback=('Traceback (most recent call last)' in t) if t else None,
             transcript_observations=[dict(t_kst=o['t'].astimezone(KST).isoformat(timespec='seconds'), **{k: v for k, v in o.items() if k != 't'})
                                      for o in obs])
    alloc, alloc_ub, notes = None, None, []
    if a:
        d['started'] = True; t0 = int(a[0]); d['t0_kst'] = epoch_kst(t0).isoformat()
        if b:
            alloc = float(int(b[-1]) - t0); d['t1_kst'] = epoch_kst(int(b[-1])).isoformat(); alloc_ub = alloc
            d['exit_state'] = 'unknown (end marker reached; exit code not echoed; ' + ('traceback in log)' if d['python_traceback'] else 'no traceback in log)')
        elif canc:
            ct = dt.datetime.fromisoformat(re.search(r'CANCELLED AT (\S+)', canc).group(1)).replace(tzinfo=KST)
            alloc = float(round(ct.timestamp() - t0)); alloc_ub = alloc + 1
            d['exit_state'] = 'CANCELLED (slurmstepd line in log)'; notes.append('allocation = cancel time - T0, +-1 s')
        else:
            d['exit_state'] = 'unknown (no end marker, no cancel line)'
        # an observation of the job allocated/finishing BEFORE this output file's T0 means an earlier attempt (requeue)
        early = [o for o in obs if o['state'] in ('RUNNING', 'COMPLETING') and o['t'].timestamp() < t0]
        if early:
            ub = max(o['t'] for o in early).timestamp() - submit_time(name).timestamp()
            d['earlier_attempt'] = dict(evidence=[f"{o['t'].astimezone(KST).isoformat(timespec='seconds')} {o['state']}: {o['line']} [{o['ref']}]" for o in early]
                                        + [f"{o['t'].astimezone(KST).isoformat(timespec='seconds')} {o['state']}: {o['line']} [{o['ref']}]"
                                           for o in obs if o['state'] == 'PENDING' and o['t'] > max(e['t'] for e in early)],
                                        alloc_secs=None, alloc_secs_upper_bound=round(ub),
                                        basis='requeued: allocated or completing before the surviving output file started; '
                                              'that attempt\'s allocation is unknown, bounded by submission -> last such observation')
            alloc_ub = (alloc_ub or 0) + ub; notes.append('earlier attempt (requeue) allocation unknown; included only in the upper bound')
    else:
        pend = [o for o in obs if o['state'] == 'PENDING']; sc = [o for o in obs if o['state'] == 'SCANCEL_ISSUED']
        run = [o for o in obs if o['state'] in ('RUNNING', 'COMPLETING')]
        if pend and sc and not run and not d['log_present'] and sc[-1]['t'] >= pend[-1]['t'] and jid not in sc[-1].get('queue_after', ''):
            d['started'] = False
            ret = submit_time(name).timestamp() + (r['secs'] if r else 0)
            alloc = 0.0; alloc_ub = max(0.0, ret - pend[-1]['t'].timestamp())
            d['exit_state'] = ('unknown from SLURM; inferred CANCELLED while PENDING (last seen PENDING '
                               f"{pend[-1]['t'].astimezone(KST).isoformat(timespec='seconds')}, scancel issued "
                               f"{sc[-1]['t'].astimezone(KST).isoformat(timespec='seconds')}, absent from the queue right after, "
                               'no output file)')
            notes.append('point estimate 0; upper bound = last PENDING observation -> wrapper return, in case the job '
                         'started in that window (it would then have created an output file, which does not exist)')
            if r is not None and r['rc'] == 0:
                notes.append('wrapper rc 0 is the exit status of `sbatch --wait`, not a job exit code; it does not show the job ran')
        else:
            d['started'] = None; d['exit_state'] = 'unknown'
            notes.append('no output file and no queue evidence: allocation unknown')
    d.update(alloc_secs=alloc, alloc_secs_upper_bound=None if alloc_ub is None else round(alloc_ub, 1),
             gpu_h=None if alloc is None else round(alloc / 3600 * gpus, 6),
             gpu_h_upper_bound=None if alloc_ub is None else round(alloc_ub / 3600 * gpus, 6), notes=notes)
    return d


names = sorted({os.path.basename(p)[:-7] for p in glob.glob(os.path.join(J, '*.sbatch'))} | set(rows))
out = [inspect(n) for n in names]
unk = [o['name'] for o in out if o['gpus_requested'] and o['gpu_h'] is None]
tot = dict(n_jobs=len(out), n_with_log=sum(o['log_present'] for o in out),
           n_started=sum(o['started'] is True for o in out), n_not_started=sum(o['started'] is False for o in out),
           n_started_unknown=sum(o['started'] is None for o in out),
           n_wrapper_rows=sum(o['in_jobs_jsonl'] and not o['recovered_row'] for o in out), n_recovered_rows=sum(o['recovered_row'] for o in out),
           gpu_h_ledger_sum=round(sum(o['ledger_gpu_h'] or 0 for o in out), 6),
           gpu_h_point=round(sum(o['gpu_h'] or 0 for o in out), 6),
           gpu_h_upper_bound=round(sum(o['gpu_h_upper_bound'] or 0 for o in out), 6),
           gpu_jobs_with_unknown_allocation=unk,
           cpu_alloc_h_point=round(sum(o['alloc_secs'] or 0 for o in out if not o['gpus_requested']) / 3600, 3))
json.dump(dict(totals=tot, jobs=out), open(os.path.join(X, 'provenance.json'), 'w'), indent=1, default=str)
print(json.dumps(tot))
