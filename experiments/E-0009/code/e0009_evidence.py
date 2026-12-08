"""Collect the raw provenance evidence for E-0009 (audit round 1, provenance finding) into results/provenance/.

SLURM itself can no longer answer: `sacct` is root-only on this cluster (permission denied) and `scontrol show job`
returns "Invalid job id" for every E-0009 job id (checked 2026-12-03 for 1701642, 1701667, 1701694, 1702224-1702232).
The remaining primary sources are therefore:
  (a) the SLURM output files and sbatch scripts in results/jobs/  -> results/provenance/log_manifest.json
      (sha256, size, mtime, and the __RLOOP_T0 / __RLOOP_T1 in-allocation markers converted to local time);
  (b) the executor session transcript(s) (Claude Code JSONL), which hold the verbatim squeue / scancel commands and
      their outputs issued while the jobs were queued   -> results/provenance/transcript_excerpts.jsonl
      Each excerpt keeps the source file, its sha256, the line numbers of the call and of its result, both timestamps
      (UTC as recorded, plus KST), the exact command and the exact output. Only calls whose command or output mentions
      an E-0009 job id or job name, squeue or scancel are kept.
Usage (from the experiment directory):
    python3 code/e0009_evidence.py --transcript <session.jsonl> [--transcript ...]
"""
import argparse, datetime as dt, glob, hashlib, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results'); JOBS = os.path.join(RES, 'jobs')
OUT = os.path.join(RES, 'provenance'); KST = dt.timezone(dt.timedelta(hours=9))
IDS = ['1701642', '1701667', '1701694'] + [str(i) for i in range(1702224, 1702233)]
PAT = re.compile('|'.join(IDS) + r'|_disc_|_smoke|_design|scancel|squeue')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def kst(epoch):
    return dt.datetime.fromtimestamp(epoch, KST).isoformat()


def log_manifest():
    rows = []
    for sb in sorted(glob.glob(os.path.join(JOBS, '*.sbatch'))):
        name = os.path.basename(sb)[:-7]; log = os.path.join(JOBS, name + '.log'); r = dict(name=name, sbatch_sha256=sha(sb))
        if os.path.exists(log):
            t = open(log, errors='replace').read(); a = re.findall(r'__RLOOP_T0 (\d+)', t); b = re.findall(r'__RLOOP_T1 (\d+)', t)
            r.update(log_present=True, log_sha256=sha(log), log_bytes=os.path.getsize(log),
                     log_mtime_kst=kst(os.path.getmtime(log)),
                     t0_kst=kst(int(a[0])) if a else None, t1_kst=kst(int(b[-1])) if b else None,
                     n_t0_markers=len(a), n_t1_markers=len(b),
                     slurm_job_id_in_log=(re.findall(r'leesangjun_actquant_(\d+)_', t) or [None])[0],
                     cancelled_line=next((l.strip() for l in t.splitlines() if 'CANCELLED' in l), None),
                     python_traceback='Traceback (most recent call last)' in t)
        else:
            r.update(log_present=False)
        rows.append(r)
    return rows


def excerpts(path):
    lines = open(path, encoding='utf-8', errors='replace').read().splitlines(); src = dict(file=os.path.basename(path), sha256=sha(path))
    uses, out = {}, []
    for i, l in enumerate(lines, 1):
        try: o = json.loads(l)
        except ValueError: continue
        c = (o.get('message') or {}).get('content')
        if not isinstance(c, list): continue
        for b in c:
            if b.get('type') == 'tool_use':
                uses[b['id']] = (i, o.get('timestamp'), b.get('input', {}))
            elif b.get('type') == 'tool_result' and b.get('tool_use_id') in uses:
                ui, uts, inp = uses[b['tool_use_id']]; cmd = inp.get('command') if isinstance(inp, dict) else None
                if not cmd: continue
                x = b.get('content'); x = x if isinstance(x, str) else '\n'.join(k.get('text', '') for k in x if isinstance(k, dict))
                if not PAT.search(cmd + '\n' + x): continue
                def k(ts):
                    return dt.datetime.fromisoformat(ts.replace('Z', '+00:00')).astimezone(KST).isoformat() if ts else None
                out.append(dict(source=src, call_line=ui, result_line=i, call_ts_utc=uts, call_ts_kst=k(uts),
                                result_ts_utc=o.get('timestamp'), result_ts_kst=k(o.get('timestamp')), command=cmd, output=x))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--transcript', action='append', default=[]); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    json.dump(log_manifest(), open(os.path.join(OUT, 'log_manifest.json'), 'w'), indent=1)
    ex = [e for p in a.transcript for e in excerpts(p)]
    with open(os.path.join(OUT, 'transcript_excerpts.jsonl'), 'w') as f:
        for e in ex: f.write(json.dumps(e) + '\n')
    print(f'log_manifest: {len(log_manifest())} jobs; transcript excerpts: {len(ex)}')
