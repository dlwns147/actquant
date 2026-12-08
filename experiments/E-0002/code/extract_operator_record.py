"""Extract verbatim scheduler observations (squeue / scontrol / log tails) about E-0002 jobs from the executor
session transcripts, keeping only snapshots taken while the jobs were live (before 2026-12-02T20:00Z = 05:00 KST).
Output: results/operator_record/squeue_snapshots.txt (each block: transcript file, UTC timestamp, command, matching lines)."""
import json, re, sys, glob, os
T = os.path.expanduser('~/.claude/projects/-home1-leesangjun-SJ-actquant-rloop/')
out = sys.argv[1]
IDS = r'17012(08|09)|1701429|1701433|1701434|170121[01]|a35b60|334d30|0ee33b|a2bda7|988519|6bca8c'
blocks = []
for f in sorted(glob.glob(T + '*.jsonl')):
    cmds = {}
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        m = r.get('message') or {}; c = m.get('content') if isinstance(m, dict) else None
        if not isinstance(c, list): continue
        for b in c:
            if b.get('type') == 'tool_use': cmds[b['id']] = (b.get('input') or {}).get('command', '')
            if b.get('type') != 'tool_result': continue
            ts = r.get('timestamp') or ''
            if not ('2026-12-02T18:' <= ts < '2026-12-02T20:00'): continue
            cmd = cmds.get(b.get('tool_use_id'), '')
            if not re.search(r'squeue|scontrol|sacct|tail|\.log', cmd): continue
            t = b.get('content'); t = '\n'.join(x.get('text', '') for x in t if isinstance(x, dict)) if isinstance(t, list) else t
            if not isinstance(t, str): continue
            keep = [x.rstrip()[:300] for x in t.splitlines()
                    if re.search(IDS, x) or re.match(r'\s*JOBID', x) or re.search(r'\d+/175 +\d+ s', x) or 'Invalid job id' in x or 'Permission denied' in x]
            if any(re.search(IDS, x) or re.search(r'\d+/175', x) for x in keep):
                blocks.append((ts, os.path.basename(f), cmd.strip()[:600], keep))
blocks.sort()
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w') as fo:
    fo.write('# Verbatim scheduler observations from executor session transcripts (times UTC; KST = UTC+9)\n'
             '# Only lines naming E-0002 job ids/scripts, squeue headers, scorer progress lines, or errors are kept.\n\n')
    for ts, fn, cmd, keep in blocks:
        fo.write(f'=== {ts}  transcript {fn}\n$ {cmd}\n' + '\n'.join(keep) + '\n\n')
print(len(blocks), 'blocks')
