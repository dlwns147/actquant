"""E-0139 p1 item 4 step A (CPU): scan: every MATH-test id 'math|<idx>' (or math|subject|idx) found in any item / calibration / selection / dev / verdict manifest of E-0118..E-0139 (repo experiments/ dirs, text files <= 60 MB)."""
import json, os, re, sys, glob
root = sys.argv[1]  # usage: inventory139.py <experiments dir> <out json>
rx = re.compile(r'(?<![A-Za-z])math\|(?:[a-z_]+\|)?(\d+)(?!\d)')   # math|idx or math|subject|idx (test ids); excludes mathtrain|
used = {}; read = []
for n in range(118, 140):
    for dp, dn, fn in os.walk(f'{root}/E-{n:04d}'):
        dn[:] = [x for x in dn if x not in ('calls', '__pycache__')]   # call transcripts only quote ids, they are not manifests
        for f in fn:
            if not f.endswith(('.json', '.jsonl', '.md', '.txt', '.csv')): continue
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) > 60e6: continue
                t = open(p, errors='ignore').read()
            except Exception: continue
            ids = set(rx.findall(t))
            if ids and n != 139:
                read.append((p, len(ids)))
                for i in ids: used.setdefault(i, set()).add(f'E-{n:04d}')
json.dump(dict(read=read, used={k: sorted(v) for k, v in used.items()}), open(sys.argv[2], 'w'))
print(len(used), 'distinct MATH-test idx mentioned in', len(read), 'files')
