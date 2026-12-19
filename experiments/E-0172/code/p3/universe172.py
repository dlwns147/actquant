"""E-0172 p1: the used-id universe (everything that was scored, used in a choice, calibration or smoke before this trial's verdict), written to <out>/used172.json.
= E-0162 recount U_ids (2,148: scored rows, sets, scans through E-0160) UNION every MATH-train / zebra / ruler id found in the files of E-0161..E-0169 that are scoring, smoke, throughput,
calibration or item files (jsonl: first 1,200 bytes of each line; json: whole file < 60 MB), excluding this call's own screen rows (E-0169/p3/screen: A0 length rows, not a score) and fresh outputs (E-0169/p3/{zebra,ruler,items}).
usage (aqrl_main): python universe169.py <out_dir>"""
import json, os, re, sys, glob, collections
X = '/SSD/actquant_rloop'; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
pat = re.compile(r'"((?:mathtrain|zebra|ds169)\|[^"]+|ru_[a-z0-9]+\|\d+k\|s\d+\|\d+)"'); used = set(json.load(open(f'{X}/E-0162/recount/U_ids.json'))); src = collections.Counter(); nfiles = 0; skip = ('/E-0172/', '/E-0169/p3/screen/', '/E-0169/p3/items/', '/E-0169/p3/ruler/', '/triton', '/vllm_cache', '/venvs', '/models', '/vc/')
roots = [f'{X}/E-{n:04d}' for n in range(161, 173) if n != 162]   # E-0162 holds candidate-set listings, not uses (its used set is U_ids above)
NOT_USES = ('sets162.json', 'mathA_ids.json', 'screen_A0_lengths.json', 'mathman_info.json')   # E-0163 candidate sets (listings of unused items)
for root0 in roots:
    for root, dirs, files in os.walk(root0):
        if any(s in root + '/' for s in skip): dirs[:] = []; continue
        if root.count('/') - root0.count('/') > 5: dirs[:] = []; continue
        for f in files:
            if f in NOT_USES: continue
            p = os.path.join(root, f); n0 = len(used)
            try:
                if f.endswith('.jsonl'):
                    for l in open(p, errors='ignore'):
                        for m in pat.finditer(l[:1200]): used.add(m.group(1))
                elif f.endswith('.json') and os.path.getsize(p) < 6e7:
                    for m in pat.finditer(open(p, errors='ignore').read()): used.add(m.group(1))
                else: continue
            except Exception: continue
            nfiles += 1; src[root0.split('/')[-1]] += len(used) - n0
json.dump(sorted(used), open(f'{OUT}/used172.json', 'w'))
print('files', nfiles, 'used ids', len(used), 'added beyond E-0162 recount by experiment', dict(src), collections.Counter(i.split('|')[0] if not i.startswith('ru_') else 'ru' for i in used))
