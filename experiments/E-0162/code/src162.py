"""E-0162 p1 step 1: per-item source table. For every MATH-train / zebra id found anywhere under /SSD/actquant_rloop
record (experiment, kind, file-stem). kinds: row (scored row of an arm), a0ref (fp32-state/no-KV reference row), screen118 (E-0118 A0 length screen row),
set (item list json: items*/fresh*/pilot*/zebra120/smoke), other (any other json naming ids), scan (E-0111 used_scan).
Reads only. usage: python src162.py <out.json>"""
import json, re, os, sys, collections
X = '/SSD/actquant_rloop'
pat = re.compile(r'"id": ?"((?:mathtrain|zebra)\|[^"]+)"')
src = collections.defaultdict(set); filesum = collections.Counter()
def exp_of(p):
    m = re.search(r'/(E-\d{4}[a-z0-9]*)/', p + '/')
    ms = re.findall(r'/(E-\d{4})(?=/|p)', p + '/')
    return ms[-1] if ms else 'none'
def stem(f): return re.sub(r'\.jsonl?$', '', f)
for root, dirs, files in os.walk(X):
    if '/venvs' in root or '/models' in root or '/vllm_cache' in root or '/assets' in root or '/backup' in root: dirs[:] = []; continue
    for f in files:
        p = os.path.join(root, f); e = exp_of(p)
        if f.endswith('.jsonl') and ('_pm' in f or f.startswith('pu_') or 'outputs' in f):
            try:
                for l in open(p, errors='ignore'):
                    h = l[:800]; m = pat.search(h)
                    if not m: continue
                    if re.search(r'"state": ?"fp32"', h) and re.search(r'"kv": ?"(NONE|bf16|BF16|none)"', h): k = 'a0ref'
                    elif e == 'E-0118' and '/screen' in root: k = 'screen118'
                    else: k = 'row'
                    src[m.group(1)].add(f'{e}|{k}|{stem(f)}'); filesum[(e, k)] += 1
            except Exception: pass
        elif f.endswith('.json') and os.path.getsize(p) < 3e7 and not re.search(r'strata|pool|eligible|audit|prep156|plans|screen118|screen120|sel120', f):
            try: t = open(p, errors='ignore').read()
            except Exception: continue
            ids = {m.group(1) for m in pat.finditer(t)}
            if ids:
                k = 'set' if re.match(r'(pilot|fresh|zebra120|.*smoke|items|math120|calib|thr)', f) else 'other'
                for i in ids: src[i].add(f'{e}|{k}|{stem(f)}')
                filesum[(e, k)] += 1
for l in open(f'{X}/E-0111/data/used_scan_gs15.txt', errors='ignore'):
    for m in pat.finditer(l): src[m.group(1)].add('E-0111|scan|used_scan_gs15')
json.dump({i: sorted(v) for i, v in src.items()}, open(sys.argv[1], 'w'))
print(len(src), 'ids;', {f'{a}:{b}': n for (a, b), n in sorted(filesum.items())})
