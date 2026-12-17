"""E-0139 p1 item 4 step C: ids in the scanned files that are NOT pool listings (excluded: E-0119 items/held119*.json = the held-out pool whose A0 traces were all generated, E-0119/gen/A0_*; others kept).
usage: nonpool139.py <scan.json> <out.json>  (cwd = base of the scanned paths)"""
import json, re, sys
rx = re.compile(r'(?<![A-Za-z])math\|(?:[a-z_]+\|)?(\d+)(?!\d)')
sc = json.load(open(sys.argv[1])); ids = {}; files = []
for p, n in sc['read']:
    if re.search(r'held119|/gen/A0_', p): continue
    t = open(p, errors='ignore').read()
    for i in set(rx.findall(t)): ids.setdefault(int(i), []).append(p.split('/')[-1])
    files.append(p)
json.dump(dict(ids={k: v for k, v in ids.items()}, files=files), open(sys.argv[2], 'w')); print(len(ids), 'ids from', len(files), 'files')
