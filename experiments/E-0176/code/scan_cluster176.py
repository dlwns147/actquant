"""E-0176: every MATH-train / zebra / ds169 id and every zebra puzzle text mentioned in any file of E-0132..E-0175 of the cluster checkout (small result/item/call files), incl. E-0172 dev/verdict manifests. usage: python scan_cluster176.py out.json"""
import re, os, sys, json
R = '/login2-data/leesangjun/SJ/actquant/rloop/experiments'; pat = re.compile(r'(?:mathtrain|zebra|ds169)\|[A-Za-z0-9_\-\.\*]+(?:\|[0-9]+)?')
LISTINGS = ('src162.json', 'class162_items.json', 'sets162.json', 'screen_A0_lengths.json', 'used169.json', 'used172.json', 'mathA_ids.json', 'mathman_info.json', 'mathman172_info.json', 'manifests.json')   # candidate listings / used-universe files (the latter is read directly): not uses
ids = set(); n = 0
big = []
for e in range(132, 176):
    root = f'{R}/E-{e:04d}'
    if not os.path.isdir(root) or e == 176: continue
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if not f.endswith(('.json', '.jsonl', '.md', '.txt', '.csv')) or os.path.getsize(p) > 3e8 or f in LISTINGS: continue
            try:
                for l in open(p, errors='ignore'):
                    for m in pat.finditer(l): ids.add(m.group(0))
                n += 1
            except Exception: pass
json.dump(sorted(ids), open(sys.argv[1], 'w')); json.dump({}, open(sys.argv[1] + '.note', 'w')); print('files', n, 'ids', len(ids))
