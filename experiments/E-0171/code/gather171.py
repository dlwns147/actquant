"""E-0171: collect profile / window numbers from /SSD/actquant_rloop/E-0171/out into one json + printed tables"""
import json, re, glob, os
O = '/SSD/actquant_rloop/E-0171/out'; res = {}
for n in ('prof_base', 'prof_before', 'prof_after', 'prof_pt'):
    f = f'{O}/{n}.json'
    if os.path.exists(f):
        d = json.load(open(f)); res[n] = dict(all_pass=d['all_pass'], classes=d['classes'], bytes_MB=d['bytes_per_class_MB'], bw=d.get('bw_GBs'), copy=d['copy_GBs'], meta=d['meta'], heads=d['head_counts'])
for f in sorted(glob.glob(f'{O}/tp/*_[ab].log')):
    n = os.path.basename(f)[:-4]; L = open(f).read()
    fin = re.findall(r'finished (\d+)s (\d+) tok (\d+) tok/s MF (\d+) B (\d+) peak ([\d.]+) GiB', L)
    iv = [(int(a), int(b), int(c), int(d)) for a, b, c, d in re.findall(r'\[e98t\] (\d+)s calls (\d+) live (\d+) pool \d+ tok \d+ rate (\d+) tok/s', L)]
    res[n] = dict(final=fin[-1] if fin else None, intervals=iv)
for n, v in res.items():
    if n.startswith('prof'): print(n, v['all_pass'])
    else:
        iv = v['intervals']; first = iv[1] if len(iv) > 1 else None; prev = iv[0] if iv else None
        st = ((first[1] - prev[1]) / 30.0) if first and prev else None
        print(n, 'final', v['final'], 'first interval', first, 'steps/30s', None if st is None else round(st * 30))
json.dump(res, open(f'{O}/gather171.json', 'w'), indent=1)
