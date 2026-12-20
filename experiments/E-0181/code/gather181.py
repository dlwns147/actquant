"""E-0181: window numbers from out/tp/w181_*_{a,b}.log: final tok/s of the 300 s window, first interval after warm-up (256 rows live), decode step ms from the call counts of the first two intervals"""
import json, re, glob, os
O = '/SSD/actquant_rloop/E-0181/out'; res = {}
for f in sorted(glob.glob(f'{O}/tp/w181_*_[ab].log')):
    n = os.path.basename(f)[:-4]; L = open(f).read()
    fin = re.findall(r'finished (\d+)s (\d+) tok (\d+) tok/s MF (\d+) B (\d+) peak ([\d.]+) GiB', L)
    iv = [(int(a), int(b), int(c), int(d)) for a, b, c, d in re.findall(r'\[e98t\] (\d+)s calls (\d+) live (\d+) pool \d+ tok \d+ rate (\d+) tok/s', L)]
    first = iv[1] if len(iv) > 1 else None; prev = iv[0] if iv else None
    st = (30000.0 / (first[1] - prev[1])) if first and prev and first[1] > prev[1] else None
    res[n] = dict(final_tok_s=int(fin[-1][2]) if fin else None, first_interval=first, step_ms=None if st is None else round(st, 1), intervals=iv)
    print(n, 'window tok/s', res[n]['final_tok_s'], 'first interval', first, 'step ms', res[n]['step_ms'])
json.dump(res, open(f'{O}/gather181.json', 'w'), indent=1)
